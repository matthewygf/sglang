"""CPU protocol checks and (when available) offline HIP syntax checks."""

import importlib.util
import os
import random
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.distributed.device_communicators.mori_ccosdma_ag import (
    CcoSdmaAllGather,
    CcoSdmaOneHopAllGather,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

WORLD = 8
EPOCHS = 10
ROOT = Path(__file__).resolve().parents[4]
HEADER = ROOT / "python/sglang/kernels/jit/csrc/distributed/mori_ccosdma_ag_hip.cuh"


@pytest.mark.parametrize("single_stream", (True, False), ids=("fused", "split"))
@pytest.mark.parametrize("queues", (1, 2, 4))
@pytest.mark.parametrize("seed", range(8))
def test_ping_pong_credit_and_arrival(seed, queues, single_stream):
    # Device epochs survive replay; host arguments never change. Independently
    # scheduled stripes may arrive out of order across queues on the same peer.
    rng = random.Random(seed)
    post = [1] * WORLD  # Next epoch to ring doorbells, not to finish posting.
    consume = [1] * WORLD
    pending_blocks = [[] for _ in range(WORLD)]
    packs = 2
    dwords = packs * 4
    output = [[None] * (WORLD * packs) for _ in range(WORLD)]

    def shard(src, epoch):
        return tuple((src, epoch, j) for j in range(dwords))

    credit = [[[0] * WORLD for _ in range(2)] for _ in range(WORLD)]
    inbox = [
        [[[None] * queues for _ in range(WORLD)] for _ in range(2)]
        for _ in range(WORLD)
    ]
    signals = [[[0] * queues for _ in range(WORLD)] for _ in range(WORLD)]
    inflight = []

    def drained(rank, epoch):
        return all(
            min(signals[dst][rank]) >= epoch for dst in range(WORLD) if dst != rank
        )

    while min(consume) <= EPOCHS:
        ready = []
        for rank in range(WORLD):
            e = post[rank]
            # Split post only waits for local drain; fused post shares the
            # copy stream, so the prior copy also has to finish.
            if (
                e <= EPOCHS
                and drained(rank, e - 1)
                and (not single_stream or consume[rank] == e)
                and (e <= 2 or min(credit[rank][e & 1]) >= e - 2)
            ):
                ready.append(("post", rank, e))
            e = consume[rank]
            if pending_blocks[rank]:
                ready.append(("block_done", rank, e))
            elif (
                post[rank] > e
                and drained(rank, e)
                and all(
                    min(signals[rank][src]) >= e for src in range(WORLD) if src != rank
                )
            ):
                ready.append(("copy", rank, e))
        ready.extend(("arrive", i, e) for i, (_, _, _, e) in enumerate(inflight))
        assert ready, "deadlock"
        op, rank, e = rng.choice(ready)
        slot = e & 1
        if op == "post":
            if e > 2:
                assert all(consume[dst] > e - 2 for dst in range(WORLD))
            for dst in range(WORLD):
                if rank != dst:
                    inflight.extend((rank, dst, q, e) for q in range(queues))
            post[rank] += 1
        elif op == "arrive":
            src, dst, q, e = inflight[rank]
            i = next(
                i for i, entry in enumerate(inflight) if entry[:3] == (src, dst, q)
            )
            _, _, _, e = inflight.pop(i)
            assert signals[dst][src][q] == e - 1
            assert e <= 2 or consume[dst] > e - 2
            begin, end = dwords * q // queues, dwords * (q + 1) // queues
            inbox[dst][slot][src][q] = shard(src, e)[begin:end]
            signals[dst][src][q] += 1
        elif op == "copy":
            grid = 1 + (e + rank) % 4
            pending_blocks[rank] = [range(i, WORLD * packs, grid) for i in range(grid)]
            output[rank] = [None] * (WORLD * packs)
        else:
            assert op == "block_done"
            blocks = pending_blocks[rank]
            for idx in blocks.pop(rng.randrange(len(blocks))):
                src, j = divmod(idx, packs)
                stripes = inbox[rank][slot][src]
                if src == rank:
                    assert stripes == [None] * queues
                    data = shard(rank, e)
                else:
                    data = sum(stripes, ())
                output[rank][idx] = data[j * 4 : (j + 1) * 4]
            if not blocks:
                assert output[rank] == [
                    shard(src, e)[j * 4 : (j + 1) * 4]
                    for src in range(WORLD)
                    for j in range(packs)
                ]
                for src in range(WORLD):
                    credit[src][slot][rank] = e
                consume[rank] += 1
    assert not inflight
    assert signals[0][1:] == [[EPOCHS] * queues] * (WORLD - 1)


@pytest.mark.parametrize("record_override", (None, False))
@pytest.mark.parametrize("single_stream", (True, False), ids=("2-kernel", "3-kernel"))
def test_enqueue_protocol_and_validation(monkeypatch, record_override, single_stream):
    rank = 2
    dev = torch.device(f"cuda:{rank}")
    post = SimpleNamespace(device=dev, cuda_stream=123, wait_stream=Mock())
    copy = (
        post
        if single_stream
        else SimpleNamespace(device=dev, cuda_stream=456, wait_stream=Mock())
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: rank)
    module = Mock(spec_set=("post_sdma", "wait_and_copy"))
    ag = CcoSdmaAllGather(SimpleNamespace(is_valid=True), 1, 2, module, 64, post, copy)
    options = {} if record_override is None else {"record_streams": record_override}

    def tensor(shape, pointer, dtype=torch.int32, contiguous=True):
        return SimpleNamespace(
            device=dev,
            shape=shape,
            dtype=dtype,
            ndim=len(shape),
            nbytes=shape[0] * shape[1] * 4,
            data_ptr=lambda: pointer,
            is_contiguous=lambda: contiguous,
            record_stream=Mock(),
        )

    source = tensor((1, 8), 384)
    output = tensor((WORLD, 8), 640)
    for invalid in (
        tensor((1, 8), 640),
        tensor((WORLD, 4), 640),
        tensor((WORLD, 8), 640, dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="output must match"):
            ag.all_gather(invalid, source, post)
    for ptr in (160, 336, 400):  # Wrong rank, partial local, partial at start.
        with pytest.raises(ValueError, match="exact local shard"):
            ag.all_gather(tensor((WORLD, 8), ptr), source, post)
    for invalid in (tensor((WORLD, 8), 648), tensor((WORLD, 8), 640, contiguous=False)):
        with pytest.raises(ValueError, match="contiguous 16-byte-aligned"):
            ag.all_gather(invalid, source, post)
    for invalid in (tensor((1, 0), 384), tensor((1, 7), 384), tensor((1, 20), 384)):
        with pytest.raises(ValueError, match="nonempty 16-byte-aligned shard"):
            ag.post_sdma(invalid, post)
    for invalid in (tensor((1, 8), 392), tensor((1, 8), 384, contiguous=False)):
        with pytest.raises(ValueError, match="contiguous 16-byte-aligned"):
            ag.post_sdma(invalid, post)
    with pytest.raises(RuntimeError, match="no CCO SDMA post"):
        ag.wait_and_copy(output, copy)
    assert not module.mock_calls

    for _ in range(2):
        ag.post_sdma(source, post, **options)
        with pytest.raises(RuntimeError, match="unpaired"):
            ag.post_sdma(source, post)
        with pytest.raises(ValueError, match="output must match"):
            ag.wait_and_copy(tensor((1, 8), 640), copy)
        ag.wait_and_copy(output, copy, **options)
    assert module.post_sdma.call_count == module.wait_and_copy.call_count == 2
    module.post_sdma.assert_called_with(1, 2, 384, 64, 32, single_stream, 123)
    copy_tail = (64, 32, single_stream, copy.cuda_stream)
    module.wait_and_copy.assert_called_with(1, 2, 384, 640, *copy_tail)
    assert copy.wait_stream.call_args_list == (
        [] if single_stream else [((post,), {})] * 2
    )
    post.wait_stream.assert_not_called()  # Next split post can overlap the copy.

    ag.all_gather(output, source, post, **options)
    module.post_sdma.assert_called_with(1, 2, 384, 64, 32, single_stream, 123)
    module.wait_and_copy.assert_called_with(1, 2, 384, 640, *copy_tail)
    if single_stream:
        post.wait_stream.assert_not_called()
    else:
        post.wait_stream.assert_called_once_with(copy)
    if record_override is None:
        source_calls = [((post,), {})] + ([] if single_stream else [((copy,), {})])
        assert source.record_stream.call_args_list == source_calls * 3
        assert output.record_stream.call_args_list == [((copy,), {})] * 3
    else:
        source.record_stream.assert_not_called()
        output.record_stream.assert_not_called()

    ag.all_gather(tensor((WORLD, 8), 320), source, post, **options)
    module.wait_and_copy.assert_called_with(1, 2, 384, 320, *copy_tail)
    ag.all_gather(tensor((WORLD, 8), 416), source, post, **options)
    module.wait_and_copy.assert_called_with(1, 2, 384, 416, *copy_tail)


def test_onehop_posts_into_two_dense_slots_and_releases_after_read(monkeypatch):
    rank, capacity = 2, 64
    device = torch.device(f"cuda:{rank}")
    side = Mock(device=device, cuda_stream=123)
    compute = Mock(device=device, cuda_stream=456)
    another_compute = Mock(device=device, cuda_stream=789)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: rank)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = Mock()
    comm = calls.comm
    comm.is_valid = True
    module = calls.module
    buf = torch.empty(2 * WORLD * capacity, dtype=torch.uint8)
    views = buf.chunk(2)
    ag = CcoSdmaOneHopAllGather(
        comm, 1, 2, 3, module, capacity, side, buf.data_ptr(), views
    )
    source = Mock(device=device, shape=(2, 8), ndim=2, dtype=torch.bfloat16, nbytes=32)
    source.data_ptr.return_value = 384
    source.is_contiguous.return_value = True
    with pytest.raises(RuntimeError, match="no one-hop"):
        ag.release_credit(compute)
    source.data_ptr.return_value = 392
    with pytest.raises(ValueError, match="16-byte-aligned"):
        ag.post_sdma(source, side)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="eager-only"):
        ag.post_sdma(source, side)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    source.data_ptr.return_value = 384
    for epoch, (rows, stream) in enumerate(
        [(2, compute), (1, compute), (4, another_compute), (3, another_compute)], 1
    ):
        source.shape = (rows, 8)
        source.nbytes = rows * 16
        view = ag.post_sdma(source, side)
        ptr = views[epoch & 1].data_ptr()
        assert (view.data_ptr(), view.shape, view.dtype) == (
            ptr,
            (WORLD * rows, 8),
            source.dtype,
        )
        module.onehop_post_and_self_copy_and_wait.assert_called_with(
            1, 2, 3, 384, ptr + rank * source.nbytes, capacity, source.nbytes, 123
        )
        with pytest.raises(RuntimeError, match="unreleased"):
            ag.post_sdma(source, side)
        with pytest.raises(RuntimeError, match="unreleased"):
            ag.close()
        assert module.onehop_release_credit.call_count == epoch - 1
        ag.release_credit(stream)
        module.onehop_release_credit.assert_called_with(1, 3, stream.cuda_stream)
    source.record_stream.assert_called_with(side)
    another_compute.wait_stream.assert_called_once_with(compute)
    compute.wait_stream.assert_not_called()
    ag.close()
    ag.close()
    side.synchronize.assert_called_once_with()
    another_compute.synchronize.assert_called_once_with()
    comm.destroy.assert_called_once_with()
    module.ext_vmm_free.assert_called_once_with(buf.data_ptr(), buf.numel())
    assert [call[0] for call in calls.mock_calls[-2:]] == [
        "comm.destroy",
        "module.ext_vmm_free",
    ]


@pytest.mark.parametrize(
    "onehop,failure",
    [(False, "disconnected"), (True, "disconnected"), (True, "view"), (True, None)],
)
def test_collective_setup_and_cleanup(monkeypatch, caplog, onehop, failure):
    rank_state = local()
    barrier = Barrier(WORLD, timeout=5)
    gathered = [None] * WORLD
    comms = [Mock() for _ in range(WORLD)]
    streams = [Mock(device=torch.device(f"cuda:{rank}")) for rank in range(WORLD)]
    module = Mock()
    group = object()

    def gather(output, value, *, group):
        gathered[rank_state.rank] = value
        barrier.wait()
        output[:] = gathered
        barrier.wait()

    def make_flag(size, *, dtype, device):
        rank = device.index
        assert size == 1 and dtype == torch.int32

        def item():
            streams[rank].synchronize.assert_called_once_with()
            return int(failure != "disconnected" or rank != 3)

        return SimpleNamespace(data_ptr=lambda: rank + 1, item=item)

    for rank, comm in enumerate(comms):
        comm.create_dev_comm.return_value = SimpleNamespace(
            ptr=rank + 1, lsa_size=WORLD, lsa_rank=rank, _dev_comm=Mock()
        )

    def init(size, rank, uid, *, per_rank_vmm):
        assert (size, uid, per_rank_vmm) == (WORLD, b"uid", 4 << 30)
        return comms[rank]

    cco = SimpleNamespace(
        CCODevCommRequirements=SimpleNamespace,
        GDA_CONNECTION_NONE=0,
        Communicator=SimpleNamespace(
            init=init, get_unique_id=lambda: b"uid", register_external_window=object()
        ),
    )
    monkeypatch.setitem(sys.modules, "mori", SimpleNamespace(cco=cco))
    monkeypatch.setenv("MORI_ENABLE_SDMA", "1")
    monkeypatch.setenv("CCO_UNCACHED_WINDOW", "1")
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch, "empty", make_flag)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(f"{CcoSdmaAllGather.__module__}._load_module", lambda: module)

    data_size = 2 * WORLD * 64

    def vmm_alloc(size):
        assert size == data_size
        return 0x10000 * (rank_state.rank + 1)

    def as_view(ptr, size, device):
        assert (ptr - 0x10000 * (device.index + 1), size) in (
            (0, data_size // 2),
            (data_size // 2, data_size // 2),
        )
        if failure == "view" and device.index == 3:
            raise RuntimeError("test view failure")
        return Mock()

    module.ext_vmm_alloc.side_effect = vmm_alloc
    monkeypatch.setattr(f"{CcoSdmaAllGather.__module__}._as_uint8_view", as_view)

    def create(rank):
        rank_state.rank = rank
        group_info = SimpleNamespace(
            world_size=WORLD,
            cpu_group=group,
            rank_in_group=rank,
            device=streams[rank].device,
        )
        if onehop:
            return CcoSdmaOneHopAllGather.try_create(group_info, 64, streams[rank])
        return CcoSdmaAllGather.try_create(group_info, 64, streams[rank])

    with ThreadPoolExecutor(max_workers=WORLD) as pool:
        handles = list(pool.map(create, range(WORLD)))
    if failure is not None:
        assert handles == [None] * WORLD
    else:
        assert all(isinstance(handle, CcoSdmaOneHopAllGather) for handle in handles)
        for handle in handles:
            handle.close()
    assert module.init.call_count == (0 if onehop else WORLD)
    assert module.onehop_init.call_count == (
        WORLD if onehop and failure != "view" else 0
    )
    for rank, comm in enumerate(comms):
        comm.destroy.assert_called_once_with()
        ptr = 0x10000 * (rank + 1)
        if onehop:
            comm.alloc_mem.assert_called_once_with(4096)
            module.ext_vmm_free.assert_any_call(ptr, data_size)
        if failure == "view":
            comm.register_window.assert_not_called()
            comm.register_external_window.assert_not_called()
            comm.create_dev_comm.assert_not_called()
            continue
        if onehop:
            comm.register_window.assert_called_once_with(
                comm.alloc_mem.return_value.ptr, 4096
            )
            comm.register_external_window.assert_called_once_with(ptr, data_size)
        assert comm.create_dev_comm.call_args.args[0].sdma_queue_count == 2
        module.has_queues.assert_any_call(
            comm.create_dev_comm.return_value._dev_comm.host_ptr, 2
        )
    if onehop:
        assert module.ext_vmm_free.call_count == WORLD
    if failure == "disconnected":
        assert caplog.text.count("disconnected CCO SDMA peer pair") == WORLD
    elif failure == "view":
        assert caplog.text.count("test view failure") == WORLD


@pytest.mark.parametrize("revision", ["checkout", "f39fa765"])
def test_hip_source(revision, tmp_path):
    assert "#include <mori/cco/cco.hpp>" in HEADER.read_text()
    mori = ROOT.parent / "mori"
    include = Path(os.getenv("SGLANG_MORI_CCO_INCLUDE", str(mori / "include")))
    if not (include / "mori/cco/cco.hpp").is_file():
        pytest.skip("UNVERIFIED: MORI header not available")
    if revision != "checkout":
        if not (mori / ".git").exists():
            pytest.skip("UNVERIFIED: pinned MORI git object not available")
        include = tmp_path / "include"
        for header in ("mori/cco/cco.hpp", "mori/utils/hip_compat.hpp"):
            source = subprocess.check_output(
                ["git", "-C", str(mori), "show", f"{revision}:include/{header}"]
            )
            pinned = include / header
            pinned.parent.mkdir(parents=True)
            pinned.write_bytes(source)
    hipcc = os.getenv("HIPCC") or shutil.which("hipcc")
    if hipcc is None:
        pytest.skip("UNVERIFIED: HIP syntax check requires hipcc")
    tvm_ffi = importlib.util.find_spec("tvm_ffi")
    if tvm_ffi is None:
        pytest.skip("UNVERIFIED: HIP syntax check requires TVM FFI headers")
    tvm_include = Path(tvm_ffi.origin).parent / "include"
    # Compile the actual header and instantiate the same FFI exports as load_jit.
    unit = tmp_path / "cco_ag.cu"
    unit.write_text(
        "#include <tvm/ffi/function.h>\n"
        f'#include "{HEADER}"\n'
        "namespace sglang {\n"
        + "".join(
            f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({n}, (mori_ccosdma_ag::{n}));\n"
            for n in (
                "window_bytes",
                "has_queues",
                "init",
                "post_sdma",
                "wait_and_copy",
                "onehop_init",
                "onehop_post_and_self_copy_and_wait",
                "onehop_release_credit",
                "ext_vmm_alloc",
                "ext_vmm_free",
            )
        )
        + "}\n"
    )
    cmd = [
        hipcc,
        "-x",
        "hip",
        "-std=c++20",
        "--offload-arch=gfx950",
        "-fsyntax-only",
        "-DBUILD_CCO_SDMA=1",
        f"-I{include}",
        f"-I{tvm_include}",
        str(unit),
    ]
    subprocess.run(cmd, check=True)
    print(f"{revision}: hipcc exit 0: {shlex.join(cmd)}")
