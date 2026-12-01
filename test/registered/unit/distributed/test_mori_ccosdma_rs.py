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

from sglang.srt.distributed.device_communicators.mori_ccosdma_rs import (
    CcoSdmaReduceScatter,
    MoriHipInitError,
    clear_peer_access_already_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

WORLD = 8
EPOCHS = 10
ROOT = Path(__file__).resolve().parents[4]
HEADER = ROOT / "python/sglang/kernels/jit/csrc/distributed/mori_ccosdma_rs_hip.cuh"


@pytest.mark.parametrize("error", [0, 704, 700])
def test_clear_peer_access_already_enabled(monkeypatch, error):
    import ctypes

    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    get_last_error = Mock(return_value=error)
    load = Mock(return_value=SimpleNamespace(hipGetLastError=get_last_error))
    monkeypatch.setattr(ctypes, "CDLL", load)
    if error == 700:
        with pytest.raises(MoriHipInitError, match="HIP error 700"):
            clear_peer_access_already_enabled()
    else:
        clear_peer_access_already_enabled()
    load.assert_called_once_with("libamdhip64.so")
    get_last_error.assert_called_once_with()


@pytest.mark.parametrize("single_stream", (True, False), ids=("fused", "split"))
@pytest.mark.parametrize("queues", (2, 4))
@pytest.mark.parametrize("seed", range(8))
def test_ping_pong_credit_and_arrival(seed, queues, single_stream):
    # Device epochs survive replay; host arguments never change. Independently
    # scheduled stripes may arrive out of order across queues on the same peer.
    rng = random.Random(seed)
    post = [1] * WORLD  # Next epoch to ring doorbells, not to finish posting.
    consume = [1] * WORLD
    blocks_left = [0] * WORLD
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
            # reduce stream, so the prior reduction also has to finish.
            if (
                e <= EPOCHS
                and drained(rank, e - 1)
                and (not single_stream or consume[rank] == e)
                and (e <= 2 or min(credit[rank][e & 1]) >= e - 2)
            ):
                ready.append(("post", rank, e))
            e = consume[rank]
            if blocks_left[rank]:
                ready.append(("block_done", rank, e))
            elif (
                post[rank] > e
                and drained(rank, e)
                and all(
                    min(signals[rank][src]) >= e for src in range(WORLD) if src != rank
                )
            ):
                ready.append(("reduce", rank, e))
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
            inbox[dst][e & 1][src][q] = e
            signals[dst][src][q] += 1
        elif op == "reduce":
            blocks_left[rank] = 1 + (e + rank) % 4
        else:
            assert op == "block_done"
            for src in range(WORLD):
                # The local contribution comes directly from input, not the inbox.
                assert inbox[rank][slot][src] == [None if src == rank else e] * queues
            blocks_left[rank] -= 1
            if blocks_left[rank] == 0:
                for src in range(WORLD):
                    credit[src][slot][rank] = e
                consume[rank] += 1
    assert not inflight
    assert signals[0][1:] == [[EPOCHS] * queues] * (WORLD - 1)


@pytest.mark.parametrize("options", [{}, {"record_streams": False}])
@pytest.mark.parametrize("single_stream", (True, False), ids=("2-kernel", "3-kernel"))
def test_enqueue_protocol_and_validation(monkeypatch, options, single_stream):
    dev = torch.device("cuda:0")
    post = SimpleNamespace(device=dev, cuda_stream=123, wait_stream=Mock())
    reduce = (
        post
        if single_stream
        else SimpleNamespace(device=dev, cuda_stream=456, wait_stream=Mock())
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    module = Mock(spec_set=("post", "post_and_wait", "consume"))
    post_call = module.post_and_wait if single_stream else module.post
    unused_post_call = module.post if single_stream else module.post_and_wait
    consume_tail = (32, 0, int(single_stream), reduce.cuda_stream)
    rs = CcoSdmaReduceScatter(
        SimpleNamespace(is_valid=True), 1, 2, module, 64, post, reduce, **options
    )

    def tensor(shape, pointer):
        return SimpleNamespace(
            device=dev,
            shape=shape,
            dtype=torch.bfloat16,
            ndim=2,
            nbytes=shape[0] * shape[1] * 2,
            data_ptr=lambda: pointer,
            is_contiguous=lambda: True,
            record_stream=Mock(),
        )

    source = tensor((WORLD, 16), 160)
    output = tensor((1, 16), 320)
    with pytest.raises(ValueError, match="output must match"):
        rs.reduce_scatter_async(tensor((2, 16), 320), source, post)
    with pytest.raises(ValueError, match="partially overlap"):
        rs.reduce_scatter_async(tensor((1, 16), 176), source, post)
    assert not module.mock_calls
    for _ in range(2):
        rs.post_sdma(source, post)
        with pytest.raises(RuntimeError, match="unpaired"):
            rs.post_sdma(source, post)
        rs.wait_and_reduce(output, reduce)
    assert post_call.call_count == module.consume.call_count == 2
    post_call.assert_called_with(1, 2, 64, 160, 32, 123)
    module.consume.assert_called_with(1, 2, 64, 160, 320, *consume_tail)
    assert reduce.wait_stream.call_count == (0 if single_stream else 2)
    if options.get("record_streams", True):
        source_calls = [((post,), {})]
        if not single_stream:
            source_calls.append(((reduce,), {}))
        assert source.record_stream.call_args_list == source_calls * 2
        assert output.record_stream.call_args_list == [((reduce,), {})] * 2
    else:
        source.record_stream.assert_not_called()
        output.record_stream.assert_not_called()
    post.wait_stream.assert_not_called()  # next split post can overlap reduction
    rs.reduce_scatter_async(output, source, post)
    post_call.assert_called_with(1, 2, 64, 160, 32, 123)
    module.consume.assert_called_with(1, 2, 64, 160, 320, *consume_tail)
    if single_stream:
        post.wait_stream.assert_not_called()
    else:
        post.wait_stream.assert_called_once_with(reduce)
    rs.reduce_scatter_async(tensor((1, 16), 160), source, post)
    module.consume.assert_called_with(1, 2, 64, 160, 160, *consume_tail)
    unused_post_call.assert_not_called()


def test_disconnected_peer_pair_falls_back_on_all_ranks(monkeypatch, caplog):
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
            return int(rank != 3)

        return SimpleNamespace(data_ptr=lambda: rank + 1, item=item)

    for rank, comm in enumerate(comms):
        comm.create_dev_comm.return_value = SimpleNamespace(
            ptr=rank + 1, lsa_size=WORLD, lsa_rank=rank, _dev_comm=Mock()
        )
    cco = SimpleNamespace(
        CCODevCommRequirements=SimpleNamespace,
        GDA_CONNECTION_NONE=0,
        Communicator=SimpleNamespace(
            init=lambda size, rank, uid, **kwargs: comms[rank],
            get_unique_id=lambda: b"uid",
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
    monkeypatch.setattr(
        f"{CcoSdmaReduceScatter.__module__}._load_module", lambda: module
    )

    def create(rank):
        rank_state.rank = rank
        return CcoSdmaReduceScatter.try_create(
            SimpleNamespace(
                world_size=WORLD,
                cpu_group=group,
                rank_in_group=rank,
                device=streams[rank].device,
            ),
            max_shard_bytes=64,
            post_stream=streams[rank],
            enabled=True,
        )

    with ThreadPoolExecutor(max_workers=WORLD) as pool:
        assert list(pool.map(create, range(WORLD))) == [None] * WORLD
    assert module.init.call_count == WORLD
    for comm in comms:
        comm.destroy.assert_called_once_with()
        assert comm.create_dev_comm.call_args.args[0].sdma_queue_count == 2
        module.has_queues.assert_any_call(
            comm.create_dev_comm.return_value._dev_comm.host_ptr, 2
        )
    assert caplog.text.count("disconnected CCO SDMA peer pair") == WORLD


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
        source = subprocess.check_output(
            ["git", "-C", str(mori), "show", f"{revision}:include/mori/cco/cco.hpp"]
        )
        include = tmp_path / "include"
        pinned = include / "mori/cco/cco.hpp"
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
    unit = tmp_path / "cco_rs.cu"
    unit.write_text(
        "#include <tvm/ffi/function.h>\n"
        f'#include "{HEADER}"\n'
        "namespace sglang {\n"
        + "".join(
            f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({n}, (mori_ccosdma_rs::{n}));\n"
            for n in (
                "window_bytes",
                "has_queues",
                "init",
                "post",
                "post_and_wait",
                "consume",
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
