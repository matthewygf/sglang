import builtins
import sys
import weakref
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.distributed.device_communicators import mori_sdma_overlap as overlap
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.residual import attn_bank, attn_bank_hip
from sglang.srt.layers.layer_boundary.residual.add_norm import REPLACE_AT_EXIT
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.kimi_k3_amd import kimi_k3_hip, moe
from sglang.test.boundary_fixtures import Norm, parallel_of, planning
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WORLD_SIZE, T, H = 8, 16, 32
ROWS_PER_RANK = T // WORLD_SIZE


def _tensors(reduce_scatter, rows=ROWS_PER_RANK, cols=H, dtype=torch.bfloat16):
    shard = torch.zeros(rows, cols, dtype=dtype)
    full = torch.zeros(rows * WORLD_SIZE, cols, dtype=dtype)
    return (shard, full) if reduce_scatter else (full, shard)


def _start(reduce_scatter):
    return (
        overlap.try_start_sdma_reduce_scatter
        if reduce_scatter
        else overlap.try_start_sdma_all_gather
    )


@pytest.fixture
def eager_hip(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", "1")
    monkeypatch.setenv("MORI_ENABLE_SDMA", "1")
    monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "0")
    monkeypatch.setattr(overlap, "_owner", None)
    monkeypatch.setattr(overlap, "_state", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # Use CPU storage/math and replace only the HIP/stream interfaces.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.Tensor, "record_stream", Mock())
    device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device.index)
    group = SimpleNamespace(
        world_size=WORLD_SIZE,
        rank_in_group=0,
        ranks=list(range(WORLD_SIZE)),
        cpu_group=object(),
        device=device,
    )
    current = SimpleNamespace(device=device, wait_stream=Mock())
    stream = SimpleNamespace(device=device, wait_stream=Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(overlap, "get_eager_tp_side_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    return group, stream, current


@pytest.fixture
def fake_mori(monkeypatch):
    def all_gather_object(output, value, *, group):
        output[:] = [value] * len(output)

    def broadcast_object_list(output, *, src, group):
        assert src == 0
        output[:] = [b"uid"]

    monkeypatch.setattr(overlap.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(overlap.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(overlap.dist, "get_world_size", lambda group: WORLD_SIZE)
    monkeypatch.setattr(overlap.dist, "barrier", Mock())
    monkeypatch.setattr(
        overlap.CcoSdmaReduceScatter, "try_create", Mock(return_value=None)
    )
    monkeypatch.setattr(overlap.CcoSdmaAllGather, "try_create", Mock(return_value=None))
    monkeypatch.setattr(
        overlap.CcoSdmaOneHopAllGather, "try_create", Mock(return_value=None)
    )

    names = ["mori", "mori.ccl", "mori.ccl.collective", "mori.shmem", "mori.shmem.api"]
    mori, ccl, collective, shmem, api = [ModuleType(name) for name in names]
    for module in (mori, ccl, collective, shmem, api):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    mori.ccl, mori.shmem = ccl, shmem
    mori.cpp = SimpleNamespace(AllgatherSdmaHandle=object(), All2allSdmaHandle=object())
    collective._ensure_ccl_jit = Mock()
    api._ensure_shmem_module = Mock()
    shmem.MORI_SHMEM_INIT_WITH_UNIQUEID = 2
    shmem.shmem_get_unique_id = Mock(return_value=b"uid")
    shmem.shmem_init_attr = Mock(return_value=0)
    shmem.shmem_mype = Mock(return_value=0)
    shmem.shmem_npes = Mock(return_value=WORLD_SIZE)
    ccl.AllgatherSdma = Mock(return_value=Mock(start_async=Mock(return_value=True)))
    ccl.All2allSdma = Mock(return_value=Mock(start_async=Mock(return_value=True)))
    return mori


@pytest.mark.parametrize(
    "env_value, enabled", [(None, False), ("0", False), ("1", True), ("true", True)]
)
def test_env_bool(monkeypatch, env_value, enabled):
    if env_value is None:
        monkeypatch.delenv("SGLANG_AMD_SDMA_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", env_value)
    assert overlap.sdma_overlap_enabled() is enabled


@pytest.mark.parametrize("env_value", [None, "0"])
def test_default_off_does_not_import_mori(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("SGLANG_AMD_SDMA_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", env_value)
    real_import = builtins.__import__
    imports = []

    def track_import(name, *args, **kwargs):
        if name.split(".")[0] == "mori":
            imports.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)
    # Even accessing TP metadata would be unexpected on the disabled path.
    overlap.maybe_init_sdma_overlap(object())
    for rs in (False, True):
        assert _start(rs)(*_tensors(rs), object(), object()) is None
    assert imports == []


@pytest.mark.parametrize("rs", [False, True])
@pytest.mark.parametrize(
    "guard",
    [
        "capture",
        "deterministic",
        "single_rank",
        "wide_tp",
        "no_cpu_group",
        "unavailable",
        "non_hip",
        "no_stream",
        "wrong_device",
        "non_contiguous",
        "misaligned_bytes",
        "misaligned_pointer",
        "dtype",
        "shape",
        "capacity",
    ],
)
def test_ineligible_falls_back(monkeypatch, eager_hip, rs, guard):
    group, stream, _ = eager_hip
    init = Mock(side_effect=AssertionError("ineligible call tried MORI setup"))
    monkeypatch.setattr(overlap, "_get_state", init)
    output, input = _tensors(rs)
    if guard == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif guard == "deterministic":
        monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    elif guard == "single_rank":
        group.world_size = 1
    elif guard == "wide_tp":
        group.world_size = 16
    elif guard == "no_cpu_group":
        group.cpu_group = None
    elif guard == "unavailable":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif guard == "non_hip":
        monkeypatch.setattr(torch.version, "hip", None)
    elif guard == "no_stream":
        stream = None
    elif guard == "wrong_device":
        output = output.to("meta")
    elif guard == "non_contiguous":
        output = output.T.contiguous().T
    elif guard == "misaligned_bytes":
        output, input = _tensors(rs, rows=1, cols=3)
    elif guard == "misaligned_pointer":
        input = input.new_empty(input.numel() + 1)[1:].view(input.shape)
    elif guard == "dtype":
        output, input = _tensors(rs, dtype=torch.int32)
    elif guard == "shape":
        input = input[:-1]
    elif guard == "capacity":
        monkeypatch.setattr(overlap, "_TRANSIT_BYTES", 4)
    assert _start(rs)(output, input, group, stream) is None
    init.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["import", "shmem", "ag", "a2a", "peer", "topology"]
)
def test_mori_setup_failure_disables_once(
    monkeypatch, caplog, eager_hip, fake_mori, failure
):
    group, stream, _ = eager_hip
    if failure == "import":
        monkeypatch.setitem(sys.modules, "mori", None)
    elif failure == "shmem":
        fake_mori.shmem.shmem_init_attr.return_value = -1
    elif failure == "ag":
        fake_mori.ccl.AllgatherSdma.side_effect = RuntimeError("AG constructor failed")
    elif failure == "a2a":
        fake_mori.ccl.All2allSdma.side_effect = RuntimeError("A2A constructor failed")
    else:
        gather = overlap.dist.all_gather_object

        def remote_setup_failure(output, value, *, group):
            gather(output, value, group=group)
            if failure == "peer" and value is None:
                output[1] = "ImportError: missing MORI on peer"
            elif failure == "topology":
                output[1] = value + "-other-node"

        monkeypatch.setattr(overlap.dist, "all_gather_object", remote_setup_failure)

    for rs in (False, True):
        assert _start(rs)(*_tensors(rs), group, stream) is None
    assert caplog.text.count("Disabling MORI SDMA overlap:") == 1
    stream.wait_stream.assert_not_called()
    overlap.dist.barrier.assert_not_called()
    if failure in ("import", "peer", "topology"):
        fake_mori.shmem.shmem_init_attr.assert_not_called()


def test_all_gather_uses_element_count_and_split_wait(eager_hip, fake_mori):
    group, stream, current = eager_hip
    output, input = _tensors(False)
    ag = fake_mori.ccl.AllgatherSdma.return_value
    handle = overlap.try_start_sdma_all_gather(output, input, group, stream)
    assert isinstance(handle, overlap.SdmaAllGather)
    stream.wait_stream.assert_called_once_with(current)
    # collective.py:308-314 converts count * element_size to U32 words.
    ag.start_async.assert_called_once_with(
        input, output, ROWS_PER_RANK * H, stream=stream
    )
    ag.wait_async.assert_not_called()
    with pytest.raises(RuntimeError, match="already pending"):
        overlap.try_start_sdma_all_gather(output, input, group, stream)
    handle.finish()
    ag.wait_async.assert_called_once_with(stream=stream)
    with pytest.raises(RuntimeError, match="not pending"):
        handle.finish()


@pytest.mark.parametrize("abort", [False, True])
def test_cco_all_gather_split_enqueue(eager_hip, fake_mori, abort):
    group, stream, current = eager_hip
    cco = Mock(spec=["post_sdma", "wait_and_copy"])
    create = overlap.CcoSdmaAllGather.try_create
    create.return_value = cco
    overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    output, input = _tensors(False)
    if abort:
        # The local shard may alias its output slot, including on nonzero ranks.
        group.rank_in_group = 3
        input = output.narrow(0, group.rank_in_group * ROWS_PER_RANK, ROWS_PER_RANK)
    start = overlap.try_start_sdma_all_gather
    handle = start(output, input, group, stream)
    assert isinstance(handle, overlap.SdmaAllGather)
    assert overlap._state.cco_ag.pending is handle
    stream.wait_stream.assert_called_once_with(current)
    create.assert_called_once_with(
        group, 32 * 1024 * 1024, stream, sdma_queue_count=2, record_streams=False
    )
    cco.post_sdma.assert_called_once_with(input, stream=stream)
    cco.wait_and_copy.assert_not_called()
    with pytest.raises(RuntimeError, match="already pending"):
        start(output, input, group, stream)

    def assert_drained(stream):
        cco.wait_and_copy.assert_called_once_with(output, stream=stream)

    current.wait_stream.side_effect = assert_drained
    if abort:
        handle.abort()
        handle.abort()
        current.wait_stream.assert_called_once_with(stream)
        with pytest.raises(RuntimeError, match="tainted"):
            start(output, input, group, stream)
    else:
        handle.finish()
        current.wait_stream.assert_not_called()
    cco.post_sdma.assert_called_once_with(input, stream=stream)
    cco.wait_and_copy.assert_called_once_with(output, stream=stream)
    assert not overlap._state.has_pending()
    assert overlap._state.tainted is abort
    torch.Tensor.record_stream.assert_not_called()
    fake_mori.shmem.shmem_init_attr.assert_not_called()
    fake_mori.ccl.AllgatherSdma.assert_not_called()
    overlap.dist.barrier.assert_not_called()


@pytest.mark.parametrize(
    "guard", ["input", "output", "shard_bytes", "capacity", "overlap"]
)
def test_cco_all_gather_declines_before_post(monkeypatch, eager_hip, fake_mori, guard):
    group, stream, _ = eager_hip
    overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    cco = overlap.CcoSdmaAllGather.try_create.return_value = Mock()
    overlap.maybe_init_sdma_overlap(group)
    output, input = _tensors(False)
    if guard == "input":
        input = input.new_empty(input.numel() + 2)[2:].view_as(input)
    elif guard == "output":
        output = output.new_empty(output.numel() + 2)[2:].view_as(output)
    elif guard == "shard_bytes":
        output, input = _tensors(False, rows=1, cols=6)
    elif guard == "capacity":
        # Bypass the common transit limit to exercise the CCO shard limit itself.
        input = torch.empty(32 * 1024 * 1024 // 2 + 8, dtype=torch.bfloat16)
        output = input.new_empty(WORLD_SIZE * input.numel())
        monkeypatch.setattr(overlap, "_TRANSIT_BYTES", output.nbytes)
    elif guard == "overlap":
        input = output.view(-1)[8 : 8 + input.numel()].view_as(input)
    assert overlap.try_start_sdma_all_gather(output, input, group, stream) is None
    cco.post_sdma.assert_not_called()
    stream.wait_stream.assert_not_called()
    fake_mori.ccl.AllgatherSdma.assert_not_called()
    assert not overlap._state.has_pending()
    assert not overlap._state.tainted


@pytest.mark.parametrize("failure", [None, RuntimeError, overlap.MoriHipInitError])
def test_cco_all_gather_setup_failure(eager_hip, fake_mori, caplog, failure):
    group, stream, _ = eager_hip
    rs = overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    create = overlap.CcoSdmaAllGather.try_create
    if failure is not None:
        create.side_effect = failure("AG setup failed")
    if failure is overlap.MoriHipInitError:
        with pytest.raises(failure, match="AG setup failed"):
            overlap.maybe_init_sdma_overlap(group)
        assert overlap._state is None
    else:
        overlap.maybe_init_sdma_overlap(group)
        assert overlap._state.cco_ag is None
        assert overlap._state.cco_rs.op is rs
        assert overlap._state.stream is stream
        assert (
            overlap.try_start_sdma_all_gather(*_tensors(False), group, stream) is None
        )
        assert ("CCO SDMA AllGather unavailable:" in caplog.text) == (
            failure is not None
        )
    create.assert_called_once()
    fake_mori.shmem.shmem_init_attr.assert_not_called()
    fake_mori.ccl.AllgatherSdma.assert_not_called()


@pytest.mark.parametrize(
    "guard", ["capture", "too_large", "size", "pointer", "unavailable"]
)
def test_onehop_declines_before_post(monkeypatch, eager_hip, fake_mori, guard):
    group, side, _ = eager_hip
    overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    op = Mock()
    if guard != "unavailable":
        overlap.CcoSdmaOneHopAllGather.try_create.return_value = op
    overlap.maybe_init_sdma_overlap(group, stream=side)
    _, source = _tensors(False)
    if guard == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif guard == "too_large":
        source = torch.empty(
            (overlap._CCO_MAX_SHARD_BYTES // 2 + 8,), dtype=source.dtype
        )
    elif guard == "size":
        source = torch.empty(6, dtype=source.dtype)
    elif guard == "pointer":
        source = torch.empty(12, dtype=source.dtype)[4:]
        assert source.data_ptr() % 16 == 8 and source.nbytes % 16 == 0
    assert overlap.try_start_sdma_all_gather_1hop(source, group, side) == (None, None)
    op.post_sdma.assert_not_called()
    side.wait_stream.assert_not_called()
    assert not overlap._state.has_pending()


@pytest.mark.parametrize("action", ["release", "abort", "release_failure"])
def test_onehop_handle_pairs_enqueues(eager_hip, fake_mori, action):
    group, side, compute = eager_hip
    overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    calls = Mock()
    op = overlap.CcoSdmaOneHopAllGather.try_create.return_value = calls.op
    side.record_event = calls.record_event
    compute.wait_stream = calls.join_stream
    compute.wait_event = calls.wait_event
    target, source = _tensors(False)
    op.post_sdma.return_value = target
    handle, view = overlap.try_start_sdma_all_gather_1hop(source, group, side)
    assert view is target
    overlap.CcoSdmaOneHopAllGather.try_create.assert_called_once_with(
        group, overlap._CCO_MAX_SHARD_BYTES, side
    )
    side.wait_stream.assert_called_once_with(compute)
    op.post_sdma.assert_called_once_with(source, stream=side)
    with pytest.raises(RuntimeError, match="already pending"):
        overlap.try_start_sdma_all_gather(target, source, group, side)
    with pytest.raises(RuntimeError, match="not ready"):
        handle.release_credit(compute)
    if action == "abort":
        handle.abort()
        assert [call[0] for call in calls.mock_calls] == [
            "op.post_sdma",
            "join_stream",
            "op.release_credit",
        ]
    else:
        compute.wait_event(handle.finish())
        assert overlap._state.has_pending()
        assert not overlap._state.has_pending(allow_1hop_borrow=True)
        if action == "release_failure":
            op.release_credit.side_effect = ValueError("launch failed")
            with pytest.raises(ValueError, match="launch failed"):
                handle.release_credit(compute)
        else:
            handle.release_credit(compute)
        assert [call[0] for call in calls.mock_calls] == [
            "op.post_sdma",
            "record_event",
            "wait_event",
            "op.release_credit",
        ]
    handle.abort()  # Never return credit twice.
    op.release_credit.assert_called_once_with(compute)
    assert not overlap._state.has_pending()
    assert overlap._state.tainted == (action != "release")


def test_reduce_scatter_uses_peer_word_count_and_fp32_sum(eager_hip, fake_mori):
    group, stream, _ = eager_hip
    # [source, destination, rows per destination, hidden]; test a nonzero rank
    # using the source-major transpose produced by an all-to-all.
    generator = torch.Generator().manual_seed(31)
    send = torch.randn(WORLD_SIZE, WORLD_SIZE, ROWS_PER_RANK, H, generator=generator)
    send = send.bfloat16()
    group.rank_in_group = 3
    fake_mori.shmem.shmem_mype.return_value = group.rank_in_group
    input = send[group.rank_in_group].flatten(0, 1)
    output = input.new_zeros(ROWS_PER_RANK, H)
    expected = send[:, group.rank_in_group].sum(dim=0, dtype=torch.float32).bfloat16()
    a2a = fake_mori.ccl.All2allSdma.return_value
    scratch = []

    def start(source, target, count, *, stream):
        assert source is input
        assert target.shape == (WORLD_SIZE, ROWS_PER_RANK, H)
        assert target.dtype == source.dtype
        # collective.py:185-191 forwards count unchanged to the U32 binding.
        assert count == ROWS_PER_RANK * H * source.element_size() // 4 == 32
        scratch.append(target)
        return True

    def wait(*, stream):
        scratch[-1].copy_(send.transpose(0, 1)[group.rank_in_group])

    a2a.start_async.side_effect = start
    a2a.wait_async.side_effect = wait
    for _ in range(2):
        output.zero_()
        handle = overlap.try_start_sdma_reduce_scatter(output, input, group, stream)
        assert isinstance(handle, overlap.SdmaReduceScatter)
        with pytest.raises(RuntimeError, match="already pending"):
            overlap.try_start_sdma_reduce_scatter(output, input, group, stream)
        assert torch.count_nonzero(output) == 0
        handle.finish()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert scratch[0] is scratch[1]
    fake_mori.ccl.All2allSdma.assert_called_once_with(
        group.rank_in_group, WORLD_SIZE, transit_buffer_size=2 * overlap._TRANSIT_BYTES
    )
    assert a2a.wait_async.call_count == 2


@pytest.mark.parametrize("lazy", [False, True])
def test_cco_reduce_scatter_split_enqueue(monkeypatch, eager_hip, fake_mori, lazy):
    group, side_stream, current = eager_hip
    cco = Mock(spec=["post_sdma", "wait_and_reduce"])
    create = overlap.CcoSdmaReduceScatter.try_create
    create.return_value = cco
    events = Mock()
    events.attach_mock(cco.post_sdma, "post_sdma")
    events.attach_mock(cco.wait_and_reduce, "wait_and_reduce")
    sync_error = AssertionError("unexpected host synchronization")
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=sync_error))
    monkeypatch.setattr(torch.Tensor, "item", Mock(side_effect=sync_error))
    side_stream.synchronize = Mock(side_effect=sync_error)
    current.synchronize = Mock(side_effect=sync_error)
    if not lazy:
        overlap.maybe_init_sdma_overlap(group)

    def guard_host_collective(fn):
        def guarded(*args, **kwargs):
            if overlap._state is not None:
                raise sync_error
            return fn(*args, **kwargs)

        return guarded

    for name in ("all_gather_object", "barrier"):
        fn = getattr(overlap.dist, name)
        monkeypatch.setattr(overlap.dist, name, guard_host_collective(fn))
    output, input = _tensors(True)
    handle = overlap.try_start_sdma_reduce_scatter(output, input, group, side_stream)
    side_stream.wait_stream.assert_called_once_with(current)
    with pytest.raises(RuntimeError, match="already pending"):
        overlap.try_start_sdma_all_gather(*_tensors(False), group, side_stream)
    events.compute()
    handle.finish()
    assert [c[0] for c in events.mock_calls] == [
        "post_sdma",
        "compute",
        "wait_and_reduce",
    ]
    cco.post_sdma.assert_called_once_with(input, stream=side_stream)
    cco.wait_and_reduce.assert_called_once_with(output, stream=side_stream)
    create.assert_called_once_with(
        group,
        max_shard_bytes=32 * 1024 * 1024,
        post_stream=side_stream,
        reduce_stream=side_stream,
        enabled=True,
        sdma_queue_count=2,
        record_streams=False,
    )
    sys.modules["mori.shmem.api"]._ensure_shmem_module.assert_not_called()
    fake_mori.shmem.shmem_init_attr.assert_not_called()
    fake_mori.ccl.AllgatherSdma.assert_not_called()
    fake_mori.ccl.All2allSdma.assert_not_called()
    assert overlap._state.ag is overlap._state.a2a is None
    assert not overlap._state.has_pending()
    assert not overlap._state.tainted
    assert (
        overlap.try_start_sdma_all_gather(*_tensors(False), group, side_stream) is None
    )
    plan = overlap.make_row_chunk_plan(T, WORLD_SIZE, 2)
    consume = Mock(side_effect=AssertionError("no legacy AG"))
    assert not overlap.try_chunked_sdma_all_gather(
        _tensors(False)[1],
        plan=plan,
        group=group,
        side_stream=side_stream,
        consume=consume,
    )
    consume.assert_not_called()


@pytest.mark.parametrize(
    "guard", ["input", "output", "shard_bytes", "capacity", "overlap"]
)
def test_cco_reduce_scatter_declines_before_post(
    monkeypatch, eager_hip, fake_mori, guard
):
    group, stream, _ = eager_hip
    cco = overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    if guard == "capacity":
        monkeypatch.setattr(overlap, "_CCO_MAX_SHARD_BYTES", 16)
    overlap.maybe_init_sdma_overlap(group)
    output, input = _tensors(True)
    if guard == "input":
        input = input.new_empty(input.numel() + 2)[2:].view_as(input)
    elif guard == "output":
        output = output.new_empty(output.numel() + 2)[2:].view_as(output)
    elif guard == "shard_bytes":
        output, input = _tensors(True, rows=1, cols=6)
    elif guard == "overlap":
        output = input.view(-1)[8 : 8 + output.numel()].view_as(output)
    assert overlap.try_start_sdma_reduce_scatter(output, input, group, stream) is None
    cco.post_sdma.assert_not_called()
    stream.wait_stream.assert_not_called()
    fake_mori.ccl.All2allSdma.assert_not_called()
    assert not overlap._state.tainted


@pytest.mark.parametrize("guard", ["output_pointer", "chunk_shard_bytes", "capacity"])
def test_cco_chunk_preflight_declines_before_producing(
    monkeypatch, eager_hip, fake_mori, guard
):
    group, stream, _ = eager_hip
    cco = overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
    plan = overlap.make_row_chunk_plan(48, WORLD_SIZE, 4)
    out = torch.zeros((plan.shard_rows, 8), dtype=torch.bfloat16)
    if guard == "capacity":
        monkeypatch.setattr(overlap, "_CCO_MAX_SHARD_BYTES", 16)
    elif guard == "output_pointer":
        out = out.new_empty(out.numel() + 2)[2:].view_as(out)
    else:
        # A shard with two 8-byte rows is eligible, but a one-row chunk is not.
        out = out.new_zeros((plan.shard_rows, 4))
    overlap.maybe_init_sdma_overlap(group)
    produce = Mock(side_effect=AssertionError("callback on fallback"))
    assert not overlap.try_chunked_sdma_reduce_scatter(
        out, plan=plan, group=group, side_stream=stream, produce=produce
    )
    produce.assert_not_called()
    cco.post_sdma.assert_not_called()
    assert not overlap._state.tainted


@pytest.mark.parametrize("size", [1, WORLD_SIZE + 1])
def test_eager_init_skips_ineligible_group(eager_hip, fake_mori, size):
    group, _, _ = eager_hip
    group.world_size = size
    overlap.maybe_init_sdma_overlap(group)
    assert overlap._owner is None
    fake_mori.shmem.shmem_init_attr.assert_not_called()
    overlap.dist.barrier.assert_not_called()


@pytest.mark.parametrize("env_value", ["1", "true"])
def test_eager_init_is_idempotent_and_barrier_aligned(
    monkeypatch, eager_hip, fake_mori, env_value
):
    group, stream, _ = eager_hip
    monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", env_value)
    ag = fake_mori.ccl.AllgatherSdma.return_value
    a2a = fake_mori.ccl.All2allSdma.return_value

    def barrier(*, group):
        fake_mori.shmem.shmem_init_attr.assert_called_once()
        sys.modules["mori.ccl.collective"]._ensure_ccl_jit.assert_called_once()
        fake_mori.ccl.AllgatherSdma.assert_called_once()
        fake_mori.ccl.All2allSdma.assert_called_once()
        ag.start_async.assert_not_called()
        a2a.start_async.assert_not_called()
        assert overlap._state is None

    overlap.dist.barrier.side_effect = barrier
    overlap.maybe_init_sdma_overlap(group)
    overlap.maybe_init_sdma_overlap(group)
    create = overlap.CcoSdmaReduceScatter.try_create
    create.assert_called_once()
    assert create.return_value is overlap._state.cco_rs is None
    overlap.CcoSdmaAllGather.try_create.assert_not_called()
    overlap.dist.barrier.assert_called_once_with(group=group.cpu_group)
    assert overlap._state.stream is None
    for rs in (False, True):
        _start(rs)(*_tensors(rs), group, stream).finish()
    assert overlap._state.stream is stream
    fake_mori.ccl.AllgatherSdma.assert_called_once()
    fake_mori.ccl.All2allSdma.assert_called_once()
    overlap.dist.barrier.assert_called_once()


@pytest.mark.parametrize("kind", ["ag", "a2a", "cco"])
@pytest.mark.parametrize("failure", ["start", "finish"])
def test_collective_error_taints_group(eager_hip, fake_mori, kind, failure):
    group, stream, _ = eager_hip
    rs = kind != "ag"
    if kind == "cco":
        cco = overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
        post, wait = cco.post_sdma, cco.wait_and_reduce
    else:
        op = (
            fake_mori.ccl.All2allSdma if rs else fake_mori.ccl.AllgatherSdma
        ).return_value
        post, wait = op.start_async, op.wait_async
    error = RuntimeError("MORI failed")
    if failure == "start":
        post.side_effect = error
        with pytest.raises(RuntimeError, match="MORI failed"):
            _start(rs)(*_tensors(rs), group, stream)
    else:
        handle = _start(rs)(*_tensors(rs), group, stream)
        wait.side_effect = error
        with pytest.raises(RuntimeError, match="MORI failed"):
            handle.finish()
        handle.abort()
    assert wait.call_count == (failure == "finish")
    state = overlap._state
    assert not state.has_pending()
    assert state.tainted
    for next_rs in (False, True):
        with pytest.raises(RuntimeError, match="tainted"):
            _start(next_rs)(*_tensors(next_rs), group, stream)


@pytest.mark.parametrize(
    "mode,num_tokens",
    [
        ("enabled", 4095),
        ("enabled", 4096),
        ("cco_ag", 8191),
        ("cco_ag", 8192),
        ("disabled", 8192),
        ("declined", 8192),
        ("ag_error", 8192),
        ("gate_error", 8192),
        ("packed_error", 4096),
        ("cco_packed_error", 8192),
        ("rs_error", 4096),
    ],
)
def test_moe_side_stream_overlap(monkeypatch, eager_hip, fake_mori, mode, num_tokens):
    group, side_stream, current = eager_hip
    use_cco = mode in ("cco_ag", "ag_error", "gate_error", "cco_packed_error")
    packed_error = mode in ("packed_error", "cco_packed_error")
    use_1hop = use_cco and num_tokens >= 8192
    rows = (num_tokens + WORLD_SIZE - 1) // WORLD_SIZE
    padded_rows = rows * WORLD_SIZE
    monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", str(int(mode != "disabled")))
    monkeypatch.setattr(moe, "_use_sdma_overlap", overlap.sdma_overlap_enabled())
    monkeypatch.setattr(moe, "_eager_side_stream", lambda: side_stream)
    monkeypatch.setattr(moe, "get_parallel", lambda: SimpleNamespace(tp_group=group))
    events = []
    active = current

    @contextmanager
    def use_stream(stream):
        nonlocal active
        assert active is current
        active = stream
        try:
            yield
        finally:
            active = current

    monkeypatch.setattr(torch.cuda, "stream", use_stream)

    def side_event(event):
        assert active is side_stream
        events.append(event)

    normed_ready = object()

    def record_event():
        events.append("normed_record")
        return normed_ready

    def wait_event(event):
        assert active is current and event is normed_ready
        events.append("normed_wait")

    def join_stream(stream):
        assert active is current and stream is side_stream
        events.append("join_stream")

    side_stream.record_event = record_event
    current.wait_event = wait_event
    current.wait_stream.side_effect = join_stream

    def tp_ag(output, source):
        side_event("tp_ag")
        output.copy_(source.repeat(WORLD_SIZE, 1))

    def tp_rs(output, source):
        side_event("tp_rs")
        output.copy_(source[: output.shape[0]])

    group.all_gather_into_tensor, group.reduce_scatter_tensor = tp_ag, tp_rs
    for name, op in (
        ("ag", fake_mori.ccl.AllgatherSdma.return_value),
        ("rs", fake_mori.ccl.All2allSdma.return_value),
    ):

        def start(source, target, count, *, stream, name=name):
            side_event(f"{name}_start")
            if name == "ag":
                target.copy_(source.repeat(WORLD_SIZE, 1))
            else:
                target.zero_()
            return True

        op.start_async.side_effect = start
        op.wait_async.side_effect = lambda *, stream, name=name: side_event(
            f"{name}_wait"
        )

    normed_view = None
    if use_1hop:
        cco_1hop = overlap.CcoSdmaOneHopAllGather.try_create.return_value = Mock()

        def normed_post(source, *, stream):
            nonlocal normed_view
            assert stream is side_stream
            events.append("onehop_post")
            normed_view = source.repeat(WORLD_SIZE, 1)
            return normed_view

        def release_credit(stream):
            assert stream is active is current
            events.append("onehop_release")

        cco_1hop.post_sdma.side_effect = normed_post
        cco_1hop.release_credit.side_effect = release_credit

    if use_cco:
        cco_ag = overlap.CcoSdmaAllGather.try_create.return_value = Mock()
        cco_rs = overlap.CcoSdmaReduceScatter.try_create.return_value = Mock()
        ag_source = None

        def ag_post(source, *, stream):
            nonlocal ag_source
            assert stream is side_stream
            events.append("ag_start")
            ag_source = source

        def ag_wait(output, *, stream):
            side_event("ag_wait")
            output.copy_(ag_source.repeat(WORLD_SIZE, 1))

        cco_ag.post_sdma.side_effect = ag_post
        cco_ag.wait_and_copy.side_effect = ag_wait

        def rs_post(source, *, stream):
            assert stream is side_stream
            events.append("rs_start")

        def rs_wait(output, *, stream):
            side_event("rs_wait")
            output.zero_()

        cco_rs.post_sdma.side_effect = rs_post
        cco_rs.wait_and_reduce.side_effect = rs_wait

    start_1hop = Mock(wraps=overlap.try_start_sdma_all_gather_1hop)
    starts = [Mock(wraps=_start(rs)) for rs in (False, True)]
    if mode == "declined":
        for start in starts:
            start.return_value = None
        start_1hop.return_value = (None, None)
    monkeypatch.setattr(moe, "try_start_sdma_all_gather_1hop", start_1hop)
    monkeypatch.setattr(moe, "try_start_sdma_all_gather", starts[0])
    monkeypatch.setattr(moe, "try_start_sdma_reduce_scatter", starts[1])

    layer = moe.KimiK3MoEHipMixin()
    layer._row_front_on = True
    layer._a8w4_moe_min_tokens, layer._a8w4_moe_max_tokens = 1, padded_rows
    layer.tp_size, layer.moe_hidden_size = WORLD_SIZE, H
    layer._front_sizes = (1, 1, H)
    layer._front_w = torch.empty(sum(layer._front_sizes), H)
    layer.topk = lambda inputs, logits: SimpleNamespace(
        topk_ids=torch.zeros_like(logits, dtype=torch.int32), topk_weights=logits
    )
    gate = SimpleNamespace(weight=object())
    down = SimpleNamespace(weight=object())
    layer.shared_experts = SimpleNamespace(
        gate_up_proj=gate, down_proj=down, act_fn=lambda x: x
    )

    def gemm(inputs, weight, *, out_dtype=torch.bfloat16):
        assert active is current
        if weight is gate.weight:
            events.append("shared_gate")
            assert inputs.shape[0] == padded_rows
            if use_1hop:
                assert inputs is normed_view
            if mode == "gate_error":
                raise ValueError("compute failed")
            return inputs.to(out_dtype)
        if weight is down.weight:
            events.append("shared_down")
            if packed_error:
                raise ValueError("compute failed")
            return inputs.to(out_dtype)
        events.append("front_compute")
        if mode == "ag_error":
            raise ValueError("compute failed")
        return torch.zeros(inputs.shape[0], 1 + H, dtype=out_dtype)

    def routed(inputs, ids, weights, output, *, a_mx):
        assert active is current
        assert inputs.shape[0] == ids.shape[0] == weights.shape[0] == num_tokens
        assert all(t.shape[0] == num_tokens for t in a_mx)
        events.append("routed_compute")
        if mode == "rs_error":
            raise ValueError("compute failed")
        output.zero_()

    def quant(inputs):
        # The packed shard (8 quant bytes + 8 top-k bytes per row) is CCO-aligned.
        return torch.zeros((2, inputs.shape[0], 4), dtype=torch.uint8)

    monkeypatch.setitem(
        sys.modules, "sglang.srt.models.kimi_k3", SimpleNamespace(_k3_bf16_gemm=gemm)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.moe.k3_a8w4_gfx950",
        SimpleNamespace(quant_mxfp8=quant),
    )
    layer._run_a8w4 = routed
    layer._row_tail = Mock(return_value=object())
    _, normed = _tensors(False, rows=rows)

    def run():
        assert layer.shard_front(normed, num_tokens)
        events.append("shard_front_return")
        assert (
            layer._forward_row_front(torch.zeros(rows, H), num_tokens)
            is layer._row_tail.return_value
        )

    if mode.endswith("_error"):
        with pytest.raises(ValueError, match="compute failed"):
            run()
        assert not overlap._state.has_pending()
        assert overlap._state.tainted
    else:
        run()
        if mode in ("enabled", "cco_ag"):
            assert not overlap._state.has_pending()
            assert not overlap._state.tainted
    if use_cco:
        assert overlap._state.cco_ag.op is cco_ag
        torch.Tensor.record_stream.assert_not_called()
        fake_mori.ccl.AllgatherSdma.assert_not_called()

    assert layer._row_front_out is None
    assert start_1hop.call_count == int(mode != "disabled" and num_tokens >= 8192)
    assert starts[0].call_count == int(
        mode not in ("disabled", "ag_error") and num_tokens >= 4096
    )
    assert starts[1].call_count == int(
        mode not in ("disabled", "ag_error", "gate_error") and not packed_error
    )

    front = ["onehop_post" if use_1hop else "tp_ag", "front_compute"]
    if mode == "ag_error":
        assert events == front + ["join_stream", "onehop_release"]
        return
    packed_uses_sdma = mode not in ("disabled", "declined") and num_tokens >= 4096
    shared = ["shard_front_return", "normed_wait", "shared_gate"]
    if use_1hop:
        shared.append("onehop_release")
    if mode != "gate_error":
        shared.append("shared_down")
    expected = front + [
        "normed_record",
        "ag_start" if packed_uses_sdma else "tp_ag",
        *shared,
        *(["ag_wait"] if packed_uses_sdma else []),
        "join_stream",
    ]
    if mode != "gate_error" and not packed_error:
        if mode in ("disabled", "declined"):
            expected += ["tp_rs", "routed_compute"]
        else:
            expected += ["rs_start", "routed_compute", "rs_wait"]
        if mode != "rs_error":
            expected.append("tp_rs")
        expected.append("join_stream")
    assert events == expected


@pytest.mark.parametrize("num_chunks", [2, 4])
@pytest.mark.parametrize("total_rows", [17, 32, 35])
def test_row_chunk_ownership_and_padding(total_rows, num_chunks):
    plan = overlap.make_row_chunk_plan(total_rows, WORLD_SIZE, num_chunks)
    shard_rows = (total_rows + WORLD_SIZE - 1) // WORLD_SIZE
    assert (plan.total_rows, plan.shard_rows, plan.world_size) == (
        total_rows,
        shard_rows,
        WORLD_SIZE,
    )
    # Poison the input's padded rows; pack must zero them, not copy them.
    padded_rows = shard_rows * WORLD_SIZE
    x = torch.arange(padded_rows * 6).view(padded_rows, 2, 3).transpose(1, 2)
    dst_padded = torch.full_like(x, -1)
    dst = torch.full_like(x[:total_rows], -1)
    assert len(plan.chunks) == num_chunks
    widths = [c.width for c in plan.chunks]
    assert sum(widths) == shard_rows and max(widths) - min(widths) <= 1
    lo = 0
    for i, chunk in enumerate(plan.chunks):
        assert (chunk.index, chunk.lo, chunk.hi) == (i, lo, lo + chunk.width)
        lo += chunk.width
        packed = overlap.pack_row_chunk(x, chunk, plan)
        out = torch.full_like(packed, -1)
        assert overlap.pack_row_chunk(x[:total_rows], chunk, plan, out) is out
        assert packed.is_contiguous() and torch.equal(packed, out)
        for rank, rows in enumerate(packed.view(WORLD_SIZE, chunk.width, 3, 2)):
            start = rank * shard_rows + chunk.lo
            for j, row in enumerate(rows):
                expected = (
                    x[start + j] if start + j < total_rows else torch.zeros_like(row)
                )
                assert torch.equal(row, expected)
        # Non-zero padding must survive scatter into a padded destination.
        overlap.scatter_row_chunk(packed + 1, dst, chunk, plan)
        overlap.scatter_row_chunk(packed + 1, dst_padded, chunk, plan)
    assert torch.equal(dst, x[:total_rows] + 1)
    assert torch.equal(dst_padded[:total_rows], dst)
    assert (dst_padded[total_rows:] == 1).all()


@pytest.mark.parametrize("rows, world, chunks", [(-1, 8, 2), (0, 0, 2), (35, 8, 0)])
def test_invalid_row_chunk_plan(rows, world, chunks):
    with pytest.raises(ValueError):
        overlap.make_row_chunk_plan(rows, world, chunks)


def _row_ids(rows):
    ids = torch.arange(1, rows + 1)
    return torch.stack((ids, ids.remainder(5), ids.remainder(3), -ids), 1).bfloat16()


@pytest.mark.parametrize("kind", ["cco", "a2a", "ag"])
@pytest.mark.parametrize(
    "total_rows, num_chunks", [(32, 2), (32, 4), (17, 2), (35, 2), (35, 4)]
)
def test_chunked_sdma_eight_rank_parity_and_order(
    monkeypatch, eager_hip, fake_mori, kind, total_rows, num_chunks
):
    group, side_stream, current = eager_hip
    rs = kind != "ag"
    create = overlap.CcoSdmaReduceScatter.try_create
    cco = Mock(spec=["post_sdma", "wait_and_reduce"]) if kind == "cco" else None
    create.return_value = cco
    overlap.maybe_init_sdma_overlap(group)
    create.assert_called_once()
    no_vote = Mock(side_effect=AssertionError("unexpected forward CPU vote"))
    monkeypatch.setattr(overlap.dist, "all_gather_object", no_vote)
    overlap.dist.barrier.reset_mock()
    plan = overlap.make_row_chunk_plan(total_rows, WORLD_SIZE, num_chunks)
    x = _row_ids(total_rows).repeat(1, 2)  # 16-byte BF16 rows for CCO
    xs = [x + r for r in range(WORLD_SIZE)]
    ws = [(torch.eye(x.shape[1]) * (1 + r % 3)).bfloat16() for r in range(WORLD_SIZE)]
    padded_rows = plan.shard_rows * WORLD_SIZE
    full_partials = [
        torch.nn.functional.pad(a @ w, (0, 0, 0, padded_rows - total_rows))
        for a, w in zip(xs, ws)
    ]
    full_reduce = torch.stack(full_partials).sum(0, dtype=torch.float32).bfloat16()
    full_x = torch.nn.functional.pad(x, (0, 0, 0, padded_rows - total_rows))
    shards = full_x.view(WORLD_SIZE, plan.shard_rows, -1)
    # The virtual network feeds each rank the independent reference slices of
    # the other ranks. It also checks the actual send from *every* rank.
    a2a = fake_mori.ccl.All2allSdma.return_value
    ag = fake_mori.ccl.AllgatherSdma.return_value
    events, pointers = [], []
    next_chunk, active, received = 0, None, None

    def rs_peers(source, c):
        expected_send = (
            full_partials[rank].view_as(shards)[:, c.lo : c.hi].reshape_as(source)
        )
        assert torch.equal(source, expected_send)
        return torch.stack(
            [p.view_as(shards)[rank, c.lo : c.hi] for p in full_partials]
        )

    def start(source, target, count, *, stream):
        nonlocal next_chunk, active
        assert stream is side_stream and active is None
        c = plan.chunks[next_chunk]
        next_chunk += 1
        events.append(("start", c.index))
        pointers.append(target.data_ptr())
        if rs:
            assert count == c.width * x.shape[1] * x.element_size() // 4
            received = rs_peers(source, c)
        else:
            assert count == c.width * x.shape[1]
            assert torch.equal(source, shards[rank, c.lo : c.hi])
            received = shards[:, c.lo : c.hi].reshape_as(target)
        # Write at launch to catch any alias between the two AG slots.
        target.copy_(received)
        active = c.index
        return True

    def wait(*, stream):
        nonlocal active
        assert stream is side_stream and active is not None
        events.append(("finish", active))
        active = None

    def post_sdma(source, *, stream):
        nonlocal next_chunk, active, received
        assert stream is side_stream and active is None
        c = plan.chunks[next_chunk]
        next_chunk += 1
        events.append(("start", c.index))
        active = c.index
        received = rs_peers(source, c)

    def wait_and_reduce(output, *, stream):
        wait(stream=stream)
        # The kernel adds BF16 contributions in source-rank order in FP32.
        accum = torch.zeros_like(output, dtype=torch.float32)
        for contribution in received:
            accum.add_(contribution)
        output.copy_(accum)

    def barrier(*, group):
        assert cco is None, "CCO must not use a CPU barrier after setup"
        assert group is cpu_group and active is None
        events.append(("barrier", next_chunk - 1))

    def produce(c):
        events.append(("produce", c.index))
        assert active == (c.index - 1 if c.index else None)
        # No bias: padded activations produce zero partials.
        return overlap.pack_row_chunk(xs[rank], c, plan) @ ws[rank]

    def consume(c, rows):
        events.append(("consume", c.index))
        assert active == (c.index + 1 if c.index + 1 < num_chunks else None)
        assert rows.is_contiguous()
        overlap.scatter_row_chunk(rows @ ws[rank], out, c, plan)

    cpu_group = group.cpu_group
    overlap.dist.barrier.side_effect = barrier
    for op in (ag, a2a):
        op.start_async.side_effect, op.wait_async.side_effect = start, wait
    if cco is not None:
        cco.post_sdma.side_effect = post_sdma
        cco.wait_and_reduce.side_effect = wait_and_reduce
    expected = [("produce", 0), ("start", 0)] if rs else [("start", 0)]
    for i in range(num_chunks):
        if rs and i + 1 < num_chunks:
            expected.append(("produce", i + 1))
        expected.append(("finish", i))
        if i + 1 < num_chunks:
            if cco is None:
                expected.append(("barrier", i))
            expected.append(("start", i + 1))
        if not rs:
            expected.append(("consume", i))
    if cco is None:
        expected.append(("barrier", num_chunks - 1))

    for rank in range(WORLD_SIZE):
        group.rank_in_group = rank
        for _ in range(2):
            events.clear()
            pointers.clear()
            next_chunk = 0
            current.wait_stream.reset_mock()
            args = dict(plan=plan, group=group, side_stream=side_stream)
            if rs:
                out = torch.full_like(shards[rank], 123)
                assert overlap.try_chunked_sdma_reduce_scatter(
                    out, produce=produce, **args
                )
                assert torch.equal(
                    out.view(torch.int16),
                    full_reduce.view_as(shards)[rank].view(torch.int16),
                )
            else:
                out = torch.full_like(x, 123)
                assert overlap.try_chunked_sdma_all_gather(
                    shards[rank], consume=consume, **args
                )
                assert torch.equal(
                    out.view(torch.int16), (x @ ws[rank]).view(torch.int16)
                )
                assert pointers[0] != pointers[1]
                if num_chunks == 4:
                    assert pointers[:2] == pointers[2:]
            assert events == expected
            assert current.wait_stream.call_count == (1 if rs else num_chunks)
            assert active is None
    no_vote.assert_not_called()
    if cco is not None:
        overlap.dist.barrier.assert_not_called()
        fake_mori.ccl.All2allSdma.assert_not_called()
    else:
        assert overlap.dist.barrier.call_count == 2 * WORLD_SIZE * num_chunks
    assert not overlap._state.tainted


@pytest.mark.parametrize("abort", [False, True])
def test_chunked_cco_keeps_sends_alive_until_side_stream_join(
    eager_hip, fake_mori, abort
):
    group, side_stream, current = eager_hip
    plan = overlap.make_row_chunk_plan(32, WORLD_SIZE, 4)
    out = torch.empty((plan.shard_rows, 8), dtype=torch.bfloat16)
    sends = []
    drained = 0
    joined = False

    def post_sdma(source, *, stream):
        # A Mock would retain the send tensor in its call history.
        assert source is sends[-1]() and stream is side_stream

    def wait_and_reduce(output, *, stream):
        nonlocal drained
        drained += 1

    overlap.CcoSdmaReduceScatter.try_create.return_value = SimpleNamespace(
        post_sdma=post_sdma, wait_and_reduce=wait_and_reduce
    )
    overlap.maybe_init_sdma_overlap(group)

    def produce(chunk):
        if abort and chunk.index == len(plan.chunks) - 1:
            raise ValueError("produce failed")
        send = out.new_empty((chunk.width * WORLD_SIZE, out.shape[1]))
        sends.append(weakref.ref(send))
        return send

    def join(stream):
        nonlocal joined
        assert stream is side_stream
        assert drained == len(sends) == len(plan.chunks) - int(abort)
        assert all(ref() is not None for ref in sends)
        joined = True

    current.wait_stream.side_effect = join
    args = dict(plan=plan, group=group, side_stream=side_stream, produce=produce)
    if abort:
        with pytest.raises(ValueError, match="produce failed"):
            overlap.try_chunked_sdma_reduce_scatter(out, **args)
    else:
        assert overlap.try_chunked_sdma_reduce_scatter(out, **args)
    current.wait_stream.assert_called_once_with(side_stream)
    assert joined
    assert all(ref() is None for ref in sends)


@pytest.mark.parametrize("rs", [True, False])
@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "capture",
        "compile",
        "deterministic",
        "one_chunk",
        "empty_chunk",
        "misaligned_bytes",
        "misaligned_pointer",
        "capacity",
        "stream",
        "world_size",
        "shard_shape",
        "setup",
    ],
)
def test_chunked_declines_before_callbacks(
    monkeypatch, eager_hip, fake_mori, rs, reason
):
    group, stream, _ = eager_hip
    if reason != "setup":
        overlap.maybe_init_sdma_overlap(group)
    plan = overlap.make_row_chunk_plan(35, WORLD_SIZE, 2)
    local = torch.zeros(plan.shard_rows, 4, dtype=torch.bfloat16)
    if reason == "disabled":
        monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", "0")
    elif reason in ("capture", "compile"):
        if reason == "capture":
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        else:
            monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif reason == "deterministic":
        monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    elif reason == "one_chunk":
        plan = overlap.make_row_chunk_plan(35, WORLD_SIZE, 1)
    elif reason == "empty_chunk":
        plan = overlap.make_row_chunk_plan(17, WORLD_SIZE, 4)
        local = local[: plan.shard_rows]
    elif reason == "misaligned_bytes":
        local = torch.zeros(plan.shard_rows, 3, dtype=local.dtype)
    elif reason == "misaligned_pointer":
        local = local.new_empty(local.numel() + 1)[1:].view_as(local)
    elif reason == "capacity":
        monkeypatch.setattr(overlap, "_TRANSIT_BYTES", 64)
    elif reason == "stream":
        overlap._state.stream = object()
    elif reason == "world_size":
        plan = overlap.make_row_chunk_plan(35, WORLD_SIZE - 1, 2)
    elif reason == "shard_shape":
        local = local[:-1]
    no_vote = Mock(side_effect=AssertionError("unexpected forward CPU vote"))
    monkeypatch.setattr(overlap.dist, "all_gather_object", no_vote)
    cb = Mock(side_effect=AssertionError("callback on fallback"))
    assert not _chunked(rs)(
        local, plan=plan, group=group, side_stream=stream, **_cb(rs, cb)
    )
    cb.assert_not_called()
    no_vote.assert_not_called()
    fake_mori.ccl.All2allSdma.return_value.start_async.assert_not_called()
    fake_mori.ccl.AllgatherSdma.return_value.start_async.assert_not_called()


def _chunked(rs):
    return (
        overlap.try_chunked_sdma_reduce_scatter
        if rs
        else overlap.try_chunked_sdma_all_gather
    )


def _cb(rs, callback):
    return {"produce" if rs else "consume": callback}


@pytest.mark.parametrize("kind", ["cco", "a2a", "ag"])
@pytest.mark.parametrize("terminal", [False, True])
def test_chunked_callback_failure_drains_and_taints(
    eager_hip, fake_mori, kind, terminal
):
    group, stream, _ = eager_hip
    rs = kind != "ag"
    cco = Mock() if kind == "cco" else None
    overlap.CcoSdmaReduceScatter.try_create.return_value = cco
    overlap.maybe_init_sdma_overlap(group)
    overlap.dist.barrier.reset_mock()
    plan = overlap.make_row_chunk_plan(32, WORLD_SIZE, 4)
    local = torch.zeros((plan.shard_rows, 8), dtype=torch.bfloat16)
    error_at = (3 if terminal else 1) if rs else (3 if terminal else 0)

    def callback(c, *args):
        if c.index == error_at:
            raise ValueError("chunk callback failed")
        if rs:
            return local.new_zeros((c.width * WORLD_SIZE, *local.shape[1:]))

    a2a = fake_mori.ccl.All2allSdma.return_value
    a2a.start_async.side_effect = lambda src, dst, count, **kw: dst.zero_() is dst
    op = a2a if rs else fake_mori.ccl.AllgatherSdma.return_value
    args = dict(plan=plan, group=group, side_stream=stream, **_cb(rs, callback))
    with pytest.raises(ValueError, match="chunk callback failed"):
        _chunked(rs)(local, **args)
    expected_calls = error_at if rs else min(error_at + 2, len(plan.chunks))
    if cco is not None:
        assert (
            cco.wait_and_reduce.call_count == cco.post_sdma.call_count == expected_calls
        )
        overlap.dist.barrier.assert_not_called()
    else:
        assert op.wait_async.call_count == op.start_async.call_count == expected_calls
    assert not overlap._state.has_pending()
    assert overlap._state.tainted
    with pytest.raises(RuntimeError, match="tainted"):
        _chunked(rs)(local, **args)


@pytest.mark.parametrize("residual_layout", ["full", "shard", "none"])
@pytest.mark.parametrize("front_takes", [False, True])
def test_attn_bank_reduced_shard_parity(monkeypatch, residual_layout, front_takes):
    total_rows = 17
    plan = overlap.make_row_chunk_plan(total_rows, WORLD_SIZE, 2)
    contribution = _row_ids(total_rows)
    padded = torch.nn.functional.pad(contribution, (0, 0, 0, 7))
    group = SimpleNamespace(world_size=WORLD_SIZE)
    monkeypatch.setattr(
        attn_bank_hip, "get_parallel", lambda: SimpleNamespace(attn_tp_group=group)
    )
    residual = contribution * 2
    for rank in range(WORLD_SIZE):
        group.rank_in_group = rank
        start = rank * plan.shard_rows
        valid = max(0, min(plan.shard_rows, total_rows - start))
        reduced = padded[start : start + plan.shard_rows] * 4
        shard_residual = residual[start : start + valid]
        previous = {"full": residual, "shard": shard_residual, "none": None}[
            residual_layout
        ]
        events = []

        def rs(out, source):
            events.append("rs")
            out.copy_(source[start : start + plan.shard_rows] * 4)

        def ag(out, source):
            events.append("ag")
            assert source.shape == reduced.shape
            out.copy_(source.repeat(WORLD_SIZE, 1))

        def bank_forward(x, res, score, score_norm, norm, *, rows):
            events.append("bank")
            assert rows == slice(start, start + valid)
            assert torch.equal(x, reduced[:valid])
            if previous is not None:
                assert torch.equal(res, shard_residual)
            else:
                assert res is None
            head = x if res is None else x + res
            return head * 2, head

        def shard_front(normed, num_tokens):
            events.append("front")
            assert num_tokens == total_rows and normed.shape == reduced.shape
            assert not torch.count_nonzero(normed[valid:])
            return front_takes

        group.reduce_scatter_tensor, group.all_gather_into_tensor = rs, ag
        state = SimpleNamespace(
            ffn_row_shard=attn_bank_hip.RowShardRead(
                lambda t: t == total_rows, shard_front
            ),
            bank=SimpleNamespace(require=lambda: SimpleNamespace(forward=bank_forward)),
            ffn_score_proj=None,
            ffn_score_norm=None,
        )
        expected = attn_bank_hip.reduce_scatter_rows_and_read_ffn_input(
            state, contribution, previous, None, None
        )
        old_events = events.copy()
        events.clear()
        actual = attn_bank_hip.read_reduced_rows_and_ffn_input(
            state, reduced, previous, total_rows, None
        )
        assert old_events == ["rs"] + events
        assert events == (["bank"] if valid else []) + ["front"] + (
            [] if front_takes else ["ag"]
        )
        assert torch.equal(actual[1], expected[1])
        assert not torch.count_nonzero(actual[1][valid:])
        if front_takes:
            assert actual[0].stride() == expected[0].stride() == (0, 0)
            assert actual[0].shape == expected[0].shape == contribution.shape
        else:
            assert torch.equal(actual[0], expected[0])


def test_k3_chunked_projection_skips_small_batches(monkeypatch):
    get_parallel = Mock(side_effect=AssertionError("unexpected chunked preflight"))
    monkeypatch.setattr(kimi_k3_hip, "get_parallel", get_parallel)
    result = kimi_k3_hip.run_chunked_o_proj_hip(
        None, _row_ids(12287), None, None, None, 2
    )
    assert result is None
    get_parallel.assert_not_called()


@pytest.mark.parametrize("declines", [False, True])
def test_k3_chunked_projection_hands_off_to_bank_read(
    monkeypatch, eager_hip, fake_mori, declines
):
    group, stream, _ = eager_hip
    overlap.maybe_init_sdma_overlap(group)
    parallel = parallel_of(
        attn_dp=1, attn_tp=WORLD_SIZE, tp_group=group, attn_tp_group=group
    )
    monkeypatch.setattr(kimi_k3_hip, "get_parallel", lambda: parallel)
    monkeypatch.setattr(kimi_k3_hip, "_eager_side_stream", lambda: stream)
    monkeypatch.setattr(attn_bank_hip, "get_parallel", lambda: parallel)
    monkeypatch.setattr(attn_bank, "_is_gfx95", True)
    monkeypatch.setattr(attn_bank, "attn_bank_hip", attn_bank_hip, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(gcnArchName="gfx950:sramecc+"),
    )
    if declines:
        monkeypatch.setattr(overlap, "_TRANSIT_BYTES", 4)

    class Unquantized:
        def apply(self, proj, x):
            return torch.nn.functional.linear(x, proj.weight)

    class Projection(SimpleNamespace):
        pass

    monkeypatch.setattr(kimi_k3_hip, "RowParallelLinear", Projection)
    monkeypatch.setattr(kimi_k3_hip, "UnquantizedLinearMethod", Unquantized)
    x = _row_ids(4099)
    monkeypatch.setattr(kimi_k3_hip, "_MIN_CHUNKED_OPROJ_TOKENS", x.shape[0])
    proj = Projection(
        tp_group=group,
        input_size_per_partition=4,
        output_size=4,
        bias=None,
        input_is_parallel=True,
        reduce_results=False,
        use_decode_attn_tp=False,
        quant_method=Unquantized(),
        weight=torch.eye(4, dtype=x.dtype),
    )
    plan = overlap.make_row_chunk_plan(x.shape[0], WORLD_SIZE, 4)
    start, valid = attn_bank_hip.row_shard(x.shape[0], WORLD_SIZE, group.rank_in_group)
    # Use the same sum in the fixture's default reduce-scatter and MORI A2A.
    original_rs = Mock(
        side_effect=lambda out, src: out.copy_(src[start : start + valid] * WORLD_SIZE)
    )
    group.reduce_scatter_tensor = original_rs
    group.all_gather_into_tensor = lambda out, src: out.copy_(src.repeat(WORLD_SIZE, 1))

    def a2a_start(src, dst, count, *, stream):
        rows = src.view(WORLD_SIZE, dst.shape[1], -1)
        dst.copy_(rows[group.rank_in_group].expand_as(dst))
        return True

    fake_mori.ccl.All2allSdma.return_value.start_async.side_effect = a2a_start
    state = attn_bank.AttnBankState(
        bank=SimpleNamespace(require=lambda: SimpleNamespace(forward=bank_forward)),
        attn_score_proj=None,
        attn_score_norm=None,
        ffn_score_proj=None,
        ffn_score_norm=None,
        ffn_row_shard=attn_bank_hip.RowShardRead(lambda n: n == x.shape[0]),
    )

    def bank_forward(reduced, residual, *_args, rows):
        assert rows == slice(start, start + valid)
        assert reduced.shape == (valid, proj.output_size)
        head = reduced + residual
        return head * 2, head

    ops = state.residual_ops()
    full_projection = Mock(wraps=lambda h: proj.quant_method.apply(proj, h))

    def attend(h, *args, chunked_o_proj):
        result = chunked_o_proj(h)
        return full_projection(h) if result is None else result

    with planning(parallel, boundary_reduction="ar"):
        with layer_stack():
            attn, ffn = append_stages(
                (declare_attn(read=ops.attn_readout, update=ops.attn_update), Norm()),
                (
                    declare_ffn(
                        read=ops.ffn_readout, update=REPLACE_AT_EXIT, sparse=True
                    ),
                    Norm(),
                ),
            )
        layer = SimpleNamespace(
            _row_shards=state.ffn_row_shard.takes,
            _attend=attend,
            self_attn=SimpleNamespace(o_proj=proj),
            attn_boundary=attn,
            ffn_boundary=ffn,
        )
        batch = SimpleNamespace(
            input_ids=torch.arange(x.shape[0]),
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            residual_stream=ResidualStream(x),
        )
        expected = ffn.prepare(attn.finish(x, batch), batch)
        expected_residual = batch.residual_stream.residual
        original_rs.reset_mock()
        batch.residual_stream = ResidualStream(x)
        result, read = kimi_k3_hip.run_chunked_o_proj_hip(
            layer, x, None, batch, None, 4
        )
        if declines:
            assert read is None
            actual = ffn.prepare(attn.finish(result, batch), batch)
        else:
            assert result.shape == (plan.shard_rows, proj.output_size)
            actual = read()
        assert original_rs.call_count == full_projection.call_count == int(declines)
        assert torch.equal(actual, expected)
        assert torch.equal(batch.residual_stream.residual, expected_residual)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
