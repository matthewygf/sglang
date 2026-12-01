import builtins
import sys
import weakref
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.distributed.device_communicators import mori_sdma_overlap as overlap
from sglang.srt.distributed.device_communicators import row_chunk_sdma as row_chunk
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
OPS = ("rs", "ag", "ag_1hop")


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
def fake_mori(monkeypatch, eager_hip):
    """A mocked ``mori.ops.cco_sdma`` (and ``mori.cco``) on a fake TP rendezvous."""
    group = eager_hip[0]

    def all_gather_object(output, value, *, group):
        output[:] = [value] * len(output)

    def broadcast_object_list(output, *, src, group):
        assert src == 0
        output[:] = [b"uid"]

    monkeypatch.setattr(overlap.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(overlap.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(
        overlap.dist, "get_world_size", lambda cpu_group: group.world_size
    )
    monkeypatch.setattr(overlap.dist, "barrier", Mock())

    names = ["mori", "mori.ops", "mori.ops.cco_sdma", "mori.cco"]
    mori, ops, backend, cco = [ModuleType(name) for name in names]
    for module in (mori, ops, backend, cco):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    mori.ops, mori.cco, ops.cco_sdma = ops, cco, backend
    comm = Mock()
    cco.Communicator = Mock()
    cco.Communicator.get_unique_id.return_value = b"uid"
    cco.Communicator.init.return_value = comm
    colls = SimpleNamespace(rs=Mock(), ag=Mock(), ag_1hop=Mock())
    backend.API_VERSION, backend.MAX_WORLD = 1, 8
    backend.per_rank_vmm = Mock(return_value=4 << 30)
    backend.create_collectives = Mock(return_value=colls)
    return SimpleNamespace(
        mori=mori, ops=ops, backend=backend, cco=cco, comm=comm, colls=colls
    )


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
    source = _tensors(False)[1]
    assert overlap.try_start_sdma_all_gather_1hop(source, object(), object()) == (
        None,
        None,
    )
    assert imports == []


def test_adapter_does_not_ship_a_native_backend():
    # The collectives live in MORI; only the row-chunk pipeline stays here.
    for name in ("CcoSdmaReduceScatter", "CcoSdmaAllGather", "CcoSdmaOneHopAllGather"):
        assert not hasattr(overlap, name)
    for name in ("try_chunked_sdma_all_gather", "_init_legacy", "make_row_chunk_plan"):
        assert not hasattr(overlap, name)
    assert not hasattr(row_chunk, "try_chunked_sdma_all_gather")


@pytest.mark.parametrize("rs", [False, True])
@pytest.mark.parametrize(
    "guard",
    [
        "capture",
        "deterministic",
        "single_rank",
        "no_cpu_group",
        "unavailable",
        "non_hip",
        "no_stream",
        "wrong_device",
        "non_contiguous",
        "misaligned_bytes",
        "misaligned_pointer",
        "dtype",
        "trailing_shape",
        "capacity",
    ],
)
def test_ineligible_falls_back_before_setup(monkeypatch, eager_hip, rs, guard):
    group, stream, _ = eager_hip
    init = Mock(side_effect=AssertionError("ineligible call tried MORI setup"))
    monkeypatch.setattr(overlap, "_init_cco", init)
    output, input = _tensors(rs)
    if guard == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif guard == "deterministic":
        monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    elif guard == "single_rank":
        group.world_size = 1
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
    elif guard == "trailing_shape":
        input = input[:, :-8]
    elif guard == "capacity":
        monkeypatch.setattr(overlap, "_CCO_MAX_SHARD_BYTES", 16)
    assert _start(rs)(output, input, group, stream) is None
    init.assert_not_called()
    stream = eager_hip[1]
    stream.wait_stream.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "no_mori",
        "old_mori",
        "old_api",
        "wide_tp",
        "sdma_env",
        "peer",
        "topology",
        "comm_init",
        "create",
        "no_collective",
    ],
)
def test_setup_failure_falls_back_on_every_rank_once(
    monkeypatch, caplog, eager_hip, fake_mori, failure
):
    group, stream, _ = eager_hip
    cco, backend = fake_mori.cco, fake_mori.backend
    if failure == "no_mori":
        monkeypatch.setitem(sys.modules, "mori", None)
    elif failure == "old_mori":
        # A MORI build that predates mori.ops.cco_sdma.
        monkeypatch.delitem(sys.modules, "mori.ops.cco_sdma")
        del fake_mori.ops.cco_sdma
    elif failure == "old_api":
        del backend.API_VERSION
    elif failure == "wide_tp":
        group.world_size = 16
        group.ranks = list(range(16))
    elif failure == "sdma_env":
        monkeypatch.delenv("MORI_ENABLE_SDMA")
    elif failure == "comm_init":
        cco.Communicator.init.side_effect = RuntimeError("no VMM")
    elif failure == "create":
        backend.create_collectives.side_effect = RuntimeError("setup failed")
    elif failure == "no_collective":
        for op in OPS:
            setattr(fake_mori.colls, op, None)
    else:
        gather = overlap.dist.all_gather_object

        def remote_setup_failure(output, value, *, group):
            gather(output, value, group=group)
            if failure == "peer" and value is None:
                output[1] = "ImportError: missing MORI on peer"
            elif failure == "topology" and isinstance(value, str):
                output[1] = value + "-other-node"

        monkeypatch.setattr(overlap.dist, "all_gather_object", remote_setup_failure)

    overlap.maybe_init_sdma_overlap(group)
    for rs in (False, True):
        assert _start(rs)(*_tensors(rs), group, stream) is None
    source = _tensors(False)[1]
    assert overlap.try_start_sdma_all_gather_1hop(source, group, stream) == (None, None)
    assert caplog.text.count("Disabling MORI SDMA overlap:") == 1
    assert overlap._owner is group and overlap._state is None
    stream.wait_stream.assert_not_called()
    created = failure in ("create", "no_collective")
    assert cco.Communicator.init.call_count == int(created or failure == "comm_init")
    assert backend.create_collectives.call_count == int(created)
    # A communicator that outlives a failed setup would pin MORI's windows.
    assert fake_mori.comm.destroy.call_count == int(created)


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("rank", [0, 1])
def test_setup_creates_collectives_on_one_communicator(
    eager_hip, fake_mori, world_size, rank
):
    group, stream, _ = eager_hip
    group.world_size, group.rank_in_group = world_size, rank
    group.ranks = list(range(world_size))
    cco, backend = fake_mori.cco, fake_mori.backend
    overlap.maybe_init_sdma_overlap(group)
    overlap.maybe_init_sdma_overlap(group)
    capacity = overlap._CCO_MAX_SHARD_BYTES
    backend.per_rank_vmm.assert_called_once_with(capacity, world_size)
    # Only the root creates the rendezvous token; every rank uses its broadcast.
    assert cco.Communicator.get_unique_id.call_count == int(rank == 0)
    cco.Communicator.init.assert_called_once_with(
        world_size, rank, b"uid", per_rank_vmm=backend.per_rank_vmm.return_value
    )
    backend.create_collectives.assert_called_once()
    args, kwargs = backend.create_collectives.call_args
    agree = kwargs.pop("agree")
    assert args == (fake_mori.comm,)
    assert kwargs == dict(
        max_shard_bytes=capacity,
        stream=stream,
        ops=OPS,
        sdma_queue_count=2,
        record_streams=False,
    )
    assert agree(True) is True and agree(False) is False
    assert overlap._state.colls is fake_mori.colls
    assert overlap._state.stream is stream
    fake_mori.comm.destroy.assert_not_called()
    overlap.dist.barrier.assert_not_called()


def test_agree_reports_a_failed_peer(monkeypatch, eager_hip, fake_mori):
    group = eager_hip[0]
    overlap.maybe_init_sdma_overlap(group)
    agree = fake_mori.backend.create_collectives.call_args.kwargs["agree"]

    def peer_failed(output, value, *, group):
        output[:] = [value] * len(output)
        output[-1] = False

    monkeypatch.setattr(overlap.dist, "all_gather_object", peer_failed)
    assert agree(True) is False


@pytest.mark.parametrize("where", ["local", "peer"])
def test_hip_init_error_is_fatal_on_every_rank(
    monkeypatch, eager_hip, fake_mori, where
):
    group, stream, _ = eager_hip
    error = overlap.MoriHipInitError("unexpected HIP error 1")
    if where == "local":
        clear = Mock(side_effect=error)
        monkeypatch.setattr(overlap, "clear_peer_access_already_enabled", clear)
    else:
        gather = overlap.dist.all_gather_object
        steps = []

        def peer_hip_failure(output, value, *, group):
            gather(output, value, group=group)
            steps.append(value)
            if len(steps) == 4:  # prepare, hosts, Communicator.init, HIP check
                output[1] = error

        monkeypatch.setattr(overlap.dist, "all_gather_object", peer_hip_failure)
    with pytest.raises(overlap.MoriHipInitError, match="unexpected HIP error 1"):
        overlap.maybe_init_sdma_overlap(group)
    assert overlap._state is None
    fake_mori.comm.destroy.assert_called_once_with()
    fake_mori.backend.create_collectives.assert_not_called()
    # No rank retries setup or falls back alone afterwards.
    assert overlap.try_start_sdma_reduce_scatter(*_tensors(True), group, stream) is None
    fake_mori.cco.Communicator.init.assert_called_once()


def test_peer_access_check_skips_uninitialized_runtime(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        overlap.ctypes, "CDLL", Mock(side_effect=AssertionError("touched HIP"))
    )
    overlap.clear_peer_access_already_enabled()


@pytest.mark.parametrize("code, fatal", [(0, False), (704, False), (1, True)])
def test_peer_access_check_accepts_only_already_enabled(monkeypatch, code, fatal):
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    lib = SimpleNamespace(hipGetLastError=Mock(return_value=code))
    monkeypatch.setattr(overlap.ctypes, "CDLL", lambda path: lib)
    if fatal:
        with pytest.raises(overlap.MoriHipInitError, match="HIP error 1"):
            overlap.clear_peer_access_already_enabled()
    else:
        overlap.clear_peer_access_already_enabled()


@pytest.mark.parametrize("rs", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_start_enqueues_the_whole_collective(
    monkeypatch, eager_hip, fake_mori, rs, lazy
):
    group, stream, current = eager_hip
    sync_error = AssertionError("unexpected host synchronization")
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=sync_error))
    stream.synchronize = current.synchronize = Mock(side_effect=sync_error)
    if not lazy:
        overlap.maybe_init_sdma_overlap(group)
        no_vote = Mock(side_effect=AssertionError("unexpected forward CPU vote"))
        monkeypatch.setattr(overlap.dist, "all_gather_object", no_vote)
    colls = fake_mori.colls
    launch, other = (
        (colls.rs.reduce_scatter, colls.ag.all_gather)
        if rs
        else (colls.ag.all_gather, colls.rs.reduce_scatter)
    )

    def ordered_behind_producer(*args, **kwargs):
        assert stream.wait_stream.call_count == launch.call_count

    launch.side_effect = ordered_behind_producer
    output, input = _tensors(rs)
    handle = _start(rs)(output, input, group, stream)
    assert type(handle) is (overlap.SdmaReduceScatter if rs else overlap.SdmaAllGather)
    # The side stream is ordered behind the producer before the launch.
    stream.wait_stream.assert_called_once_with(current)
    launch.assert_called_once_with(output, input, stream=stream)
    other.assert_not_called()
    for next_rs in (False, True):
        with pytest.raises(RuntimeError, match="already pending"):
            _start(next_rs)(*_tensors(next_rs), group, stream)
    handle.finish()
    with pytest.raises(RuntimeError, match="not pending"):
        handle.finish()
    handle.abort()  # A finished operation has nothing to drain.
    assert not overlap._state.has_pending() and not overlap._state.tainted
    # The inbox orders reuse on the GPU: no join or CPU rendezvous in between.
    _start(rs)(output, input, group, stream).finish()
    assert launch.call_count == 2
    current.wait_stream.assert_not_called()
    overlap.dist.barrier.assert_not_called()
    torch.Tensor.record_stream.assert_not_called()
    fake_mori.backend.create_collectives.assert_called_once()


@pytest.mark.parametrize("rs", [False, True])
@pytest.mark.parametrize("failure", ["launch", "abort"])
def test_failure_taints_instead_of_falling_back(eager_hip, fake_mori, rs, failure):
    group, stream, current = eager_hip
    colls = fake_mori.colls
    launch = colls.rs.reduce_scatter if rs else colls.ag.all_gather
    if failure == "launch":
        launch.side_effect = RuntimeError("MORI failed")
        with pytest.raises(RuntimeError, match="MORI failed"):
            _start(rs)(*_tensors(rs), group, stream)
        current.wait_stream.assert_not_called()
    else:
        handle = _start(rs)(*_tensors(rs), group, stream)
        handle.abort()
        handle.abort()
        # Buffers are not recorded on the side stream: abort joins it.
        current.wait_stream.assert_called_once_with(stream)
        with pytest.raises(RuntimeError, match="not pending"):
            handle.finish()
    state = overlap._state
    assert state.tainted and not state.has_pending()
    for next_rs in (False, True):
        with pytest.raises(RuntimeError, match="tainted"):
            _start(next_rs)(*_tensors(next_rs), group, stream)
    with pytest.raises(RuntimeError, match="tainted"):
        overlap.try_start_sdma_all_gather_1hop(_tensors(False)[1], group, stream)
    launch.assert_called_once()


@pytest.mark.parametrize("rs", [False, True])
@pytest.mark.parametrize(
    "guard", ["rows", "partial_overlap", "unavailable", "other_stream", "other_group"]
)
def test_declines_before_launch(eager_hip, fake_mori, rs, guard):
    group, stream, _ = eager_hip
    colls = fake_mori.colls
    launch = colls.rs.reduce_scatter if rs else colls.ag.all_gather
    if guard == "unavailable":
        colls.rs = colls.ag = None
    overlap.maybe_init_sdma_overlap(group)
    output, input = _tensors(rs)
    full, shard = (input, output) if rs else (output, input)
    if guard == "rows":
        full = full[:-ROWS_PER_RANK]
    elif guard == "partial_overlap":
        shard = full.view(-1)[8 : 8 + shard.numel()].view_as(shard)
    elif guard == "other_stream":
        stream = SimpleNamespace(device=stream.device, wait_stream=Mock())
    elif guard == "other_group":
        group = SimpleNamespace(**vars(group))
    output, input = (shard, full) if rs else (full, shard)
    assert _start(rs)(output, input, group, stream) is None
    launch.assert_not_called()
    stream.wait_stream.assert_not_called()
    assert not overlap._state.has_pending() and not overlap._state.tainted
    fake_mori.backend.create_collectives.assert_called_once()


@pytest.mark.parametrize("rs", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
def test_local_shard_may_alias_exactly(eager_hip, fake_mori, rs, rank):
    group, stream, _ = eager_hip
    group.rank_in_group = rank
    output, input = _tensors(rs)
    full = input if rs else output
    shard = full.narrow(0, rank * ROWS_PER_RANK, ROWS_PER_RANK)
    output, input = (shard, full) if rs else (full, shard)
    handle = _start(rs)(output, input, group, stream)
    assert handle is not None
    handle.finish()


@pytest.mark.parametrize(
    "guard", ["capture", "too_large", "size", "pointer", "unavailable"]
)
def test_onehop_declines_before_post(monkeypatch, eager_hip, fake_mori, guard):
    group, side, _ = eager_hip
    op = fake_mori.colls.ag_1hop
    if guard == "unavailable":
        fake_mori.colls.ag_1hop = None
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
    # The inbox collectives stay available without the one-hop gather.
    if guard == "unavailable":
        overlap.try_start_sdma_reduce_scatter(*_tensors(True), group, side).finish()


@pytest.mark.parametrize(
    "action", ["release", "abort", "release_failure", "post_failure"]
)
def test_onehop_handle_pairs_enqueues(eager_hip, fake_mori, action):
    group, side, compute = eager_hip
    calls = Mock()
    op = fake_mori.colls.ag_1hop = calls.op
    side.record_event = calls.record_event
    compute.wait_stream = calls.join_stream
    compute.wait_event = calls.wait_event
    target, source = _tensors(False)
    op.post_sdma.return_value = target
    if action == "post_failure":
        op.post_sdma.side_effect = ValueError("launch failed")
        with pytest.raises(ValueError, match="launch failed"):
            overlap.try_start_sdma_all_gather_1hop(source, group, side)
        assert overlap._state.tainted and not overlap._state.has_pending()
        op.release_credit.assert_not_called()
        return
    handle, view = overlap.try_start_sdma_all_gather_1hop(source, group, side)
    assert view is target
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
        with pytest.raises(RuntimeError, match="not awaiting finish"):
            handle.finish()
        # The inbox gather may run under a borrowed one-hop view; another
        # reduce-scatter or one-hop gather may not.
        assert overlap._state.has_pending()
        assert not overlap._state.has_pending(allow_1hop_borrow=True)
        with pytest.raises(RuntimeError, match="already pending"):
            overlap.try_start_sdma_reduce_scatter(*_tensors(True), group, side)
        overlap.try_start_sdma_all_gather(*_tensors(False), group, side).finish()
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


@pytest.mark.parametrize("size", [1])
def test_eager_init_skips_ineligible_group(eager_hip, fake_mori, size):
    group, _, _ = eager_hip
    group.world_size = size
    overlap.maybe_init_sdma_overlap(group)
    assert overlap._owner is None
    fake_mori.cco.Communicator.init.assert_not_called()


@pytest.mark.parametrize("num_chunks", [2, 4])
@pytest.mark.parametrize("total_rows", [17, 32, 35])
def test_row_chunk_ownership_and_padding(total_rows, num_chunks):
    plan = row_chunk.make_row_chunk_plan(total_rows, WORLD_SIZE, num_chunks)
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
        packed = row_chunk.pack_row_chunk(x, chunk, plan)
        out = torch.full_like(packed, -1)
        assert row_chunk.pack_row_chunk(x[:total_rows], chunk, plan, out) is out
        assert packed.is_contiguous() and torch.equal(packed, out)
        for rank, rows in enumerate(packed.view(WORLD_SIZE, chunk.width, 3, 2)):
            start = rank * shard_rows + chunk.lo
            for j, row in enumerate(rows):
                expected = (
                    x[start + j] if start + j < total_rows else torch.zeros_like(row)
                )
                assert torch.equal(row, expected)
        # Non-zero padding must survive scatter into a padded destination.
        row_chunk.scatter_row_chunk(packed + 1, dst, chunk, plan)
        row_chunk.scatter_row_chunk(packed + 1, dst_padded, chunk, plan)
    assert torch.equal(dst, x[:total_rows] + 1)
    assert torch.equal(dst_padded[:total_rows], dst)
    assert (dst_padded[total_rows:] == 1).all()


@pytest.mark.parametrize("rows, world, chunks", [(-1, 8, 2), (0, 0, 2), (35, 8, 0)])
def test_invalid_row_chunk_plan(rows, world, chunks):
    with pytest.raises(ValueError):
        row_chunk.make_row_chunk_plan(rows, world, chunks)


def _row_ids(rows):
    ids = torch.arange(1, rows + 1)
    return torch.stack((ids, ids.remainder(5), ids.remainder(3), -ids), 1).bfloat16()


@pytest.mark.parametrize(
    "total_rows, num_chunks", [(32, 2), (32, 4), (17, 2), (35, 2), (35, 4)]
)
def test_chunked_reduce_scatter_eight_rank_parity_and_order(
    monkeypatch, eager_hip, fake_mori, total_rows, num_chunks
):
    group, side_stream, current = eager_hip
    overlap.maybe_init_sdma_overlap(group)
    no_vote = Mock(side_effect=AssertionError("unexpected forward CPU vote"))
    monkeypatch.setattr(overlap.dist, "all_gather_object", no_vote)
    plan = row_chunk.make_row_chunk_plan(total_rows, WORLD_SIZE, num_chunks)
    x = _row_ids(total_rows).repeat(1, 2)  # 16-byte BF16 rows
    xs = [x + r for r in range(WORLD_SIZE)]
    ws = [(torch.eye(x.shape[1]) * (1 + r % 3)).bfloat16() for r in range(WORLD_SIZE)]
    padded_rows = plan.shard_rows * WORLD_SIZE
    full_partials = [
        torch.nn.functional.pad(a @ w, (0, 0, 0, padded_rows - total_rows))
        for a, w in zip(xs, ws)
    ]
    full_reduce = torch.stack(full_partials).sum(0, dtype=torch.float32).bfloat16()
    shard_shape = (WORLD_SIZE, plan.shard_rows, x.shape[1])
    events = []

    def reduce_scatter(output, source, *, stream):
        # The virtual network checks this rank's send and feeds it the
        # independent reference slices of every rank.
        assert stream is side_stream
        c = plan.chunks[sum(e[0] == "start" for e in events)]
        events.append(("start", c.index))
        sent = full_partials[rank].view(shard_shape)[:, c.lo : c.hi]
        assert torch.equal(source, sent.reshape_as(source))
        # The kernel adds BF16 contributions in source-rank order in FP32.
        accum = torch.zeros_like(output, dtype=torch.float32)
        for partial in full_partials:
            accum.add_(partial.view(shard_shape)[rank, c.lo : c.hi])
        output.copy_(accum)

    def produce(c):
        # Each partial is produced while the previous chunk is in flight.
        assert events[-1:] == ([("start", c.index - 1)] if c.index else [])
        events.append(("produce", c.index))
        # No bias: padded activations produce zero partials.
        return row_chunk.pack_row_chunk(xs[rank], c, plan) @ ws[rank]

    fake_mori.colls.rs.reduce_scatter.side_effect = reduce_scatter
    expected = [(e, i) for i in range(num_chunks) for e in ("produce", "start")]
    for rank in range(WORLD_SIZE):
        group.rank_in_group = rank
        for _ in range(2):
            events.clear()
            current.wait_stream.reset_mock()
            out = torch.full((plan.shard_rows, x.shape[1]), 123, dtype=x.dtype)
            assert row_chunk.try_chunked_sdma_reduce_scatter(
                out, plan=plan, group=group, side_stream=side_stream, produce=produce
            )
            assert torch.equal(
                out.view(torch.int16),
                full_reduce.view(shard_shape)[rank].view(torch.int16),
            )
            assert events == expected
            current.wait_stream.assert_called_once_with(side_stream)
    no_vote.assert_not_called()
    overlap.dist.barrier.assert_not_called()
    assert not overlap._state.tainted and not overlap._state.has_pending()


@pytest.mark.parametrize("abort", [False, True])
def test_chunked_keeps_sends_alive_until_side_stream_join(eager_hip, fake_mori, abort):
    group, side_stream, current = eager_hip
    plan = row_chunk.make_row_chunk_plan(32, WORLD_SIZE, 4)
    out = torch.empty((plan.shard_rows, 8), dtype=torch.bfloat16)
    sends = []
    launched = 0
    joined = False

    def reduce_scatter(output, source, *, stream):
        # A Mock would retain the send tensor in its call history.
        nonlocal launched
        assert source is sends[-1]() and stream is side_stream
        launched += 1

    fake_mori.colls.rs = SimpleNamespace(reduce_scatter=reduce_scatter)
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
        assert launched == len(sends) == len(plan.chunks) - int(abort)
        assert all(ref() is not None for ref in sends)
        joined = True

    current.wait_stream.side_effect = join
    args = dict(plan=plan, group=group, side_stream=side_stream, produce=produce)
    if abort:
        with pytest.raises(ValueError, match="produce failed"):
            row_chunk.try_chunked_sdma_reduce_scatter(out, **args)
    else:
        assert row_chunk.try_chunked_sdma_reduce_scatter(out, **args)
    assert joined
    assert all(ref() is None for ref in sends)
    assert overlap._state.tainted is abort and not overlap._state.has_pending()


@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "capture",
        "compile",
        "deterministic",
        "torch_deterministic",
        "one_chunk",
        "empty_chunk",
        "misaligned_bytes",
        "misaligned_chunk",
        "misaligned_pointer",
        "capacity",
        "stream",
        "world_size",
        "shard_shape",
        "setup",
        "no_rs",
    ],
)
def test_chunked_declines_before_callbacks(monkeypatch, eager_hip, fake_mori, reason):
    group, stream, _ = eager_hip
    rs = fake_mori.colls.rs
    if reason == "no_rs":
        fake_mori.colls.rs = None
    if reason != "setup":
        overlap.maybe_init_sdma_overlap(group)
    plan = row_chunk.make_row_chunk_plan(35, WORLD_SIZE, 2)
    local = torch.zeros(plan.shard_rows, 8, dtype=torch.bfloat16)
    if reason == "disabled":
        monkeypatch.setenv("SGLANG_AMD_SDMA_OVERLAP", "0")
    elif reason == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif reason == "deterministic":
        monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    elif reason == "torch_deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    elif reason == "one_chunk":
        plan = row_chunk.make_row_chunk_plan(35, WORLD_SIZE, 1)
    elif reason == "empty_chunk":
        plan = row_chunk.make_row_chunk_plan(17, WORLD_SIZE, 4)
        local = local[: plan.shard_rows]
    elif reason == "misaligned_bytes":
        local = torch.zeros(plan.shard_rows, 3, dtype=local.dtype)
    elif reason == "misaligned_chunk":
        # A shard of 8-byte rows is eligible, but its odd-width chunks are not.
        local = torch.zeros(plan.shard_rows + 1, 4, dtype=local.dtype)
        plan = row_chunk.make_row_chunk_plan(48, WORLD_SIZE, 2)
        assert local.shape[0] == plan.shard_rows and plan.chunks[0].width == 3
    elif reason == "misaligned_pointer":
        local = local.new_empty(local.numel() + 1)[1:].view_as(local)
    elif reason == "capacity":
        monkeypatch.setattr(overlap, "_CCO_MAX_SHARD_BYTES", 32)
    elif reason == "stream":
        overlap._state.stream = object()
    elif reason == "world_size":
        plan = row_chunk.make_row_chunk_plan(35, WORLD_SIZE - 1, 2)
    elif reason == "shard_shape":
        local = local[:-1]
    no_vote = Mock(side_effect=AssertionError("unexpected forward CPU vote"))
    monkeypatch.setattr(overlap.dist, "all_gather_object", no_vote)
    produce = Mock(side_effect=AssertionError("callback on fallback"))
    assert not row_chunk.try_chunked_sdma_reduce_scatter(
        local, plan=plan, group=group, side_stream=stream, produce=produce
    )
    produce.assert_not_called()
    no_vote.assert_not_called()
    rs.reduce_scatter.assert_not_called()
    assert overlap._state is None or not overlap._state.tainted


@pytest.mark.parametrize("failure", ["first", "middle", "last", "rejected", "launch"])
def test_chunked_failure_drains_and_taints(eager_hip, fake_mori, failure):
    group, stream, current = eager_hip
    overlap.maybe_init_sdma_overlap(group)
    plan = row_chunk.make_row_chunk_plan(32, WORLD_SIZE, 4)
    local = torch.zeros((plan.shard_rows, 8), dtype=torch.bfloat16)
    error_at = {"first": 0, "middle": 1, "last": 3}.get(failure, 2)
    launch = fake_mori.colls.rs.reduce_scatter

    def produce(c):
        if c.index == error_at:
            if failure == "rejected":
                # A send the collective cannot take, after peers have started.
                return local.new_zeros((c.width * WORLD_SIZE, 3))
            if failure == "launch":
                launch.side_effect = ValueError("chunk failed")
            else:
                raise ValueError("chunk failed")
        return local.new_zeros((c.width * WORLD_SIZE, *local.shape[1:]))

    args = dict(plan=plan, group=group, side_stream=stream, produce=produce)
    error = RuntimeError if failure == "rejected" else ValueError
    with pytest.raises(error, match="rejected an eligible|chunk failed"):
        row_chunk.try_chunked_sdma_reduce_scatter(local, **args)
    assert launch.call_count == error_at + (failure == "launch")
    # Every send that may have launched is drained before it is released.
    assert current.wait_stream.call_count >= int(failure != "first")
    for call in current.wait_stream.call_args_list:
        assert call.args == (stream,)
    assert overlap._state.tainted and not overlap._state.has_pending()
    with pytest.raises(RuntimeError, match="tainted"):
        row_chunk.try_chunked_sdma_reduce_scatter(local, **args)


@pytest.mark.parametrize(
    "mode,num_tokens",
    [
        ("sdma", 4095),
        ("sdma", 4096),
        ("sdma", 8191),
        ("sdma", 8192),
        ("disabled", 8192),
        ("declined", 8192),
        ("ag_error", 8192),
        ("gate_error", 8192),
        ("packed_error", 4096),
        ("packed_error", 8192),
        ("rs_error", 4096),
    ],
)
def test_moe_side_stream_overlap(monkeypatch, eager_hip, fake_mori, mode, num_tokens):
    group, side_stream, current = eager_hip
    use_sdma = mode not in ("disabled", "declined")
    use_1hop = use_sdma and num_tokens >= 8192
    packed_uses_sdma = use_sdma and num_tokens >= 4096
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
    colls = fake_mori.colls
    normed_view = None

    def onehop_post(source, *, stream):
        nonlocal normed_view
        assert stream is side_stream
        events.append("onehop_post")
        normed_view = source.repeat(WORLD_SIZE, 1)
        return normed_view

    def onehop_release(stream):
        assert stream is active is current
        events.append("onehop_release")

    def all_gather(output, source, *, stream):
        assert stream is side_stream
        side_event("ag_start")
        output.copy_(source.repeat(WORLD_SIZE, 1))

    def reduce_scatter(output, source, *, stream):
        assert stream is side_stream
        side_event("rs_start")
        output.zero_()

    colls.ag_1hop.post_sdma.side_effect = onehop_post
    colls.ag_1hop.release_credit.side_effect = onehop_release
    colls.ag.all_gather.side_effect = all_gather
    colls.rs.reduce_scatter.side_effect = reduce_scatter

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
            if mode == "packed_error":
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
        # The packed shard (8 quant bytes + 8 top-k bytes per row) is 16-byte aligned.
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
        # Unwinding under a started collective drains it and refuses reuse.
        assert not overlap._state.has_pending()
        assert overlap._state.tainted
    else:
        run()
        if mode == "sdma":
            assert not overlap._state.has_pending()
            assert not overlap._state.tainted
    torch.Tensor.record_stream.assert_not_called()

    assert layer._row_front_out is None
    assert start_1hop.call_count == int(mode != "disabled" and num_tokens >= 8192)
    assert starts[0].call_count == int(
        mode not in ("disabled", "ag_error") and num_tokens >= 4096
    )
    assert starts[1].call_count == int(
        mode not in ("disabled", "ag_error", "gate_error", "packed_error")
    )
    assert colls.ag_1hop.post_sdma.call_count == int(use_1hop)
    assert colls.ag_1hop.release_credit.call_count == int(use_1hop)

    front = ["onehop_post" if use_1hop else "tp_ag", "front_compute"]
    if mode == "ag_error":
        # The borrowed view is returned after the side stream is joined.
        assert events == front + ["join_stream", "onehop_release"]
        return
    # The shared experts read the normed gather while the packed gather is in
    # flight; the one-hop credit returns right after its last read.
    shared = ["shard_front_return", "normed_wait", "shared_gate"]
    if use_1hop:
        shared.append("onehop_release")
    if mode != "gate_error":
        shared.append("shared_down")
    expected = front + [
        "normed_record",
        "ag_start" if packed_uses_sdma else "tp_ag",
        *shared,
        "join_stream",
    ]
    if mode not in ("gate_error", "packed_error"):
        # The routed experts run under the shared reduce-scatter.
        expected += ["rs_start" if use_sdma else "tp_rs", "routed_compute"]
        if mode != "rs_error":
            expected.append("tp_rs")
        expected.append("join_stream")
    assert events == expected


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
        monkeypatch.setattr(overlap, "_CCO_MAX_SHARD_BYTES", 16)

    class Unquantized:
        def apply(self, proj, x):
            return torch.nn.functional.linear(x, proj.weight)

    class Projection(SimpleNamespace):
        pass

    monkeypatch.setattr(kimi_k3_hip, "RowParallelLinear", Projection)
    monkeypatch.setattr(kimi_k3_hip, "UnquantizedLinearMethod", Unquantized)
    x = _row_ids(4099).repeat(1, 2)  # 16-byte BF16 rows
    width = x.shape[1]
    monkeypatch.setattr(kimi_k3_hip, "_MIN_CHUNKED_OPROJ_TOKENS", x.shape[0])
    proj = Projection(
        tp_group=group,
        input_size_per_partition=width,
        output_size=width,
        bias=None,
        input_is_parallel=True,
        reduce_results=False,
        use_decode_attn_tp=False,
        quant_method=Unquantized(),
        weight=torch.eye(width, dtype=x.dtype),
    )
    plan = row_chunk.make_row_chunk_plan(x.shape[0], WORLD_SIZE, 4)
    start, valid = attn_bank_hip.row_shard(x.shape[0], WORLD_SIZE, group.rank_in_group)
    # Use the same sum in the fixture's default reduce-scatter and the SDMA one.
    original_rs = Mock(
        side_effect=lambda out, src: out.copy_(src[start : start + valid] * WORLD_SIZE)
    )
    group.reduce_scatter_tensor = original_rs
    group.all_gather_into_tensor = lambda out, src: out.copy_(src.repeat(WORLD_SIZE, 1))

    def sdma_rs(output, source, *, stream):
        rows = source.view(WORLD_SIZE, output.shape[0], -1)
        output.copy_(rows[group.rank_in_group] * WORLD_SIZE)

    fake_mori.colls.rs.reduce_scatter.side_effect = sdma_rs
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
        assert fake_mori.colls.rs.reduce_scatter.call_count == (0 if declines else 4)
        assert torch.equal(actual, expected)
        assert torch.equal(batch.residual_stream.residual, expected_residual)
        assert not overlap._state.tainted and not overlap._state.has_pending()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
