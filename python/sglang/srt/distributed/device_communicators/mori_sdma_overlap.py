"""Eager, single-node TP overlap on MORI's CCO SDMA collectives.

A thin adapter over ``mori.ops.cco_sdma``: one communicator and one side stream
per process carry a reduce-scatter and an all-gather sharing one inbox, plus a
one-hop all-gather into a borrowed slot. Calls and eligibility must match
across TP ranks. A started collective is fully enqueued on the side stream,
behind its producer; callers enqueue independent compute, then finish() and
join the side stream. Inbox reuse is ordered entirely on the GPU.
"""

from __future__ import annotations

import ctypes
import logging
import os
import socket
from dataclasses import dataclass
from functools import cache
from typing import Any, Callable, Optional, TypeVar

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Covers a 16K x 7168 BF16 input at TP8.
_CCO_MAX_SHARD_BYTES = 32 * 1024 * 1024
_OPS = ("rs", "ag", "ag_1hop")
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_T = TypeVar("_T")


class MoriHipInitError(RuntimeError):
    """Fatal HIP state after MORI initialization; do not fall back."""


def clear_peer_access_already_enabled() -> None:
    # Avoid touching the runtime in CPU tests (including mocked HIP builds).
    if not torch.version.hip or not torch.cuda.is_initialized():
        return
    try:
        path = None
        try:
            with open("/proc/self/maps") as maps:
                path = next(
                    (ln.split()[-1] for ln in maps if "libamdhip64" in ln), None
                )
        except OSError:
            pass
        get_last_error = ctypes.CDLL(path or "libamdhip64.so").hipGetLastError
        get_last_error.argtypes = []
        get_last_error.restype = ctypes.c_int
        error = get_last_error()
    except (OSError, AttributeError) as exc:
        raise MoriHipInitError("Cannot check HIP error after MORI init") from exc
    # hipSuccess and hipErrorPeerAccessAlreadyEnabled (ROCm hip_runtime_api.h).
    if error not in (0, 704):
        raise MoriHipInitError(f"MORI init left unexpected HIP error {error}")


def sdma_overlap_enabled() -> bool:
    return envs.SGLANG_AMD_SDMA_OVERLAP.get()


@cache
def get_eager_tp_side_stream(device: torch.device) -> torch.cuda.Stream:
    # Share the stream selected at TP setup with the existing overlap callers.
    return torch.cuda.Stream(device=device)


def _load_backend():
    from mori.ops import cco_sdma

    if getattr(cco_sdma, "API_VERSION", 0) < 1:
        raise RuntimeError("mori.ops.cco_sdma is older than API_VERSION 1")
    return cco_sdma


@dataclass
class _SdmaState:
    colls: Any  # mori.ops.cco_sdma.CcoSdmaCollectives
    stream: torch.cuda.Stream
    pending: Optional[_SdmaOp] = None  # rs/ag share the inbox
    pending_1hop: Optional[SdmaOneHopAllGather] = None
    tainted: bool = False

    def has_pending(self, *, allow_1hop_borrow=False) -> bool:
        # The inbox AG can run on its own window once the one-hop gather has
        # enqueued its side-stream ready event.
        onehop = self.pending_1hop
        return self.pending is not None or (
            onehop is not None and not (allow_1hop_borrow and onehop.ready is not None)
        )


# The communicator is process-global: bind to one TP group and one stream.
_owner = None
_state: Optional[_SdmaState] = None


def _eligible_group(tp_group) -> bool:
    return (
        tp_group.world_size > 1
        and tp_group.cpu_group is not None
        and torch.version.hip is not None
        and torch.cuda.is_available()
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    )


def _init_step(group, fn: Callable[[], _T]) -> _T:
    """Agree on setup failure before any rank enters the next setup stage."""
    errors = [None] * dist.get_world_size(group)
    try:
        result = fn()
        error = None
    except MoriHipInitError as exc:
        error = exc
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    dist.all_gather_object(errors, error, group=group)
    for error in errors:
        if isinstance(error, MoriHipInitError):
            raise error
    for error in errors:
        if error is not None:
            raise RuntimeError(error)
    return result


def _init_cco(tp_group, stream) -> Optional[_SdmaState]:
    group, rank, size = tp_group.cpu_group, tp_group.rank_in_group, tp_group.world_size

    def prepare():
        # Local checks only: a failure here falls back on every TP rank.
        backend = _load_backend()
        if not 2 <= size <= backend.MAX_WORLD:
            raise RuntimeError(f"CCO SDMA supports 2..{backend.MAX_WORLD} TP ranks")
        if os.environ.get("MORI_ENABLE_SDMA") != "1":
            raise RuntimeError("set MORI_ENABLE_SDMA=1 before launch")
        from mori import cco

        vmm = backend.per_rank_vmm(_CCO_MAX_SHARD_BYTES, size)
        uid = cco.Communicator.get_unique_id() if rank == 0 else None
        side = get_eager_tp_side_stream(tp_group.device) if stream is None else stream
        return backend, cco, vmm, uid, side

    backend, cco, vmm, uid, stream = _init_step(group, prepare)
    hosts = [None] * size
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    if len(set(hosts)) != 1:
        raise RuntimeError("MORI SDMA overlap requires a single-node TP group")
    uid_list = [uid]
    dist.broadcast_object_list(uid_list, src=tp_group.ranks[0], group=group)

    def agree(local_ok) -> bool:
        votes = [None] * size
        dist.all_gather_object(votes, bool(local_ok), group=group)
        return all(votes)

    comms = []
    with torch.cuda.device(tp_group.device):
        try:
            _init_step(
                group,
                lambda: comms.append(
                    cco.Communicator.init(size, rank, uid_list[0], per_rank_vmm=vmm)
                ),
            )
            _init_step(group, clear_peer_access_already_enabled)
            # Each member's setup is voted through agree, so a None is rank-uniform.
            colls = _init_step(
                group,
                lambda: backend.create_collectives(
                    comms[0],
                    max_shard_bytes=_CCO_MAX_SHARD_BYTES,
                    stream=stream,
                    agree=agree,
                    ops=_OPS,
                    sdma_queue_count=2,
                    record_streams=False,
                ),
            )
            if all(getattr(colls, op) is None for op in _OPS):
                raise RuntimeError("no CCO SDMA collective is available")
        except BaseException:
            # Also frees whatever a partially built collective still holds.
            for comm in comms:
                comm.destroy()
            raise
    return _SdmaState(colls, stream)


def maybe_init_sdma_overlap(
    tp_group, *, stream: Optional[torch.cuda.Stream] = None
) -> None:
    """Reserve MORI's windows on all TP ranks, outside graph capture.

    Call with the same SGLANG opt-in and determinism settings on every rank. A
    missing or older ``mori`` leaves every rank on the ordinary TP collectives.
    """
    global _owner, _state
    if (
        _owner is not None
        or not sdma_overlap_enabled()
        or not _eligible_group(tp_group)
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    _owner = tp_group
    try:
        _state = _init_cco(tp_group, stream)
    except MoriHipInitError:
        raise
    except Exception as exc:
        logger.warning("Disabling MORI SDMA overlap: %s", exc)


def _cco_shard_supported(nbytes: int) -> bool:
    return 0 < nbytes <= _CCO_MAX_SHARD_BYTES and nbytes % 16 == 0


def _start_state(
    output, input, tp_group, stream, op: str, *, allow_1hop_borrow=False
) -> Optional[_SdmaState]:
    """The state when this rank may launch ``op`` on these buffers, else None."""
    if not sdma_overlap_enabled():
        return None
    if _owner is tp_group and _state is not None:
        if _state.tainted:
            raise RuntimeError(
                "MORI SDMA state is tainted; restart the TP worker group"
            )
        if _state.has_pending(allow_1hop_borrow=allow_1hop_borrow):
            raise RuntimeError("A MORI SDMA operation is already pending")
    if not (
        stream is not None
        and _eligible_group(tp_group)
        and input.is_cuda
        and input.device == output.device == tp_group.device == stream.device
        and input.device.index == torch.cuda.current_device()
        and not torch.cuda.is_current_stream_capturing()
        and input.dtype == output.dtype
        and input.dtype in _DTYPES
        and input.ndim > 0
        and output.ndim == input.ndim
        and input.shape[1:] == output.shape[1:]
        and input.is_contiguous()
        and output.is_contiguous()
        and _cco_shard_supported(min(input.nbytes, output.nbytes))
        and input.data_ptr() % 16 == output.data_ptr() % 16 == 0
    ):
        return None
    if _owner is None:
        maybe_init_sdma_overlap(tp_group, stream=stream)
    if _owner is not tp_group or _state is None or _state.stream != stream:
        return None
    return _state if getattr(_state.colls, op) is not None else None


@dataclass
class _SdmaOp:
    state: _SdmaState
    stream: torch.cuda.Stream

    @classmethod
    def _start(cls, state, stream, launch: Callable[[], None]):
        # Order the side stream behind the producer, then enqueue the whole
        # collective. MORI reads raw pointers and does not record the stream:
        # callers keep both buffers alive until they join the side stream.
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        handle = state.pending = cls(state, stream)
        try:
            with torch.cuda.stream(stream):
                launch()
        except BaseException:
            # A throwing launch may have enqueued only part of the protocol;
            # falling back rank-locally after that can strand peers.
            state.tainted, state.pending = True, None
            raise
        return handle

    def finish(self) -> None:
        if self.state.pending is not self:
            raise RuntimeError("MORI SDMA operation is not pending")
        self.state.pending = None

    def abort(self) -> None:
        """Drain a started operation on unwind without reusing the collectives."""
        if self.state.pending is not self:
            return
        self.state.tainted, self.state.pending = True, None
        try:
            torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)
        except Exception:
            logger.exception("Failed to drain aborted MORI SDMA operation")


class SdmaAllGather(_SdmaOp):
    pass


class SdmaReduceScatter(_SdmaOp):
    pass


@dataclass
class SdmaOneHopAllGather:
    state: _SdmaState
    stream: torch.cuda.Stream
    ready: Optional[torch.cuda.Event] = None

    def finish(self) -> torch.cuda.Event:
        """Record when the already-enqueued gather has finished on the side stream."""
        if self.state.pending_1hop is not self or self.ready is not None:
            raise RuntimeError("One-hop MORI SDMA gather is not awaiting finish")
        self.ready = self.stream.record_event()
        return self.ready

    def _release_credit(self, stream: torch.cuda.Stream) -> None:
        try:
            self.state.colls.ag_1hop.release_credit(stream)
        except BaseException:
            self.state.tainted = True
            raise
        finally:
            self.state.pending_1hop = None

    def release_credit(self, stream: torch.cuda.Stream) -> None:
        """Enqueue after the last read of the gathered view on the compute stream."""
        if self.state.pending_1hop is not self or self.ready is None:
            raise RuntimeError("One-hop MORI SDMA gather is not ready to release")
        self._release_credit(stream)

    def abort(self) -> None:
        """Join the side stream and return credit for a gather not yet released."""
        if self.state.pending_1hop is not self:
            return
        self.state.tainted = True
        try:
            current = torch.cuda.current_stream(self.stream.device)
            current.wait_stream(self.stream)
            self._release_credit(current)
        except Exception:
            logger.exception("Failed to drain aborted one-hop MORI SDMA gather")


def try_start_sdma_all_gather_1hop(
    input: torch.Tensor, tp_group, stream: torch.cuda.Stream
) -> tuple[Optional[SdmaOneHopAllGather], Optional[torch.Tensor]]:
    """Start a gather into a borrowed view; pair finish() with release_credit()."""
    state = _start_state(input, input, tp_group, stream, "ag_1hop")
    if state is None:
        return None, None
    stream.wait_stream(torch.cuda.current_stream(input.device))
    handle = state.pending_1hop = SdmaOneHopAllGather(state, stream)
    try:
        output = state.colls.ag_1hop.post_sdma(input, stream=stream)
    except BaseException:
        # A throwing post may have launched part of the protocol.
        state.tainted, state.pending_1hop = True, None
        raise
    return handle, output


def try_start_sdma_all_gather(
    output: torch.Tensor, input: torch.Tensor, tp_group, stream: torch.cuda.Stream
) -> Optional[SdmaAllGather]:
    state = _start_state(output, input, tp_group, stream, "ag", allow_1hop_borrow=True)
    if state is None or output.shape[0] != input.shape[0] * tp_group.world_size:
        return None
    # The input may alias the output only as this rank's exact shard.
    src, dst = input.data_ptr(), output.data_ptr()
    local = dst + tp_group.rank_in_group * input.nbytes
    if src != local and src < dst + output.nbytes and dst < src + input.nbytes:
        return None
    return SdmaAllGather._start(
        state, stream, lambda: state.colls.ag.all_gather(output, input, stream=stream)
    )


def try_start_sdma_reduce_scatter(
    output: torch.Tensor, input: torch.Tensor, tp_group, stream: torch.cuda.Stream
) -> Optional[SdmaReduceScatter]:
    state = _start_state(output, input, tp_group, stream, "rs")
    if state is None or input.shape[0] != output.shape[0] * tp_group.world_size:
        return None
    # The output may alias the input only as this rank's exact shard.
    local = input.data_ptr() + tp_group.rank_in_group * output.nbytes
    if 0 < abs(output.data_ptr() - local) < output.nbytes:
        return None
    return SdmaReduceScatter._start(
        state,
        stream,
        lambda: state.colls.rs.reduce_scatter(output, input, stream=stream),
    )


def sdma_reduce_scatter_ready(local: torch.Tensor, tp_group, stream) -> bool:
    """Whether an initialized reduce-scatter takes shards like ``local``.

    Never initializes: backend availability was agreed at setup.
    """
    return (
        _owner is tp_group
        and _start_state(local, local, tp_group, stream, "rs") is not None
    )


def taint_sdma_overlap(tp_group) -> None:
    """Refuse further SDMA collectives after a rank left a pipeline midway."""
    if _owner is tp_group and _state is not None:
        _state.tainted = True
