"""Eager, single-node TP overlap using MORI's split-phase SDMA collectives.

Calls and eligibility must match across TP ranks. The side stream waits for its
producer here; callers enqueue independent compute before finish(), then join
the side stream. Legacy AllgatherSdma/All2allSdma transit reuse also requires
a peer rendezvous (the MoE sites have subsequent TP collectives). The chunked
helpers perform that rendezvous for legacy collectives. CCO AllGather and
ReduceScatter order inbox reuse entirely on the GPU.
"""

from __future__ import annotations

import logging
import math
import os
import socket
from dataclasses import dataclass
from functools import cache
from typing import Any, Callable, Optional, TypeVar

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.mori_ccosdma_rs import (
    CcoSdmaReduceScatter,
    MoriHipInitError,
    clear_peer_access_already_enabled,
)
from sglang.srt.environ import envs

from .mori_ccosdma_ag import CcoSdmaAllGather, CcoSdmaOneHopAllGather

logger = logging.getLogger(__name__)

# Same per-buffer capacity as MORI's default 512 MiB split transit allocation.
_TRANSIT_BYTES = 256 * 1024 * 1024
# Covers a 16K x 7168 BF16 input at TP8.
_CCO_MAX_SHARD_BYTES = 32 * 1024 * 1024
# MORI's A2A PUT launches 64 threads, one per (peer, SDMA channel),
# and supports up to eight channels per peer.
_MAX_TP_SIZE = 8
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_T = TypeVar("_T")


def sdma_overlap_enabled() -> bool:
    return envs.SGLANG_AMD_SDMA_OVERLAP.get()


@cache
def get_eager_tp_side_stream(device: torch.device) -> torch.cuda.Stream:
    # Share the stream selected at TP setup with the existing overlap callers.
    return torch.cuda.Stream(device=device)


def _eligible_group(tp_group) -> bool:
    return (
        1 < tp_group.world_size <= _MAX_TP_SIZE
        and tp_group.cpu_group is not None
        and torch.version.hip is not None
        and torch.cuda.is_available()
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    )


def _eligible(
    output: torch.Tensor,
    input: torch.Tensor,
    tp_group,
    stream,
    *,
    allow_1hop_borrow=False,
) -> bool:
    if not sdma_overlap_enabled():
        return False
    if _owner is tp_group and _state is not None:
        if _state.tainted:
            raise RuntimeError(
                "MORI SDMA state is tainted; restart the TP worker group"
            )
        if _state.has_pending(allow_1hop_borrow=allow_1hop_borrow):
            raise RuntimeError("A MORI SDMA operation is already pending")
    return (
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
        and input.numel() > 0
        and input.data_ptr() % 4 == output.data_ptr() % 4 == 0
    )


@dataclass
class _Collective:
    op: Any
    pending: Optional[_SdmaOp | SdmaOneHopAllGather] = None


@dataclass
class _SdmaState:
    ag: Optional[_Collective] = None
    a2a: Optional[_Collective] = None
    cco_rs: Optional[_Collective] = None
    cco_ag: Optional[_Collective] = None
    cco_ag_1hop: Optional[_Collective] = None
    stream: Optional[torch.cuda.Stream] = None
    recv_buf: Optional[torch.Tensor] = None
    tainted: bool = False

    def has_pending(self, *, allow_1hop_borrow=False) -> bool:
        # The packed AG can proceed on its independent window/communicator
        # once the normed gather has enqueued its side-stream ready event.
        onehop = self.cco_ag_1hop.pending if self.cco_ag_1hop is not None else None
        return (
            onehop is not None and not (allow_1hop_borrow and onehop.ready is not None)
        ) or any(
            c is not None and c.pending is not None
            for c in (self.ag, self.a2a, self.cco_rs, self.cco_ag)
        )


# MORI shmem is process-global. This prototype binds to one TP group/stream.
_owner = None
_state: Optional[_SdmaState] = None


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


def _init_legacy(tp_group) -> tuple[_Collective, _Collective]:
    group = tp_group.cpu_group
    rank, size = tp_group.rank_in_group, tp_group.world_size
    hosts = [None] * size
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    if len(set(hosts)) != 1:
        raise RuntimeError("MORI SDMA overlap requires a single-node TP group")

    def prepare_shmem():
        from mori import cpp, shmem
        from mori.ccl import All2allSdma, AllgatherSdma
        from mori.shmem.api import _ensure_shmem_module

        if os.environ.get("MORI_ENABLE_SDMA", "").strip().lower() in (
            "",
            "0",
            "false",
            "no",
            "off",
        ):
            raise RuntimeError("set MORI_ENABLE_SDMA=1 before launch")
        # Check local bindings/JIT and create the root UID before any SHMEM
        # bootstrap, so these local failures can fall back on every TP rank.
        if not hasattr(cpp, "AllgatherSdmaHandle") or not hasattr(
            cpp, "All2allSdmaHandle"
        ):
            raise RuntimeError("MORI SDMA bindings are unavailable")
        _ensure_shmem_module()
        uid = shmem.shmem_get_unique_id() if rank == 0 else None
        return shmem, AllgatherSdma, All2allSdma, uid

    with torch.cuda.device(tp_group.device):
        shmem, ag_cls, a2a_cls, uid = _init_step(group, prepare_shmem)
        uid_list = [uid]
        dist.broadcast_object_list(uid_list, src=tp_group.ranks[0], group=group)

        def init_shmem():
            status = shmem.shmem_init_attr(
                shmem.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, size, uid_list[0]
            )
            clear_peer_access_already_enabled()
            if status != 0:
                raise RuntimeError(f"MORI shmem init returned {status}")
            if (shmem.shmem_mype(), shmem.shmem_npes()) != (rank, size):
                raise RuntimeError("MORI shmem does not match the TP rank/size")
            from mori.ccl.collective import _ensure_ccl_jit

            _ensure_ccl_jit()

        _init_step(group, init_shmem)
        buffers = {"transit_buffer_size": 2 * _TRANSIT_BYTES}

        def init_handle(cls):
            handle = cls(rank, size, **buffers)
            clear_peer_access_already_enabled()
            return handle

        ag = _init_step(group, lambda: init_handle(ag_cls))
        a2a = _init_step(group, lambda: init_handle(a2a_cls))
    return _Collective(ag), _Collective(a2a)


def maybe_init_sdma_overlap(
    tp_group, *, stream: Optional[torch.cuda.Stream] = None
) -> None:
    """Reserve MORI's buffers before KV-cache sizing.

    Call on all TP ranks with the same SGLANG opt-in and determinism settings.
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
    group = tp_group.cpu_group
    state = _SdmaState()
    if tp_group.world_size == _MAX_TP_SIZE:
        try:
            if stream is None:
                stream = _init_step(
                    group, lambda: get_eager_tp_side_stream(tp_group.device)
                )
            # try_create collectively agrees on availability before returning.
            cco_rs = _init_step(
                group,
                lambda: CcoSdmaReduceScatter.try_create(
                    tp_group,
                    max_shard_bytes=_CCO_MAX_SHARD_BYTES,
                    post_stream=stream,
                    reduce_stream=stream,
                    enabled=True,
                    sdma_queue_count=2,
                    record_streams=False,
                ),
            )
        except MoriHipInitError:
            raise
        except Exception as exc:
            logger.warning("CCO SDMA ReduceScatter unavailable: %s", exc)
        else:
            if cco_rs is not None:
                state.cco_rs = _Collective(cco_rs)
                state.stream = stream
                try:
                    cco_ag = _init_step(
                        group,
                        lambda: CcoSdmaAllGather.try_create(
                            tp_group,
                            _CCO_MAX_SHARD_BYTES,
                            stream,
                            sdma_queue_count=2,
                            record_streams=False,
                        ),
                    )
                    if cco_ag is not None:
                        state.cco_ag = _Collective(cco_ag)
                except MoriHipInitError:
                    raise
                except Exception as exc:
                    logger.warning("CCO SDMA AllGather unavailable: %s", exc)
                try:
                    cco_ag_1hop = _init_step(
                        group,
                        lambda: CcoSdmaOneHopAllGather.try_create(
                            tp_group, _CCO_MAX_SHARD_BYTES, stream
                        ),
                    )
                    if cco_ag_1hop is not None:
                        state.cco_ag_1hop = _Collective(cco_ag_1hop)
                except MoriHipInitError:
                    raise
                except Exception as exc:
                    logger.warning("One-hop CCO SDMA AllGather unavailable: %s", exc)

    # Never mix CCO with process-global SHMEM. If only CCO RS is available,
    # callers fall back to ordinary TP AllGather instead of a legacy heap.
    if state.cco_rs is None:
        try:
            state.ag, state.a2a = _init_legacy(tp_group)
        except MoriHipInitError:
            raise
        except Exception as exc:
            logger.warning("Disabling MORI SDMA overlap: %s", exc)
            return
        # All peers must finish JIT/setup before the first bounded SDMA wait.
        dist.barrier(group=group)
    _state = state


def _get_state(tp_group, stream) -> Optional[_SdmaState]:
    if _owner is None:
        maybe_init_sdma_overlap(tp_group, stream=stream)
    if _owner is not tp_group or _state is None:
        return None
    # Legacy handles can bind to the MoE side stream on first use.
    if _state.stream is None:
        _state.stream = stream
    return _state if _state.stream == stream else None


@dataclass
class _SdmaOp:
    state: _SdmaState
    collective: _Collective
    stream: torch.cuda.Stream
    input: torch.Tensor
    output: torch.Tensor

    def _taint(self) -> None:
        # After a possible launch, falling back rank-locally can strand peers.
        self.state.tainted = True
        self.collective.pending = None

    def _start(self, target: torch.Tensor, count: int) -> None:
        self.collective.pending = self
        try:
            self._post(target, count)
        except BaseException:
            # A throwing start may have enqueued only part of the protocol.
            self._taint()
            raise

    def _post(self, target: torch.Tensor, count: int) -> None:
        # MORI uses raw pointers; protect storage even if the caller unwinds
        # before joining the side stream.
        self.input.record_stream(self.stream)
        target.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            if not self.collective.op.start_async(
                self.input, target, count, stream=self.stream
            ):
                raise RuntimeError("MORI SDMA launch failed")

    def _wait(self) -> None:
        self.collective.op.wait_async(stream=self.stream)

    def finish(self) -> None:
        if self.collective.pending is not self:
            raise RuntimeError("MORI SDMA operation is not pending")
        try:
            with torch.cuda.stream(self.stream):
                self._wait()
                self._consume()
        except BaseException:
            self._taint()
            raise
        self.collective.pending = None

    def _consume(self) -> None:
        pass

    def abort(self) -> None:
        """Drain a started operation on unwind without reusing its handles."""
        if self.collective.pending is not self:
            return
        self._taint()
        try:
            try:
                with torch.cuda.stream(self.stream):
                    self._wait()
            finally:
                torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)
        except Exception:
            logger.exception("Failed to drain aborted MORI SDMA operation")


class SdmaAllGather(_SdmaOp):
    def _post(self, target: torch.Tensor, count: int) -> None:
        if self.collective is self.state.cco_ag:
            self.collective.op.post_sdma(self.input, stream=self.stream)
        else:
            super()._post(target, count)

    def _wait(self) -> None:
        if self.collective is self.state.cco_ag:
            self.collective.op.wait_and_copy(self.output, stream=self.stream)
        else:
            super()._wait()


@dataclass
class SdmaOneHopAllGather:
    state: _SdmaState
    collective: _Collective
    stream: torch.cuda.Stream
    ready: Optional[torch.cuda.Event] = None

    def finish(self) -> torch.cuda.Event:
        """Record when the already-enqueued gather has finished on the side stream."""
        if self.collective.pending is not self or self.ready is not None:
            raise RuntimeError("One-hop MORI SDMA gather is not awaiting finish")
        self.ready = self.stream.record_event()
        return self.ready

    def _release_credit(self, stream: torch.cuda.Stream) -> None:
        try:
            self.collective.op.release_credit(stream)
        except BaseException:
            self.state.tainted = True
            raise
        finally:
            self.collective.pending = None

    def release_credit(self, stream: torch.cuda.Stream) -> None:
        """Enqueue after the last read of the gathered view on the compute stream."""
        if self.collective.pending is not self or self.ready is None:
            raise RuntimeError("One-hop MORI SDMA gather is not ready to release")
        self._release_credit(stream)

    def abort(self) -> None:
        """Join the side stream and return credit for a gather not yet released."""
        if self.collective.pending is not self:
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
    if (
        tp_group.world_size != _MAX_TP_SIZE
        or not _eligible(input, input, tp_group, stream)
        or not _cco_shard_supported(input.nbytes)
        or input.data_ptr() % 16
    ):
        return None, None
    state = _get_state(tp_group, stream)
    if state is None or state.cco_ag_1hop is None:
        return None, None
    collective = state.cco_ag_1hop
    stream.wait_stream(torch.cuda.current_stream(input.device))
    handle = SdmaOneHopAllGather(state, collective, stream)
    collective.pending = handle
    try:
        output = collective.op.post_sdma(input, stream=stream)
    except BaseException:
        # A throwing post may have launched part of the protocol.
        state.tainted = True
        collective.pending = None
        raise
    return handle, output


@dataclass
class SdmaReduceScatter(_SdmaOp):
    recv_buf: Optional[torch.Tensor] = None

    def _post(self, target: torch.Tensor, count: int) -> None:
        if self.recv_buf is None:
            self.collective.op.post_sdma(self.input, stream=self.stream)
        else:
            super()._post(target, count)

    def _wait(self) -> None:
        if self.recv_buf is None:
            # CCO consumes the input retained by post_sdma, and releases credit
            # even when abort() calls this to drain a posted chunk.
            self.collective.op.wait_and_reduce(self.output, stream=self.stream)
        else:
            super()._wait()

    def _consume(self) -> None:
        if self.recv_buf is not None:
            self.output.record_stream(self.stream)
            self.output.copy_(
                self.recv_buf.sum(dim=0, dtype=torch.float32).to(self.output.dtype)
            )


def try_start_sdma_all_gather(
    output: torch.Tensor, input: torch.Tensor, tp_group, stream: torch.cuda.Stream
) -> Optional[SdmaAllGather]:
    if not _eligible(output, input, tp_group, stream, allow_1hop_borrow=True):
        return None
    if output.shape[0] != input.shape[0] * tp_group.world_size:
        return None
    if input.nbytes % 4 or output.nbytes > _TRANSIT_BYTES:
        return None
    state = _get_state(tp_group, stream)
    if state is None:
        return None

    if state.cco_ag is not None:
        shard_bytes = input.nbytes
        # Validate the output before posting: a rejected copy would strand peers.
        in_ptr, out_ptr = input.data_ptr(), output.data_ptr()
        local = out_ptr + tp_group.rank_in_group * shard_bytes
        if (
            not _cco_shard_supported(shard_bytes)
            or in_ptr % 16
            or out_ptr % 16
            or (
                in_ptr != local
                and in_ptr < out_ptr + output.nbytes
                and out_ptr < in_ptr + shard_bytes
            )
        ):
            return None
        stream.wait_stream(torch.cuda.current_stream(input.device))
        handle = SdmaAllGather(state, state.cco_ag, stream, input, output)
        handle._start(output, 0)
        return handle

    if state.ag is None:
        return None
    stream.wait_stream(torch.cuda.current_stream(input.device))
    handle = SdmaAllGather(state, state.ag, stream, input, output)
    # AllgatherSdma converts tensor elements to U32 words internally.
    # Do not switch backends once a launch may have reached any peer.
    handle._start(output, input.numel())
    return handle


def try_start_sdma_reduce_scatter(
    output: torch.Tensor, input: torch.Tensor, tp_group, stream: torch.cuda.Stream
) -> Optional[SdmaReduceScatter]:
    if not _eligible(output, input, tp_group, stream):
        return None
    size = tp_group.world_size
    if input.shape[0] != output.shape[0] * size:
        return None
    # TP8 with 32 MiB/shard also fits the 256 MiB total input ceiling.
    if output.nbytes % 4 or input.nbytes > _TRANSIT_BYTES:
        return None
    state = _get_state(tp_group, stream)
    if state is None:
        return None

    if state.cco_rs is not None:
        shard_bytes = output.nbytes
        # Validate both sides before posting: a rejected consume would strand peers.
        in_ptr, out_ptr = input.data_ptr(), output.data_ptr()
        local_input_ptr = in_ptr + tp_group.rank_in_group * shard_bytes
        if (
            not _cco_shard_supported(shard_bytes)
            or in_ptr % 16
            or out_ptr % 16
            or 0 < abs(out_ptr - local_input_ptr) < shard_bytes
        ):
            return None
        stream.wait_stream(torch.cuda.current_stream(input.device))
        handle = SdmaReduceScatter(state, state.cco_rs, stream, input, output)
        handle._start(output, 0)
        return handle

    if state.a2a is None:
        return None
    stream.wait_stream(torch.cuda.current_stream(input.device))
    shape = (size, *output.shape)
    with torch.cuda.stream(stream):
        if (
            state.recv_buf is None
            or state.recv_buf.shape != shape
            or state.recv_buf.dtype != input.dtype
        ):
            # Scratch allocation and reuse are ordered on this one side stream.
            state.recv_buf = input.new_empty(shape)
    handle = SdmaReduceScatter(state, state.a2a, stream, input, output, state.recv_buf)
    # All2allSdma takes U32 words per destination PE, not tensor elements.
    handle._start(state.recv_buf, output.nbytes // 4)
    return handle


def _cco_shard_supported(nbytes: int) -> bool:
    return 0 < nbytes <= _CCO_MAX_SHARD_BYTES and nbytes % 16 == 0


@dataclass(frozen=True)
class RowChunk:
    index: int
    lo: int
    hi: int
    width: int


@dataclass(frozen=True)
class RowChunkPlan:
    total_rows: int
    shard_rows: int
    world_size: int
    chunks: tuple[RowChunk, ...]


def make_row_chunk_plan(
    total_rows: int, world_size: int, num_chunks: int
) -> RowChunkPlan:
    """Split each rank's equally padded shard into the same balanced intervals."""
    if total_rows < 0 or world_size < 1 or num_chunks < 1:
        raise ValueError(
            "expected nonnegative rows, positive world size and chunk count"
        )
    shard_rows = (total_rows + world_size - 1) // world_size
    base, extra = divmod(shard_rows, num_chunks)
    chunks = []
    lo = 0
    for i in range(num_chunks):
        width = base + (i < extra)
        chunks.append(RowChunk(i, lo, lo + width, width))
        lo += width
    return RowChunkPlan(total_rows, shard_rows, world_size, tuple(chunks))


def _chunk_rows(chunk: RowChunk, plan: RowChunkPlan, rows: int):
    for rank in range(plan.world_size):
        start = rank * plan.shard_rows + chunk.lo
        valid = max(0, min(chunk.width, rows - start))
        yield rank * chunk.width, start, valid


def pack_row_chunk(
    x: torch.Tensor,
    chunk: RowChunk,
    plan: RowChunkPlan,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pack one interval from every rank's shard, zeroing padded rows."""
    shape = (plan.world_size * chunk.width, *x.shape[1:])
    if x.shape[0] < plan.total_rows:
        raise ValueError("input is shorter than the row chunk plan")
    if out is None:
        out = x.new_empty(shape)
    elif (
        out.shape != shape
        or out.device != x.device
        or out.dtype != x.dtype
        or not out.is_contiguous()
    ):
        raise ValueError("incompatible row chunk output buffer")
    if chunk.width == 0:
        return out
    full, tail = divmod(plan.total_rows, plan.shard_rows)
    rows = out.unflatten(0, (plan.world_size, chunk.width))
    if full:
        # Copy all complete shards with one strided copy, not one launch per rank.
        full_shards = x[: full * plan.shard_rows].unflatten(0, (full, plan.shard_rows))
        rows[:full].copy_(full_shards[:, chunk.lo : chunk.hi])
    if full < plan.world_size:
        rows[full:].zero_()
        if chunk.lo < tail:
            start = full * plan.shard_rows + chunk.lo
            valid = min(chunk.width, tail - chunk.lo)
            rows[full, :valid].copy_(x[start : start + valid])
    return out


def scatter_row_chunk(
    gathered: torch.Tensor, dst: torch.Tensor, chunk: RowChunk, plan: RowChunkPlan
) -> None:
    """Place one rank-major chunk back onto global (optionally padded) rows."""
    if dst.shape[0] not in (plan.total_rows, plan.world_size * plan.shard_rows):
        raise ValueError("destination must hold the real or padded rows")
    if gathered.shape != (plan.world_size * chunk.width, *dst.shape[1:]):
        raise ValueError("incompatible gathered row chunk shape")
    for packed, start, valid in _chunk_rows(chunk, plan, dst.shape[0]):
        if valid:
            dst[start : start + valid].copy_(gathered[packed : packed + valid])


def _chunked_preflight(local, plan, group, side_stream, *, kind):
    # As with ordinary TP dispatch, callers must supply rank-uniform plans,
    # metadata and execution modes, with eligible local buffers on every rank.
    # Backend availability was agreed at setup; do not rendezvous here.
    if (
        not sdma_overlap_enabled()
        or group.cpu_group is None
        or group.world_size <= 1
        or torch.version.hip is None
        or not torch.cuda.is_available()
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    state = _state if _owner is group else None
    if state is None:
        return None
    if state.tainted or state.has_pending():
        raise RuntimeError("MORI SDMA state is tainted or already pending")
    cco = kind == "rs" and state.cco_rs is not None
    if (
        (not cco and (state.a2a if kind == "rs" else state.ag) is None)
        or (state.stream is not None and state.stream != side_stream)
        or torch.are_deterministic_algorithms_enabled()
        or not _eligible(local, local, group, side_stream)
        or plan.world_size != group.world_size
        or local.shape[0] != plan.shard_rows
        or len(plan.chunks) < 2
    ):
        return None
    row_bytes = math.prod(local.shape[1:]) * local.element_size()
    if cco:
        chunks_fit = local.data_ptr() % 16 == 0 and all(
            _cco_shard_supported(chunk.width * row_bytes)
            and (chunk.lo * row_bytes) % 16 == 0
            for chunk in plan.chunks
        )
    else:
        chunks_fit = all(
            chunk.width > 0
            and (chunk.width * row_bytes) % 4 == 0
            and (chunk.lo * row_bytes) % 4 == 0
            and chunk.width * row_bytes * plan.world_size <= _TRANSIT_BYTES
            for chunk in plan.chunks
        )
    return state if chunks_fit else None


def try_chunked_sdma_reduce_scatter(
    out_local: torch.Tensor,
    *,
    plan: RowChunkPlan,
    group,
    side_stream: Optional[torch.cuda.Stream],
    produce: Callable[[RowChunk], torch.Tensor],
) -> bool:
    """Pipeline compute-stream partials with eager, pre-initialized MORI SDMA.

    ``produce`` returns a contiguous rank-major partial matching out_local's
    dtype, device and trailing shape (16-byte-aligned for CCO). It must not
    overwrite the preceding chunk's send storage while that transfer is in flight.
    Once callbacks begin, a failure is fatal rather than a signal to switch
    collectives.
    """
    state = _chunked_preflight(out_local, plan, group, side_stream, kind="rs")
    if state is None:
        return False
    needs_barrier = state.cco_rs is None
    handle = None
    # CCO doesn't record the side stream: keep sends until the allocation
    # stream is ordered after all side-stream reads.
    keep_alive = []
    completed = False
    try:
        for chunk in plan.chunks:
            keep_alive.append(produce(chunk))
            if handle is not None:
                handle.finish()
                if needs_barrier:
                    dist.barrier(group=group.cpu_group)
            handle = try_start_sdma_reduce_scatter(
                out_local[chunk.lo : chunk.hi], keep_alive[-1], group, side_stream
            )
            if handle is None:
                raise RuntimeError(
                    "MORI SDMA rejected an eligible reduce-scatter chunk"
                )
        handle.finish()
        torch.cuda.current_stream(out_local.device).wait_stream(side_stream)
        keep_alive.clear()
        # Also protect legacy transit reuse by callers of the split-phase API.
        if needs_barrier:
            dist.barrier(group=group.cpu_group)
        completed = True
    finally:
        if not completed:
            state.tainted = True
            if handle is not None and handle.collective.pending is handle:
                handle.abort()
            elif keep_alive:
                # A failed start or finish can enqueue work without leaving a
                # pending handle for abort() to drain.
                torch.cuda.current_stream(out_local.device).wait_stream(side_stream)
            keep_alive.clear()
    return True


def try_chunked_sdma_all_gather(
    local_padded: torch.Tensor,
    *,
    plan: RowChunkPlan,
    group,
    side_stream: Optional[torch.cuda.Stream],
    consume: Callable[[RowChunk, torch.Tensor], None],
) -> bool:
    """Pipeline legacy MORI gathers with compute-stream consumers.

    The consumer borrows each rank-major chunk until its compute-stream work
    retires; it must not retain the gather buffer for later use.
    """
    state = _chunked_preflight(local_padded, plan, group, side_stream, kind="ag")
    if state is None:
        return False
    handle = None
    completed = False
    try:
        shape = (
            plan.world_size * max(c.width for c in plan.chunks),
            *local_padded.shape[1:],
        )
        buffers = (local_padded.new_empty(shape), local_padded.new_empty(shape))
        current = torch.cuda.current_stream(local_padded.device)

        def start(chunk):
            gathered = buffers[chunk.index % 2][: plan.world_size * chunk.width]
            h = try_start_sdma_all_gather(
                gathered,
                local_padded[chunk.lo : chunk.hi].contiguous(),
                group,
                side_stream,
            )
            if h is None:
                raise RuntimeError("MORI SDMA rejected an eligible all-gather chunk")
            return h, gathered

        chunks = plan.chunks
        handle, gathered = start(chunks[0])
        for i, chunk in enumerate(chunks):
            # Legacy MORI wait_async synchronizes the transit copy-out
            # before the rendezvous lets any peer PUT into transit again.
            handle.finish()
            current.wait_stream(side_stream)
            if i + 1 < len(chunks):
                dist.barrier(group=group.cpu_group)
                # Start waits on current (including any prior read of this slot).
                handle, next_gathered = start(chunks[i + 1])
            consume(chunk, gathered)
            if i + 1 < len(chunks):
                gathered = next_gathered
        dist.barrier(group=group.cpu_group)
        completed = True
    finally:
        if not completed:
            state.tainted = True
            if handle is not None:
                handle.abort()
    return True
