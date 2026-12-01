"""Row-chunked pipelines over the split-phase SDMA overlap collectives.

A plan splits every rank's equally padded shard into the same row intervals,
so a producer on the compute stream can overlap the previous interval's
collective on the side stream. Only the overlap adapter's start/finish surface
is used here; nothing depends on the transport behind it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from sglang.srt.distributed.device_communicators.mori_sdma_overlap import (
    sdma_reduce_scatter_ready,
    taint_sdma_overlap,
    try_start_sdma_reduce_scatter,
)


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


def _chunked_ready(out_local, plan, group, side_stream) -> bool:
    # As with ordinary TP dispatch, callers must supply rank-uniform plans,
    # metadata and execution modes, with eligible local buffers on every rank.
    # Backend availability was agreed at setup; do not rendezvous here.
    return (
        not torch.compiler.is_compiling()
        and not torch.are_deterministic_algorithms_enabled()
        and plan.world_size == group.world_size
        and out_local.shape[0] == plan.shard_rows
        and len(plan.chunks) >= 2
        # Each interval must itself be an eligible shard.
        and all(
            sdma_reduce_scatter_ready(out_local[c.lo : c.hi], group, side_stream)
            for c in plan.chunks
        )
    )


def try_chunked_sdma_reduce_scatter(
    out_local: torch.Tensor,
    *,
    plan: RowChunkPlan,
    group,
    side_stream: Optional[torch.cuda.Stream],
    produce: Callable[[RowChunk], torch.Tensor],
) -> bool:
    """Pipeline compute-stream partials with eager, pre-initialized SDMA.

    ``produce`` returns a contiguous, 16-byte-aligned rank-major partial
    matching out_local's dtype, device and trailing shape. It must not overwrite
    the preceding chunk's send storage while that transfer is in flight. Once
    callbacks begin, a failure is fatal rather than a signal to switch
    collectives.
    """
    if not _chunked_ready(out_local, plan, group, side_stream):
        return False
    handle = None
    # The collectives do not record the side stream: keep sends until the
    # allocation stream is ordered after all side-stream reads.
    keep_alive = []
    completed = False
    try:
        for chunk in plan.chunks:
            keep_alive.append(produce(chunk))
            if handle is not None:
                handle.finish()
            handle = try_start_sdma_reduce_scatter(
                out_local[chunk.lo : chunk.hi], keep_alive[-1], group, side_stream
            )
            if handle is None:
                raise RuntimeError("SDMA rejected an eligible reduce-scatter chunk")
        handle.finish()
        torch.cuda.current_stream(out_local.device).wait_stream(side_stream)
        completed = True
    finally:
        if not completed:
            taint_sdma_overlap(group)
            if handle is not None:
                handle.abort()
            if keep_alive:
                # A failed start or finish can enqueue work without leaving a
                # pending handle for abort() to drain.
                torch.cuda.current_stream(out_local.device).wait_stream(side_stream)
        keep_alive.clear()
    return True
