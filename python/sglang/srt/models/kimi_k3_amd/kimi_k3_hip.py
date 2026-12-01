"""gfx950 glue of kimi_k3: the branches the model takes under ``_is_gfx95``. Its dense BF16
GEMMs that bypass UnquantizedLinearMethod go through AITER's tuned table (or hipBLASLt
where it is faster) and AITER's tuned FlyDSL kernel into caller storage; the gfx950 MoE
layer lives in ``moe``."""

from typing import Optional

import torch

from sglang.srt.distributed.device_communicators.row_chunk_sdma import (
    make_row_chunk_plan,
    pack_row_chunk,
    try_chunked_sdma_reduce_scatter,
)
from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual.attn_bank import _bank_rows
from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import (
    gather_row_shards,
    read_reduced_rows_and_ffn_input,
)
from sglang.srt.layers.layer_boundary.residual.batch import stream_of
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear, RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.unquant_hip import (
    a16w16_into,
    a16w16_tgemm,
    a16w16_tuned,
)
from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream
from sglang.srt.runtime_context import get_forward, get_parallel


def k3_bf16_gemm_hip(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """_k3_bf16_gemm's ROCm routing: the shapes AITER's bf16 table tunes (and
    hipBLASLt does not run faster) through AITER, and an out= GEMM through AITER's
    tuned FlyDSL kernel; None leaves the GEMM to torch (hipBLASLt)."""
    if out is None:
        return a16w16_tgemm(x, weight)
    return out if a16w16_into(x, weight, out) else None


def kda_f_b_gemm_hip(f_a: torch.Tensor, f_b_weight: torch.Tensor) -> torch.Tensor:
    """KDA's f_b GEMM on f_a, a row slice of the fused in-proj output: AITER's tuned
    kernel reads it in place, fastest at M=8..128 on MI350X."""
    forget_gate = a16w16_tuned(f_a, f_b_weight)
    if forget_gate is None:
        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

        forget_gate = kimi_k3_tiny_gemm(f_a, f_b_weight)
    return forget_gate


def mono_output_gate_hip(pre: dict, alt: Optional[torch.cuda.Stream]) -> torch.Tensor:
    """g_proj(x) from a monokernel plugin's projection front (``_mono_pre``),
    once the gate stream the layer left pending has finished."""
    if alt is not None:
        torch.cuda.current_stream().wait_stream(alt)
    return pre["gate"]


def aggregate_stream_hip(
    bank: AttnResidual,
    hidden_states: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
) -> torch.Tensor:
    """aggregate_stream of ``bank``'s stream on every row. Off a stream the row-sharded
    MoE tail left on this rank's rows, it aggregates those bank rows and gathers the
    mixture, keeping the bank sharded."""
    rows = _bank_rows(bank, hidden_states)
    mixed = aggregate_stream(
        hidden_states,
        bank.block_residual if rows is None else bank.block_residual[rows],
        nvb,
        score_proj,
        score_norm,
    )
    if rows is None:
        return mixed
    # the draft reads every row
    return gather_row_shards(mixed, bank.block_residual.shape[0])


def gather_stream_rows_hip(
    bank: AttnResidual, hidden_states: torch.Tensor
) -> torch.Tensor:
    """``hidden_states`` on every row. Off a stream the row-sharded MoE tail left on
    this rank's (possibly short or empty) rows, it gathers every rank's rows."""
    if _bank_rows(bank, hidden_states) is None:
        return hidden_states
    return gather_row_shards(hidden_states, bank.block_residual.shape[0])


# 8x MI355X (9b64b2), C=2: 0.849 vs 0.928 ms at T=16384, but packing
# outweighs overlap at T=8192 (0.551 vs 0.509 ms, chunked vs unchunked).
_MIN_CHUNKED_OPROJ_TOKENS = 12288


def run_chunked_o_proj_hip(
    layer, hidden_states, positions, forward_batch, zero_allocator, num_chunks
):
    """Try the K3 row-sharded bank edge, preserving the original o_proj on decline.

    A successful projection returns an already-reduced shard and a continuation
    that consumes the bank edge at the normal FFN preparation point. A failed
    preflight leaves the ordinary attention result and no continuation.
    """
    num_tokens = hidden_states.shape[0]
    if num_tokens < _MIN_CHUNKED_OPROJ_TOKENS:
        return None

    parallel = get_parallel()
    group = parallel.tp_group
    o_proj = layer.self_attn.o_proj
    if (
        group is not parallel.attn_tp_group
        or group.world_size <= 1
        or get_forward().sp_active
        or parallel.attn_dp_enabled
        or not layer._row_shards(num_tokens)
        or type(o_proj) is not RowParallelLinear
        or type(o_proj.quant_method) is not UnquantizedLinearMethod
        or o_proj.tp_group is not group
        or o_proj.bias is not None
        or not o_proj.input_is_parallel
        or o_proj.reduce_results
        or o_proj.use_decode_attn_tp
    ):
        return None
    side_stream = _eager_side_stream()
    if side_stream is None or (
        torch.cuda.get_device_properties(group.device).gcnArchName.split(":")[0]
        != "gfx950"
    ):
        return None
    # Only replace the ordinary, direct ATTN_TP-sum + plain bank-read edge.
    # In particular there must be no boundary row transport or residual move.
    ffn = layer.ffn_boundary
    variant = ffn.plan.variant_for(forward_batch)
    edge = ffn.plan.edges[variant].incoming
    entry = ffn.plan.paths[variant].entry
    attn = layer.attn_boundary
    produced = attn.plan.path_for(forward_batch).output
    if (
        not attn.plan.finishes_directly
        or attn.declaration.row_transport is not None
        or ffn.declaration.row_transport is not None
        or not produced.always_partial
        or produced.sum_impl is not None
        or not produced.update.is_plain_add
        or produced.transform is not None
        or entry.declared_sum is not SumGroup.ATTN_TP
        or entry.input_move is not None
        or edge.produced.layout != edge.need.layout
        or edge.residual != edge.residual_to
        or edge.residual_to != edge.produced.layout
        or edge.residual_joins_sum
        or edge.need.gathered_by_compute
    ):
        return None
    state = edge.need.read.state
    plan = make_row_chunk_plan(num_tokens, group.world_size, num_chunks)
    reduced = None

    def project(x):
        nonlocal reduced
        if reduced is not None:
            raise RuntimeError("chunked attention reached o_proj more than once")
        # TP ranks must agree on the o_proj input metadata to take this path.
        eligible = (
            isinstance(x, torch.Tensor)
            and x.shape == (num_tokens, o_proj.input_size_per_partition)
            and x.dtype == o_proj.weight.dtype
            and x.device == group.device
        )
        out = hidden_states.new_empty(
            (plan.shard_rows, o_proj.output_size), dtype=o_proj.weight.dtype
        )
        if try_chunked_sdma_reduce_scatter(
            out,
            plan=plan,
            group=group,
            side_stream=side_stream if eligible else None,
            produce=lambda chunk: o_proj.quant_method.apply(
                o_proj, pack_row_chunk(x, chunk, plan)
            ).contiguous(),
        ):
            reduced = out
        return reduced

    result = layer._attend(
        hidden_states, positions, forward_batch, zero_allocator, chunked_o_proj=project
    )
    if reduced is None:
        return result, None
    if result is not reduced:
        raise RuntimeError("attention did not return the chunked projection shard")

    def read_ffn():
        stream = stream_of(forward_batch)
        if stream.pending is not None or stream.transport is not None:
            raise RuntimeError("chunked attention requires a prepared residual stream")
        normed, written = read_reduced_rows_and_ffn_input(
            state, reduced, stream.residual, num_tokens, ffn.norm
        )
        stream.write(written)
        return normed

    return result, read_ffn
