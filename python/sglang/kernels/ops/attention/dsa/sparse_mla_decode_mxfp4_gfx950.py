"""Sparse MLA decode on gfx950 over native MXFP4 KV, one query per row (a DCP rank's partial).

Same contract as `triton_sparse_mla_decode_splitk` with `return_lse=True` and `topk_length`;
Q's NoPE is quantized to MXFP8 in registers for the kernel's scaled-MFMA QK dot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import (
    _merge_kernel,
    num_splits_for,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

D_V, D_ROPE, ROW_BYTES = 512, 64, 400


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sparse_mla_decode_mxfp4_gfx950",
        cuda_files=["attention/sparse_mla_decode_mxfp4_gfx950.cuh"],
        cuda_wrappers=[("run_fused_q", "SparseMlaDecodeMxfp4Gfx950Kernel::run_fused_q")],
        # aiter's opus headers
        extra_dependencies=["aiter"],
    )


def _has_aligned_q_layout(q: torch.Tensor) -> bool:
    # load_q8 issues a vector load from any row/head of a BF16 tensor.
    return (
        q.stride(-1) == 1
        and q.data_ptr() % 16 == 0
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
    )


def supports_sparse_mla_decode_mxfp4_gfx950(
    q_nope: torch.Tensor, q_rope: torch.Tensor, kv: torch.Tensor, d_v: int
) -> bool:
    if kv.ndim != 3:
        return False
    rows, stride = kv.size(0), kv.stride(0)
    span = 0 if rows == 0 else (rows - 1) * stride + ROW_BYTES
    if (
        d_v != D_V
        or q_nope.ndim != 3
        or q_nope.shape[-1] != D_V
        or q_nope.dtype != torch.bfloat16
        or not 0 < q_nope.shape[1] <= 128
        or q_nope.shape[1] % 16 != 0
        or not _has_aligned_q_layout(q_nope)
        or q_rope.shape != (*q_nope.shape[:2], D_ROPE)
        or q_rope.dtype != torch.bfloat16
        or q_rope.device != q_nope.device
        or not _has_aligned_q_layout(q_rope)
        or kv.shape[1:] != (1, ROW_BYTES)
        or kv.dtype != torch.uint8
        or kv.device != q_nope.device
        or kv.stride(-1) != 1
        or not ROW_BYTES <= stride <= 0xFFFFFFFF
        or stride % 16 != 0
        or kv.data_ptr() % 16 != 0
        or span > 0xFFFFFFFF
        or not torch.version.hip
        or q_nope.device.type != "cuda"
    ):
        return False
    return torch.cuda.get_device_properties(q_nope.device).gcnArchName.split(":")[0] == "gfx950"


def sparse_mla_decode_mxfp4_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor,
    expected_topk: Optional[int] = None,
    num_splits: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode BF16 Q [R,H,512] / RoPE [R,H,64] over uint8 KV [N,1,400].

    Q bases and row/head strides are 16-byte aligned, with unit last strides.
    KV base and row stride are 16-byte aligned, with stride >=400. The writer
    guarantees finite RoPE and E8M0 exponents in [-30,30]. `indices` [R,1,topk] must have a prefix of
    valid local slots, counted by contiguous int32 `topk_length` [R]. The
    suffix is ignored. Returns ([1,R,H,512] BF16, [R,H] natural-log FP32 LSE).
    Empty rows return zero output and -inf LSE.
    """
    if not supports_sparse_mla_decode_mxfp4_gfx950(q_nope, q_rope, kv, D_V):
        raise ValueError("Native MXFP4 decode requires gfx950 and supported Q/KV layouts")
    R, H, _ = q_nope.shape
    device = q_nope.device
    if (
        indices.ndim != 3
        or indices.shape[:2] != (R, 1)
        or indices.dtype != torch.int32
        or indices.device != device
        or not indices.is_contiguous()
        or topk_length.ndim != 1
        or topk_length.numel() < R
        or topk_length.dtype != torch.int32
        or topk_length.device != device
        or not topk_length.is_contiguous()
    ):
        raise ValueError("Expected contiguous int32 indices [R,1,topk] and lengths [>=R]")
    idx = indices.squeeze(1)
    topk = idx.shape[1]
    if num_splits is None:
        num_splits = num_splits_for(R, min(expected_topk or topk, topk))
    S = num_splits
    if S < 1 or S & (S - 1):
        raise ValueError("num_splits must be a positive power of two")

    out = torch.empty(R, H, D_V, device=device, dtype=torch.bfloat16)
    lse = torch.empty(R, H, device=device, dtype=torch.float32)
    if R == 0:
        return out.unsqueeze(0), lse
    if topk == 0 or kv.shape[0] == 0:
        return out.zero_().unsqueeze(0), lse.fill_(-float("inf"))

    o_acc, lse_acc = out, lse
    if S > 1:
        o_acc = torch.empty(R * S, H, D_V, device=device, dtype=torch.float32)
        lse_acc = torch.empty(R * S, H, device=device, dtype=torch.float32)
    _jit_module().run_fused_q(
        q_nope, q_rope, kv.squeeze(1), idx, topk_length, o_acc, lse_acc, float(sm_scale), S
    )
    if S > 1:
        _merge_kernel[(R * H,)](o_acc, lse_acc, out, lse, H, S=S)
    return out.unsqueeze(0), lse
