# SPDX-License-Identifier: Apache-2.0
"""Launch policy for the native Kimi-K3.1 packed latent KV cache."""


def validate_mxfp4_args(cfg, *, is_hip: bool, final: bool = False) -> None:
    if cfg.speculative_draft_kv_cache_dtype == "mxfp4":
        raise ValueError("MXFP4 KV cache does not support speculative draft pools.")
    if cfg.kv_cache_dtype != "mxfp4":
        return
    if not is_hip or (cfg.device != "cuda" and (final or cfg.device is not None)):
        raise ValueError("--kv-cache-dtype mxfp4 requires ROCm on --device cuda.")
    if (cfg.attn_cp_size or 1) != 1 or cfg.enable_prefill_cp:
        raise ValueError(
            "MXFP4 KV cache requires --attn-cp-size 1 and no --enable-prefill-cp."
        )
    # alloc_extend_kernel uses tl.arange(0, page_size * dcp_size).
    if cfg.dcp_size < 1 or cfg.dcp_size & (cfg.dcp_size - 1):
        raise ValueError("MXFP4 KV cache requires a positive power-of-two --dcp-size.")
    if cfg.dcp_size > 1:
        from sglang.srt.runtime_context import get_platform

        if cfg.attn_dp_size < 1 or cfg.tp_size % (cfg.dcp_size * cfg.attn_dp_size):
            raise ValueError("MXFP4 --dcp-size must divide the attention TP width.")
        if not get_platform().is_gfx95:
            raise ValueError("MXFP4 with --dcp-size greater than 1 requires gfx95.")

    dflash = cfg.speculative_algorithm == "DFLASH"
    unsupported = {
        "--enable-hisparse": cfg.enable_hisparse,
        "--hicache-storage-backend": cfg.hicache_storage_backend is not None,
        "--enable-lmcache": cfg.enable_lmcache,
        "--enable-flexkv": cfg.enable_flexkv,
        "--enable-unified-memory": cfg.enable_unified_memory,
        "--enable-page-major-kv-layout": cfg.enable_page_major_kv_layout,
        "--enable-unified-cache-external-linker": cfg.enable_unified_cache_external_linker,
        "--enable-linker-mla-dedup": cfg.enable_linker_mla_dedup,
        "--enable-kv-cache-sharding": cfg.enable_kv_cache_sharding,
        "--disaggregation-mode": cfg.disaggregation_mode != "null",
        "--enable-pd-role-switch": cfg.enable_pd_role_switch,
        "--speculative-algorithm": cfg.speculative_algorithm not in (None, "DFLASH", "DSPARK"),
        "--prefill-only-disable-kv-cache": cfg.prefill_only_disable_kv_cache,
        "--enable-dsa-fp4-indexer": cfg.enable_dsa_fp4_indexer,
    }
    rejected = [flag for flag, enabled in unsupported.items() if enabled]
    if rejected:
        raise ValueError("MXFP4 KV cache does not support " + ", ".join(rejected) + ".")
    if cfg.page_size not in (1, 64) and (final or cfg.page_size is not None):
        raise ValueError("MXFP4 KV cache requires --page-size 1 or 64.")
    page64 = cfg.page_size == 64
    if page64:
        from sglang.srt.layers.attention.dsa.utils import (
            aiter_can_use_preshuffle_paged_mqa,
        )

        if not aiter_can_use_preshuffle_paged_mqa():
            raise ValueError("MXFP4 page 64 requires AITER preshuffle.")
        if cfg.dsa_paged_mqa_logits_backend not in ("auto", "aiter"):
            raise ValueError(
                "MXFP4 page 64 requires --dsa-paged-mqa-logits-backend auto or aiter."
            )
    if final and cfg.enable_hierarchical_cache:
        io_layout = (cfg.hicache_io_backend, cfg.hicache_mem_layout)
        if io_layout != ("direct", "page_first_direct") and not (
            page64 and io_layout == ("kernel", "page_first")
        ):
            raise ValueError(
                "MXFP4 HiCache requires --hicache-io-backend direct with "
                "--hicache-mem-layout page_first_direct, or kernel with page_first "
                "at page size 64."
            )
    for field in (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
    ):
        backend = getattr(cfg, field)
        if backend is not None and backend != "dsa":
            raise ValueError(
                f"MXFP4 KV cache requires the DSA attention backend, got {backend}."
            )
    if final and (
        (cfg.prefill_attention_backend or cfg.attention_backend) != "dsa"
        or (cfg.decode_attention_backend or cfg.attention_backend) != "dsa"
    ):
        raise ValueError(
            "MXFP4 KV cache requires resolved DSA prefill and decode attention."
        )
    for field in ("dsa_prefill_backend", "dsa_decode_backend"):
        backend = getattr(cfg, field)
        if backend != "triton" and (final or backend is not None):
            raise ValueError(
                f"MXFP4 KV cache requires --{field.replace('_', '-')} triton."
            )
    if dflash:
        _validate_mxfp4_dflash(cfg, final=final)


def _validate_mxfp4_dflash(cfg, *, final: bool) -> None:
    if not cfg.speculative_draft_model_path:
        raise ValueError("MXFP4 DFLASH requires --speculative-draft-model-path.")
    if cfg.dcp_size > 1:
        draft_backend = cfg.speculative_draft_attention_backend
        if draft_backend != "triton" and (final or draft_backend is not None):
            raise ValueError(
                "MXFP4 DFLASH with DCP requires --speculative-draft-attention-backend triton."
            )
        if final and not (
            cfg.speculative_num_steps == cfg.speculative_eagle_topk == 1
            and cfg.speculative_attention_mode == "decode"
        ):
            raise ValueError(
                "MXFP4 DFLASH with DCP requires one speculative step, eagle top-k 1 "
                "and decode attention for verification."
            )
    verify_backend = cfg.linear_attn_verify_backend
    if final:
        from sglang.srt.layers.attention.linear.utils import (
            resolve_linear_attn_verify_backend,
        )

        verify_backend = resolve_linear_attn_verify_backend(
            cfg.linear_attn_decode_backend or cfg.linear_attn_backend, verify_backend
        ).value
    if verify_backend not in (None, "triton"):
        raise ValueError(
            "MXFP4 DFLASH requires the Triton linear-attention verify backend."
        )
    if (
        final
        and not cfg.disable_radix_cache
        and not cfg.disable_overlap_schedule
        and cfg.mamba_radix_cache_strategy != "extra_buffer"
    ):
        raise ValueError("MXFP4 DFLASH with radix and overlap requires extra_buffer.")


def validate_mxfp4_model(model_config, *, dcp_size: int) -> None:
    hf_config = model_config.hf_config
    architecture = (getattr(hf_config, "architectures", None) or [None])[0]
    if architecture != "KimiK31ForConditionalGeneration":
        raise ValueError(
            "MXFP4 KV cache only supports KimiK31ForConditionalGeneration."
        )
    if (model_config.kv_lora_rank, model_config.qk_rope_head_dim) != (512, 64):
        raise ValueError("MXFP4 KV cache requires latent512 + RoPE64 (400-byte rows).")
    if str(model_config.dtype) != "torch.bfloat16":
        raise ValueError("MXFP4 KV cache requires BF16 model computation.")
    tc = model_config.hf_text_config
    if (
        getattr(tc, "index_head_dim", None) != 128
        or getattr(tc, "index_kpool", 1) != 1
        or getattr(tc, "index_kpool_compress", False)
    ):
        raise ValueError(
            "MXFP4 KV cache requires a dim128 FP8 indexer with uncompressed kpool1."
        )
    if dcp_size > 1 and getattr(tc, "index_topk", None) != 2048:
        raise ValueError("MXFP4 with DCP requires index_topk == 2048.")
