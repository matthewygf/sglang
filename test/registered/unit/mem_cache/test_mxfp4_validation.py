"""Launch policy for native MXFP4 device radix, page size, and HiCache L2."""

from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.mxfp4_validation import (
    validate_mxfp4_args,
    validate_mxfp4_model,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def preshuffle_available(monkeypatch):
    from sglang.srt.layers.attention.dsa import utils as dsa_utils

    monkeypatch.setattr(dsa_utils, "aiter_can_use_preshuffle_paged_mqa", lambda: True)


def kimi_model_config():
    import torch

    hf = SimpleNamespace(
        architectures=["KimiK31ForConditionalGeneration"],
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_rope_dim=0,
    )
    return SimpleNamespace(
        hf_config=hf,
        hf_text_config=hf,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )


def config(**changes):
    """A valid MXFP4 launch config. Mirrors the qualified Kimi-K3.1 launch."""
    cfg = SimpleNamespace(
        kv_cache_dtype="mxfp4",
        speculative_draft_kv_cache_dtype=None,
        model_path="/models/kimi-k31",
        device="cuda",
        tp_size=8,
        attn_dp_size=1,
        dcp_size=1,
        attn_cp_size=1,
        enable_prefill_cp=False,
        page_size=1,
        disable_radix_cache=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        hicache_storage_backend=None,
        hicache_io_backend="direct",
        hicache_mem_layout="page_first_direct",
        enable_lmcache=False,
        enable_flexkv=False,
        enable_session_radix_cache=False,
        radix_cache_backend=None,
        enable_unified_memory=False,
        enable_page_major_kv_layout=False,
        enable_unified_cache_external_linker=False,
        enable_linker_mla_dedup=False,
        enable_kv_cache_sharding=False,
        disaggregation_mode="null",
        enable_pd_role_switch=False,
        disaggregation_decode_enable_radix_cache=False,
        disaggregation_decode_enable_offload_kvcache=False,
        disaggregation_decode_retraction_backup=None,
        disaggregation_decode_host_receive_threshold=1.0,
        speculative_algorithm=None,
        speculative_draft_model_path=None,
        speculative_num_draft_tokens=None,
        speculative_num_steps=None,
        quantization_param_path=None,
        prefill_only_disable_kv_cache=False,
        attention_backend="dsa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dsa_prefill_backend="triton",
        dsa_decode_backend="triton",
        dsa_paged_mqa_logits_backend="auto",
        enable_dsa_fp4_indexer=False,
        enable_amd_monokernel=False,
    )
    for key, value in changes.items():
        assert hasattr(cfg, key), f"unknown config field {key!r}"
        setattr(cfg, key, value)
    return cfg


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("disable_radix_cache", [False, True])
def test_native_device_radix_is_admitted(disable_radix_cache, final):
    # The behaviour this change introduces: radix is no longer a launch decision.
    validate_mxfp4_args(
        config(disable_radix_cache=disable_radix_cache), is_hip=True, final=final
    )


@pytest.mark.parametrize(
    ("requested_page", "preshuffle", "model_page", "expected_page"),
    [
        (None, False, None, 1),
        (1, False, None, 1),
        (64, True, 64, 64),
        (64, False, None, None),
        (None, True, 64, 64),
        (None, False, 64, None),
    ],
    ids=[
        "default",
        "legacy",
        "opt-in",
        "preshuffle-disabled",
        "model-override",
        "model-override-without-preshuffle",
    ],
)
def test_native_page_size_resolution(
    monkeypatch, requested_page, preshuffle, model_page, expected_page
):
    from sglang.srt.arg_groups import (
        cuda_graph_hook,
        muse_spark_hook,
        pipeline,
    )
    from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
    from sglang.srt.layers.attention.dsa import utils as dsa_utils
    from sglang.srt.server_args import ServerArgs

    monkeypatch.delenv("SGLANG_AITER_KV_CACHE_LAYOUT", raising=False)
    monkeypatch.setattr(
        dsa_utils, "aiter_can_use_preshuffle_paged_mqa", lambda: preshuffle
    )
    monkeypatch.setattr(
        muse_spark_hook, "apply_muse_spark_env_defaults", lambda _: None
    )
    monkeypatch.setattr(
        cuda_graph_hook, "finalize_cuda_graph_prefill_max_context", lambda _: None
    )

    # Run the real default and final validation without fetching a checkpoint.
    def model_override(hook, args):
        if (
            hook.__name__ == "handle_model_specific_adjustments"
            and model_page is not None
        ):
            declare_resolution(args, "test.model_override", page_size=model_page)

    monkeypatch.setattr(pipeline, "run_hook", model_override)
    args = ServerArgs(
        model_path="/models/kimi-k31",
        device="cuda",
        kv_cache_dtype="mxfp4",
        page_size=requested_page,
        enable_amd_monokernel=expected_page == 64,
        boundary_reduction="rs+rsv",
        attention_backend="dsa",
        dsa_prefill_backend="triton",
        dsa_decode_backend="triton",
    )
    args._model_config = kimi_model_config()
    with override_platform(is_hip=True):
        if expected_page is None:
            with pytest.raises(ValueError, match="page 64 requires AITER preshuffle"):
                args.resolve_once()
        else:
            args.resolve_once()
            assert resolution_result(args, "page_size") == expected_page
            assert resolution_result(args, "enable_amd_monokernel") is (
                expected_page == 64
            )


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize(
    ("page_size", "io_backend", "layout"),
    [
        (1, "direct", "page_first_direct"),
        (64, "direct", "page_first_direct"),
        (64, "kernel", "page_first"),
    ],
)
def test_native_hicache_l2_is_admitted(page_size, io_backend, layout, final):
    cfg = config(
        page_size=page_size,
        enable_hierarchical_cache=True,
        hicache_io_backend=io_backend,
        hicache_mem_layout=layout,
    )
    validate_mxfp4_args(cfg, is_hip=True, final=final)


def dflash_config(*, dcp_size=1, **changes):
    cfg = config(speculative_algorithm="DFLASH", tp_size=4, dcp_size=dcp_size)
    cfg.speculative_draft_model_path = "/models/draft"
    cfg.speculative_draft_attention_backend = "triton" if dcp_size > 1 else "aiter"
    cfg.linear_attn_verify_backend = "triton"
    cfg.linear_attn_backend = "triton"
    cfg.linear_attn_decode_backend = None
    cfg.disable_overlap_schedule = False
    cfg.mamba_radix_cache_strategy = "extra_buffer"
    cfg.speculative_num_steps = cfg.speculative_eagle_topk = 1
    cfg.speculative_attention_mode = "decode"
    for field, value in changes.items():
        assert hasattr(cfg, field), f"unknown config field {field!r}"
        setattr(cfg, field, value)
    return cfg


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("dcp_size", [1, 2])
@pytest.mark.parametrize("buckets", [[1, 2], [3, 5]])
def test_dflash_admits_nonexperimental_launches(monkeypatch, final, dcp_size, buckets):
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        Phase,
        PhaseConfig,
    )

    monkeypatch.setenv("SGLANG_RAGGED_VERIFY_MODE", "compact")
    monkeypatch.setenv("SGLANG_SIMULATE_ACC_LEN", "2")
    monkeypatch.setenv("SGLANG_ENABLE_OVERLAP_PLAN_STREAM", "1")
    cfg = dflash_config(dcp_size=dcp_size, enable_hierarchical_cache=True)
    cfg.attn_dp_size = cfg.dp_size = cfg.pp_size = cfg.nnodes = 2
    cfg.speculative_draft_kv_cache_dtype = "bfloat16"
    cfg.speculative_draft_load_format = "dummy"
    cfg.speculative_dflash_block_size = cfg.speculative_num_draft_tokens = 5
    cfg.enable_linear_replayssm_spec = cfg.enable_amd_monokernel = False
    cfg.enable_strict_thinking = cfg.enable_mixed_chunk = True
    cfg.enable_int8_mamba_checkpoint = True
    cfg.mamba_ssm_dtype = "bfloat16"
    cfg.speculative_dflash_draft_kv_ring = False
    cfg.dcp_comm_backend = "ag_rs"
    cfg.max_running_requests = 1
    cfg.max_mamba_cache_size = 1
    cfg.cuda_graph_config = CudaGraphConfig(
        decode=PhaseConfig(backend=Backend.FULL, bs=buckets, max_bs=buckets[-1]),
        prefill=PhaseConfig(backend=Backend.FULL),
    )
    cfg._cuda_graph_config_locked = {(Phase.DECODE, "backend"), (Phase.DECODE, "bs")}
    if dcp_size == 1:
        cfg.speculative_num_steps = cfg.speculative_eagle_topk = 2
        cfg.speculative_attention_mode = "prefill"
    with override_platform(is_hip=True, is_gfx95=dcp_size > 1):
        validate_mxfp4_args(cfg, is_hip=True, final=final)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "speculative_draft_model_path",
            None,
            "requires --speculative-draft-model-path",
        ),
        ("linear_attn_verify_backend", "flashinfer", "Triton linear-attention verify"),
        ("mamba_radix_cache_strategy", "no_buffer", "requires extra_buffer"),
    ],
)
def test_dflash_keeps_kernel_and_radix_layout_guards(field, value, message):
    with pytest.raises(ValueError, match=message):
        validate_mxfp4_args(dflash_config(**{field: value}), is_hip=True, final=True)


def test_dflash_keeps_resolved_linear_verify_backend_guard():
    cfg = dflash_config(
        linear_attn_verify_backend=None, linear_attn_decode_backend="flashinfer"
    )
    with pytest.raises(ValueError, match="Triton linear-attention verify"):
        validate_mxfp4_args(cfg, is_hip=True, final=True)


@pytest.mark.parametrize(
    "disabled", ["disable_radix_cache", "disable_overlap_schedule"]
)
def test_dflash_extra_buffer_guard_requires_both_radix_and_overlap(disabled):
    cfg = dflash_config(mamba_radix_cache_strategy="no_buffer", **{disabled: True})
    validate_mxfp4_args(cfg, is_hip=True, final=True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "speculative_draft_attention_backend",
            "aiter",
            "draft-attention-backend triton",
        ),
        ("speculative_num_steps", 2, "one speculative step"),
        ("speculative_eagle_topk", 2, "eagle top-k 1"),
        ("speculative_attention_mode", "prefill", "decode attention"),
    ],
)
def test_dflash_dcp_keeps_verify_layout_guards(field, value, message):
    with override_platform(is_hip=True, is_gfx95=True):
        with pytest.raises(ValueError, match=message):
            validate_mxfp4_args(
                dflash_config(dcp_size=2, **{field: value}), is_hip=True, final=True
            )


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("page_size", [1, 64])
def test_native_fp4_indexer_is_rejected(page_size, final):
    cfg = config(page_size=page_size, enable_dsa_fp4_indexer=True)
    with pytest.raises(ValueError, match="does not support --enable-dsa-fp4-indexer"):
        validate_mxfp4_args(cfg, is_hip=True, final=final)


@pytest.mark.parametrize("final", [False, True])
def test_native_hicache_l3_is_rejected(final):
    cfg = config(enable_hierarchical_cache=True, hicache_storage_backend="file")
    with pytest.raises(ValueError, match="does not support --hicache-storage-backend"):
        validate_mxfp4_args(cfg, is_hip=True, final=final)


@pytest.mark.parametrize(
    ("page_size", "io_backend", "layout"),
    [(1, "kernel", "page_first"), (64, "kernel", "layer_first")],
)
def test_native_hicache_rejects_unsupported_resolved_io(page_size, io_backend, layout):
    cfg = config(
        page_size=page_size,
        enable_hierarchical_cache=True,
        hicache_io_backend=io_backend,
        hicache_mem_layout=layout,
    )
    with pytest.raises(ValueError, match="MXFP4 HiCache requires --hicache-io-backend"):
        validate_mxfp4_args(cfg, is_hip=True, final=True)


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("world", [2, 8])
def test_native_dcp_is_admitted(world, page_size, final):
    with override_platform(is_hip=True, is_gfx95=True):
        validate_mxfp4_args(
            config(dcp_size=world, page_size=page_size), is_hip=True, final=final
        )


def test_native_dcp_requires_gfx95():
    with override_platform(is_hip=True, is_gfx95=False):
        with pytest.raises(ValueError, match="requires gfx95"):
            validate_mxfp4_args(config(dcp_size=2), is_hip=True)


def test_page64_requires_preshuffle_backend():
    cfg = config(page_size=64, dsa_paged_mqa_logits_backend="triton")
    with pytest.raises(ValueError, match="dsa-paged-mqa-logits-backend auto or aiter"):
        validate_mxfp4_args(cfg, is_hip=True)


def test_mxfp4_requires_rocm():
    with pytest.raises(ValueError, match="requires ROCm"):
        validate_mxfp4_args(config(), is_hip=False)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dcp_size", 0, "power-of-two --dcp-size"),
        ("dcp_size", 3, "power-of-two --dcp-size"),
        ("dcp_size", 16, "must divide the attention TP width"),
        ("attn_cp_size", 2, "--attn-cp-size 1"),
        ("enable_prefill_cp", True, "no --enable-prefill-cp"),
        ("device", "cpu", "requires ROCm on --device cuda"),
        ("page_size", 16, "requires --page-size 1 or 64"),
        ("page_size", None, "requires --page-size 1 or 64"),
        (
            "enable_page_major_kv_layout",
            True,
            "does not support --enable-page-major-kv-layout",
        ),
        (
            "enable_unified_cache_external_linker",
            True,
            "does not support --enable-unified-cache-external-linker",
        ),
        ("enable_linker_mla_dedup", True, "does not support --enable-linker-mla-dedup"),
        ("enable_pd_role_switch", True, "does not support --enable-pd-role-switch"),
        ("attention_backend", "triton", "requires the DSA attention backend"),
        ("prefill_attention_backend", "triton", "requires the DSA attention backend"),
        ("decode_attention_backend", "triton", "requires the DSA attention backend"),
        ("enable_hisparse", True, "does not support --enable-hisparse"),
        ("enable_lmcache", True, "does not support --enable-lmcache"),
        ("enable_flexkv", True, "does not support --enable-flexkv"),
        (
            "enable_kv_cache_sharding",
            True,
            "does not support --enable-kv-cache-sharding",
        ),
        ("enable_unified_memory", True, "does not support --enable-unified-memory"),
        ("disaggregation_mode", "prefill", "does not support --disaggregation-mode"),
        ("speculative_algorithm", "EAGLE", "does not support --speculative-algorithm"),
        (
            "prefill_only_disable_kv_cache",
            True,
            "does not support --prefill-only-disable-kv-cache",
        ),
        (
            "dsa_prefill_backend",
            "triton_sparse_mla",
            "requires --dsa-prefill-backend triton",
        ),
        (
            "dsa_decode_backend",
            "triton_sparse_mla",
            "requires --dsa-decode-backend triton",
        ),
    ],
)
def test_other_guards_still_reject(field, value, message):
    # Regression floor for guards outside the page-64 and HiCache L2 opt-ins.
    with pytest.raises(ValueError, match=message):
        validate_mxfp4_args(config(**{field: value}), is_hip=True, final=True)


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "fp8_e4m3"])
def test_other_target_dtypes_return_early(dtype):
    # Non-MXFP4 targets exit before touching radix or any later field, so every
    # field after the early return is deliberately absent.
    cfg = SimpleNamespace(kv_cache_dtype=dtype, speculative_draft_kv_cache_dtype=None)
    validate_mxfp4_args(cfg, is_hip=False, final=True)


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("draft_dtype", [None, "bfloat16", "mxfp4"])
def test_mxfp4_dspark_admits_only_non_mxfp4_draft_pools(final, draft_dtype):
    cfg = config(
        speculative_algorithm="DSPARK",
        speculative_draft_kv_cache_dtype=draft_dtype,
        speculative_draft_model_path="/models/dspark-draft",
        page_size=64,
    )
    if draft_dtype == "mxfp4":
        with pytest.raises(
            ValueError, match="does not support speculative draft pools"
        ):
            validate_mxfp4_args(cfg, is_hip=True, final=final)
    else:
        validate_mxfp4_args(cfg, is_hip=True, final=final)


def test_mxfp4_draft_is_rejected_even_for_other_target():
    # The draft-pool rejection sits before the non-MXFP4 early return on purpose.
    cfg = SimpleNamespace(
        kv_cache_dtype="fp8_e4m3", speculative_draft_kv_cache_dtype="mxfp4"
    )
    with pytest.raises(ValueError, match="does not support speculative draft pools"):
        validate_mxfp4_args(cfg, is_hip=True, final=True)


def test_in_tree_uint8_row_sizing_requires_the_native_recipe(monkeypatch):
    import torch

    from sglang.srt.mem_cache import kv_cache_configurator as pools
    from sglang.srt.mem_cache import kv_cache_dtype as dtypes

    cfg = config()
    model = kimi_model_config()
    monkeypatch.setattr(dtypes, "_is_hip", True)
    monkeypatch.setattr(pools, "_is_hip", True)
    monkeypatch.setattr(pools, "get_model", lambda: cfg)
    monkeypatch.setattr(pools, "get_exec", lambda: SimpleNamespace(kernel=cfg))
    monkeypatch.setattr(pools, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1))
    recipe, storage = dtypes.configure_kv_cache_dtype(
        server_args_kv_cache_dtype="mxfp4",
        quant_config=None,
        model_dtype=model.dtype,
        is_draft_worker=False,
        is_dflash=False,
        speculative_draft_attention_backend=None,
    )
    assert (recipe, storage) == ("mxfp4", torch.uint8)
    row_bytes = pools.calculate_mla_kv_cache_dim(
        model_config=model, kv_cache_dtype=storage
    )
    assert row_bytes == 400
    cfg.kv_cache_dtype = "auto"
    with pytest.raises(ValueError, match="requires ROCm Triton DSA with mxfp4"):
        pools.calculate_mla_kv_cache_dim(model_config=model, kv_cache_dtype=storage)


def test_native_qualification_cli():
    from sglang.srt.mem_cache.platform_kv_cache_dtype import (
        registered_kv_cache_storage_dtype,
    )
    from sglang.srt.server_args import prepare_server_args

    args = prepare_server_args(
        "--model-path /models/kimi-k31 --kv-cache-dtype mxfp4 --page-size 64 "
        "--enable-hierarchical-cache --enable-metrics --max-mamba-cache-size 32 "
        "--speculative-accept-threshold-single=1.0 "
        "--speculative-accept-threshold-acc=1.0 "
        "--speculative-draft-load-format dummy".split()
    )
    validate_mxfp4_args(args, is_hip=True)
    assert args.speculative_draft_load_format == "dummy"
    assert args.kv_cache_dtype == "mxfp4"
    assert args.page_size == 64 and args.max_mamba_cache_size == 32
    assert args.enable_hierarchical_cache and args.enable_metrics
    assert registered_kv_cache_storage_dtype("mxfp4") is None


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("model_path", ["dummy", "none"])
def test_mxfp4_dormant_flags_do_not_gate_launch(final, model_path):
    cfg = config(
        model_path=model_path,
        page_size=64,
        enable_session_radix_cache=True,
        radix_cache_backend="custom",
        disaggregation_decode_enable_radix_cache=True,
        disaggregation_decode_enable_offload_kvcache=True,
        disaggregation_decode_retraction_backup="host",
        disaggregation_decode_host_receive_threshold=0.5,
        speculative_draft_model_path="/models/draft",
        speculative_draft_kv_cache_dtype="bfloat16",
        speculative_num_draft_tokens=5,
        speculative_num_steps=2,
        quantization_param_path="scales.json",
        enable_amd_monokernel=True,
    )
    cfg.speculative_use_rejection_sampling = True
    cfg.speculative_accept_threshold_single = 0.9
    cfg.speculative_eagle_topk = 2
    validate_mxfp4_args(cfg, is_hip=True, final=final)
    assert cfg.enable_amd_monokernel is True  # The monokernel hook owns this decision.


@pytest.mark.parametrize(
    ("scope", "field", "value", "message"),
    [
        (
            "hf_config",
            "architectures",
            ["OtherModel"],
            "KimiK31ForConditionalGeneration",
        ),
        (None, "kv_lora_rank", 256, "latent512"),
        (None, "qk_rope_head_dim", 32, "RoPE64"),
        (None, "dtype", "torch.float16", "BF16"),
        ("hf_text_config", "index_head_dim", 64, "dim128"),
        ("hf_text_config", "index_kpool", 2, "kpool1"),
        ("hf_text_config", "index_kpool_compress", True, "uncompressed"),
    ],
)
def test_native_model_abi_guards(scope, field, value, message):
    model = kimi_model_config()
    setattr(getattr(model, scope) if scope else model, field, value)
    with pytest.raises(ValueError, match=message):
        validate_mxfp4_model(model, dcp_size=1)


def test_topk_guard_is_dcp_only():
    model = kimi_model_config()
    model.hf_text_config.index_n_heads = 16
    model.hf_text_config.index_rope_dim = 32
    validate_mxfp4_model(model, dcp_size=2)
    model.hf_text_config.index_topk = 1024
    validate_mxfp4_model(model, dcp_size=1)
    with pytest.raises(ValueError, match="index_topk == 2048"):
        validate_mxfp4_model(model, dcp_size=2)


@pytest.mark.parametrize(
    ("is_hip", "is_draft_worker", "draft_dtype", "expected"),
    [
        (True, False, "bfloat16", "mxfp4"),
        (True, True, "bfloat16", "bfloat16"),
        (True, True, "mxfp4", None),
        (False, False, "bfloat16", None),
    ],
)
def test_dflash_dtype_selection_keeps_the_rocm_target_only_guard(
    monkeypatch, is_hip, is_draft_worker, draft_dtype, expected
):
    import torch

    from sglang.srt.mem_cache import kv_cache_dtype as dtypes

    monkeypatch.setattr(dtypes, "_is_hip", is_hip)
    kwargs = dict(
        server_args_kv_cache_dtype="mxfp4",
        quant_config=None,
        model_dtype=torch.bfloat16,
        is_draft_worker=is_draft_worker,
        is_dflash=True,
        speculative_draft_attention_backend="aiter",
        speculative_draft_kv_cache_dtype=draft_dtype,
    )
    if expected is None:
        with pytest.raises(ValueError, match="requires a ROCm target worker"):
            dtypes.configure_kv_cache_dtype(**kwargs)
    else:
        storage = torch.uint8 if expected == "mxfp4" else torch.bfloat16
        assert dtypes.configure_kv_cache_dtype(**kwargs) == (expected, storage)


@pytest.mark.parametrize("is_draft_worker", [False, True], ids=["target", "draft"])
def test_dspark_default_draft_kv_dtype_does_not_inherit_mxfp4(
    monkeypatch, is_draft_worker
):
    import torch

    from sglang.srt.mem_cache import kv_cache_dtype as dtypes

    monkeypatch.setattr(dtypes, "_is_hip", True)
    model_dtype = torch.bfloat16
    expected = ("auto", model_dtype) if is_draft_worker else ("mxfp4", torch.uint8)
    assert (
        dtypes.configure_kv_cache_dtype(
            server_args_kv_cache_dtype="mxfp4",
            quant_config=None,
            model_dtype=model_dtype,
            is_draft_worker=is_draft_worker,
            is_dflash=False,
            speculative_draft_attention_backend="triton",
            speculative_draft_kv_cache_dtype=None,
        )
        == expected
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
