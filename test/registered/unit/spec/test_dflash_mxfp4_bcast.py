"""CPU coverage of DFLASH rank-0 broadcasts and stream policy."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_SRT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def _load_functions(path, names, *, cls=None, **scope):
    # Execute the actual methods without importing the model runner, which
    # requires accelerator/runtime dependencies even for these CPU code paths.
    path = _SRT / path
    body = ast.parse(path.read_text(), filename=str(path)).body
    if cls is not None:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls
        )
    funcs = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == len(names)
    source = ast.parse("from __future__ import annotations")
    source.body.extend(funcs)
    exec(compile(source, str(path), "exec"), scope)
    return tuple(scope[name] for name in names)


@pytest.fixture
def worker_methods():
    path = "speculative/dflash_worker_v2.py"
    commit_accept, is_all_greedy = _load_functions(
        path, ("_commit_accept", "_is_all_greedy"), torch=torch
    )
    return _load_functions(
        path,
        ("_accept_block", "_sync_sampled_block_proposal"),
        cls="DFlashWorkerV2",
        torch=torch,
        _commit_accept=commit_accept,
        _is_all_greedy=is_all_greedy,
        SIMULATE_ACC_LEN=0,
    )


@pytest.mark.parametrize(
    ("block_verify", "head", "can_sample", "world_size", "broadcast", "warn"),
    [
        (False, "selector", True, 2, False, False),
        (True, "selector", True, 1, False, False),
        (True, "selector", True, 2, True, False),
        (True, "selector", False, 2, False, True),
        (True, "lilicorr", True, 2, True, False),
        (True, "domino", False, 2, False, True),
        (True, "plain", False, 2, False, True),
    ],
)
def test_sampled_block_sync_selects_only_multi_rank_sampled_heads(
    caplog, block_verify, head, can_sample, world_size, broadcast, warn
):
    group = SimpleNamespace(world_size=world_size)
    (init,) = _load_functions(
        "speculative/dflash_worker_v2.py",
        ("_init_block_verification",),
        cls="DFlashWorkerV2",
        get_spec=lambda: SimpleNamespace(
            speculative_use_block_verification=block_verify
        ),
        get_parallel=lambda: SimpleNamespace(tp_rank=0),
        get_dp_tp_group=lambda: group,
        logger=logging.getLogger(__name__),
    )
    worker = SimpleNamespace(
        selector=object() if head == "selector" else None,
        _is_domino=head == "domino",
        _selector_sampling_enabled=can_sample,
        _lilicorr_sampling_enabled=head == "lilicorr" and can_sample,
        _sampled_block_tp_group=None,
    )
    init(worker)
    assert worker._sampled_block_tp_group is (group if broadcast else None)
    assert worker._block_verification is block_verify
    assert (
        "only differs from token-wise verification for sampled proposals" in caplog.text
    ) is warn


def test_generic_dflash_request_admits_sampling_and_grammar():
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.speculative.dflash_utils import validate_dflash_request

    req = SimpleNamespace(
        return_hidden_states=False,
        sampling_params=SamplingParams(
            top_k=5, top_p=0.9, frequency_penalty=0.2, sampling_seed=123, regex="[a-z]+"
        ),
    )
    assert (
        validate_dflash_request(req, enable_overlap=True, bound_runtime=False) is None
    )
    assert "does not support sampling penalties" in validate_dflash_request(
        req, enable_overlap=True, bound_runtime=True
    )


class _TpBroadcast:
    """Record rank 0's wire tensor, then replay it into rank 1's in-place buffer."""

    def __init__(self):
        self.payload = None
        self.broadcast_count = 0
        self.rank = 0

    def broadcast(self, tensor, src):
        assert src == 0
        assert tensor.is_contiguous()
        self.broadcast_count += 1
        if self.rank == 0:
            self.payload = tensor.clone()
        else:
            assert tensor.shape == self.payload.shape
            assert tensor.dtype == self.payload.dtype
            tensor.copy_(self.payload)
        return tensor


@pytest.mark.parametrize("with_cutoff", [False, True])
def test_accept_block_broadcasts_once(worker_methods, with_cutoff):
    accept_block, _ = worker_methods
    group = _TpBroadcast()
    cutoff = torch.tensor([2, 3], dtype=torch.int32) if with_cutoff else None
    candidates = torch.tensor([[10, 11, 12], [20, 21, 22]])
    expected = (
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([2**35 + 1, 2**35 + 2]),
        torch.tensor([1 if with_cutoff else 0, 0], dtype=torch.int32),
    )
    for rank, local in enumerate(
        (expected, tuple(torch.zeros_like(t) for t in expected))
    ):
        group.rank = rank
        group.broadcast_count = 0
        local = tuple(t.clone() for t in local)
        worker = SimpleNamespace(
            _sampled_block_tp_group=group,
            _selector_sample=(None, None),
            _selector_sampling_accept=lambda **kwargs: local,
            _use_triton_accept_bonus=False,
            _accept_bcast_buf=None,
        )
        accept_len, commit_lens, bonus, out, new_lens, trim = accept_block(
            worker,
            candidates=candidates,
            next_token_logits=None,
            sampling_info=None,
            draft_input=None,
            prefix_lens=None,
            bs=2,
            cutoff_verify_lens=cutoff,
        )
        assert group.broadcast_count == 1
        torch.testing.assert_close(
            group.payload, torch.stack(expected[: 3 if with_cutoff else 2]).long()
        )
        for actual, want in zip((accept_len, bonus, trim), expected):
            torch.testing.assert_close(actual, want)
        torch.testing.assert_close(commit_lens, expected[0] + 1)
        assert torch.equal(out[torch.arange(2), accept_len.long()], bonus)
        assert new_lens is None


def test_proposal_broadcasts_once_and_preserves_bits(worker_methods):
    _, sync = worker_methods
    group = _TpBroadcast()
    workers = [
        SimpleNamespace(_sampled_block_tp_group=group, _proposal_bcast_buf=None)
        for _ in range(2)
    ]
    sampling_info = SimpleNamespace(is_all_greedy=False)
    previous_buffers = None
    for bs in (3, 1):
        # An odd number of int32 tokens forces padding before int64 IDs; use a
        # strided view and float bit patterns that numeric comparison can't test.
        want_tokens = torch.arange(2 * bs, dtype=torch.int32).view(bs, 2)[:, ::2]
        want_ids = (2**35 + torch.arange(3 * bs)).view(bs, 1, 3)
        want_bits = torch.tensor([0x3F800000, -(2**31), 0x7FC00001], dtype=torch.int32)
        want_q = want_bits.repeat(bs).view(bs, 1, 3).view(torch.float32)
        for rank, worker in enumerate(workers):
            group.rank = rank
            group.broadcast_count = 0
            worker._selector_sample = (
                (want_ids.clone(), want_q.clone())
                if rank == 0
                else (torch.zeros_like(want_ids), torch.zeros_like(want_q))
            )
            tokens = sync(
                worker,
                want_tokens if rank == 0 else torch.zeros_like(want_tokens),
                sampling_info,
            )
            ids, q = worker._selector_sample
            assert group.broadcast_count == 1
            offset = ((bs * 4 + 7) // 8) * 8
            assert group.payload.dtype == torch.uint8
            assert group.payload.shape == (offset + bs * (3 * 8 + 3 * 4),)
            torch.testing.assert_close(
                group.payload[offset : offset + bs * 24].view(torch.int64),
                want_ids.flatten(),
            )
            torch.testing.assert_close(tokens, want_tokens)
            torch.testing.assert_close(ids, want_ids)
            torch.testing.assert_close(q.view(torch.int32), want_q.view(torch.int32))
            if previous_buffers is not None:
                assert worker._proposal_bcast_buf is previous_buffers[rank]
        previous_buffers = [worker._proposal_bcast_buf for worker in workers]


@pytest.mark.parametrize(
    "architecture,hip,monokernel,expected",
    [
        ("KimiK31ForConditionalGeneration", True, True, False),
        ("MuseSparkForConditionalGeneration", True, True, True),
        ("MuseSparkForConditionalGeneration", False, True, False),
        ("MuseSparkForConditionalGeneration", True, False, False),
    ],
)
def test_gpu_work_on_forward_stream(architecture, hip, monokernel, expected):
    from sglang.srt.layers.layernorm_sp import is_muse_spark_architecture

    (policy,) = _load_functions(
        "managers/scheduler.py",
        ("_gpu_work_on_forward_stream",),
        cls="Scheduler",
        _is_hip=hip,
        get_exec=lambda: SimpleNamespace(
            kernel=SimpleNamespace(enable_amd_monokernel=monokernel)
        ),
        get_model=lambda: SimpleNamespace(kv_cache_dtype="mxfp4"),
        is_muse_spark_architecture=is_muse_spark_architecture,
    )
    scheduler = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        ),
        spec_algorithm=SimpleNamespace(is_dflash=lambda: True),
    )
    assert policy(scheduler) is expected
