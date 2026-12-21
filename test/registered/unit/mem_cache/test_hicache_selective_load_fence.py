"""Unit and GPU stream-race tests for selective HiCache load fencing (168f85b3a1)."""

from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import triton
import triton.language as tl

from sglang.srt.managers.cache_controller import (
    CacheOperation,
    HiCacheController,
    LayerDoneCounter,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")


class _FakeEvent:
    def __init__(self, done: bool = False):
        self.done = done

    def record(self, *args, **kwargs) -> None:
        return

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True


class _FakeStream:
    def __init__(self):
        self.waited_streams = []
        self.waited_events = []

    def wait_stream(self, s):
        self.waited_streams.append(s)

    def wait_event(self, e):
        self.waited_events.append(e)


def _calibrate_sleep_cycles(target_s: float = 0.20) -> int:
    torch.cuda._sleep(10_000_000)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    torch.cuda._sleep(200_000_000)
    torch.cuda.synchronize()
    dt = max(time.monotonic() - t0, 1e-4)
    return int(200_000_000 * (target_s / dt))


def _make_swa_alloc(
    size: int = 16,
    size_swa: int = 16,
    page_size: int = 2,
    need_sort: bool = False,
    ring: int | None = None,
    device: str = "cpu",
):
    kv = MagicMock(spec=BaseSWAKVPool)
    kv.swa_req_ring_size = ring
    kv.full_kv_pool = None
    kv.swa_kv_pool = None
    req_pool = (
        SimpleNamespace(size=4, available_size=lambda: 4) if ring is not None else None
    )
    return SWATokenToKVPoolAllocator(
        size=size,
        size_swa=size_swa,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=device,
        kvcache=kv,
        need_sort=need_sort,
        req_to_token_pool=req_pool,
    )


@triton.jit
def _wait_for_d2h_release(flag, released):
    value = tl.atomic_add(flag, 0, sem="acquire", scope="gpu")
    iterations = 0
    while (value == 0) & (iterations < 50_000_000):
        value = tl.atomic_add(flag, 0, sem="acquire", scope="gpu")
        iterations += 1
    tl.store(released, value)


def _make_gpu_controller(
    allocator,
    forward_stream,
    device_buf,
    host_src,
    host_dst=None,
    *,
    selective: bool = True,
    before_d2h_gather=None,
):
    engine = L2TransferEngine("kernel")
    counter = LayerDoneCounter(1)
    pool_dev = SimpleNamespace(layer_num=1)
    dev_src = host_src.to(device_buf.device)

    def _load(pool, h, d, layer_id, backend, is_draft=False):
        if d.numel() > 0:
            device_buf.index_copy_(0, d, dev_src.index_select(0, h))

    def _backup(pool, h, d, backend):
        target = host_dst if host_dst is not None else host_src
        if d.numel() > 0:
            d_dev = d.to(device_buf.device, non_blocking=True)
            if before_d2h_gather is not None:
                before_d2h_gather()
            gathered = device_buf.index_select(0, d_dev)
            target[: int(h.numel())].copy_(gathered, non_blocking=True)

    host = SimpleNamespace(
        layer_num=1,
        prepare_transfer_indices=lambda h, d, backend: (h, d),
        load_to_device_per_layer_physical=_load,
        backup_from_device_all_layer_physical=_backup,
    )
    cc = HiCacheController.__new__(HiCacheController)
    cc.load_fence_stream = forward_stream
    cc.write_fence_stream = forward_stream
    cc.selective_load_fence = selective
    cc.forward_on_fence_stream = True
    cc._pending_d2h_events = ()
    cc._selective_load_calls = 0
    cc._selective_load_relaxed = 0
    cc._selective_load_d2h_waits = 0
    cc._selective_load_fwd_waits = 0
    cc.l2_transfer_engine = engine
    cc.mem_pool_device_allocator = allocator
    cc.mem_pool_device = pool_dev
    cc.mem_pool_host = host
    cc.kv_storage = None
    cc.layer_done_counter = counter
    cc.transfer_layer_id_max = 1
    cc.load_queue = []
    cc.write_queue = []
    cc.ack_load_queue = []
    cc.ack_write_queue = []
    cc._move_op_indices = lambda op: (
        op.host_indices,
        op.device_indices,
        op.pool_transfers,
    )
    cc._move_write_operation = lambda op: (
        op.host_indices,
        op.device_indices,
        op.pool_transfers,
    )
    cc._l2_transfers = lambda h, d, extra: [L2Transfer(host, pool_dev, h, d)]
    cc._l2_load_transfers = cc._l2_transfers
    cc._num_tokens_by_pool = lambda op: {}
    cc._transfer_num_bytes = lambda op: int(op.device_indices.numel()) * 8
    return cc


class TestSelectiveLoadFenceCPU(CustomTestCase):
    def test_paged_settle_pending_and_need_sort_variants(self):
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                alloc = PagedTokenToKVPoolAllocator(
                    size=8,
                    page_size=2,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=None,
                    need_sort=need_sort,
                )
                alloc.attach_forward_steps()
                steps = alloc.forward_steps
                all_tok = alloc.alloc(8)
                # Free page 4 with no forward in flight -> ready/staged immediately.
                alloc.free(all_tok[6:8])

                ev1, ev2 = _FakeEvent(False), _FakeEvent(False)
                l1 = steps.forward_launched()
                steps.forward_recorded(ev1)
                alloc.free(all_tok[0:4])
                l2 = steps.forward_launched()
                steps.forward_recorded(ev2)
                alloc.free(all_tok[4:6])

                # Ready/staged page 4 is served WITHOUT touching pending pages.
                got = alloc.alloc(2)
                self.assertEqual(got.tolist(), [8, 9])
                self.assertEqual(alloc._pending_load_events, [])
                self.assertEqual(alloc._pending_until_retire.count, 3)

                # Pressure alloc settles only ev1's batch ([1,2]), keeping page 3 pending under ev2.
                got2 = alloc.alloc(4)
                self.assertEqual(sorted(got2.tolist()), [2, 3, 4, 5])
                self.assertEqual(alloc._pending_load_events, [ev1])
                self.assertEqual(alloc._pending_until_retire.count, 1)

                # Raw ledger check immediately after retire_forward (no self-pruning getter).
                ev1.done = True
                steps.forward_processed(l1)
                self.assertEqual(alloc._pending_load_events, [])

                ev2.done = True
                steps.forward_processed(l2)
                alloc.free(got)
                alloc.free(got2)
                self.assertEqual(
                    sorted(alloc.get_all_free_pages().tolist()), [1, 2, 3, 4]
                )

    def test_retire_forward_prunes_completed_events_without_loads(self):
        alloc = PagedTokenToKVPoolAllocator(
            size=4,
            page_size=2,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        alloc.attach_forward_steps()
        steps = alloc.forward_steps
        for _ in range(64):
            tok = alloc.alloc(4)
            ev = _FakeEvent(False)
            launch = steps.forward_launched()
            steps.forward_recorded(ev)
            alloc.free(tok)
            got = alloc.alloc(2)
            alloc.free(got)
            ev.done = True
            steps.forward_processed(launch)
        self.assertEqual(alloc._pending_load_events, [])

    def test_swa_hybrid_wrapper_free_group_and_asymmetric_pressure(self):
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                alloc = _make_swa_alloc(
                    size=8, size_swa=8, page_size=2, need_sort=need_sort
                )
                alloc.attach_forward_steps()
                steps = alloc.forward_steps

                f_tok = alloc.full_attn_allocator.alloc(8)
                s_tok = alloc.swa_attn_allocator.alloc(8)
                # Bind non-identical full->swa mapping: full page 1->swa 4, etc.
                alloc.full_to_swa_index_mapping[f_tok] = s_tok.flip(0)

                ev = _FakeEvent(False)
                launch = steps.forward_launched()
                steps.forward_recorded(ev)

                # Free full only via sub-allocator + SWA only via sub-allocator under group.
                alloc.full_attn_allocator.free_group_begin()
                alloc.full_attn_allocator.free(f_tok[:2])  # full page 1 (2 tok)
                alloc.full_attn_allocator.free_group_end()
                alloc.swa_attn_allocator.free_group_begin()
                alloc.swa_attn_allocator.free(s_tok[:4])  # swa pages 1,2 (4 tok)
                alloc.swa_attn_allocator.free_group_end()

                self.assertEqual(alloc.full_attn_allocator.available_size(), 2)
                self.assertEqual(alloc.swa_attn_allocator.available_size(), 4)
                self.assertEqual(alloc.available_size(), 2)  # min(full, swa)

                # Settle both under pressure -> single deduplicated event across wrapper!
                re_f = alloc.full_attn_allocator.alloc(2)
                re_s = alloc.swa_attn_allocator.alloc(2)
                self.assertEqual(alloc.pending_load_events(), [ev])

                ev.done = True
                steps.forward_processed(launch)
                self.assertEqual(alloc.pending_load_events(), [])
                alloc.full_attn_allocator.free(f_tok[2:])
                alloc.swa_attn_allocator.free(s_tok[4:])
                alloc.full_attn_allocator.free(re_f)
                alloc.swa_attn_allocator.free(re_s)
                self.assertEqual(
                    sorted(alloc.full_attn_allocator.get_all_free_pages().tolist()),
                    [1, 2, 3, 4],
                )
                self.assertEqual(
                    sorted(alloc.swa_attn_allocator.get_all_free_pages().tolist()),
                    [1, 2, 3, 4],
                )

    def test_load_fence_before_submit(self):
        class _KvStorageStub:
            def __init__(self):
                self.recorded = 0
                self.ended = 0

            def record_host_transfer(self, *a, **kw):
                self.recorded += 1

            def end_load_reservations(self):
                self.ended += 1

        cases = [
            ("selective", True, None, False),
            ("disabled", False, None, False),
            ("kv_storage", True, _KvStorageStub(), False),
            ("swa_req_ring", True, None, True),
        ]
        for label, selective, kv_storage, is_ring in cases:
            with self.subTest(case=label):
                alloc = _make_swa_alloc(ring=4 if is_ring else None)
                alloc.attach_forward_steps()
                if is_ring:
                    self.assertIsNone(alloc.forward_steps)
                h2d_stream = _FakeStream()
                load_fence = _FakeStream()
                waited_before_submit = []
                cc = HiCacheController.__new__(HiCacheController)
                cc.load_fence_stream = load_fence
                cc.selective_load_fence = selective
                cc.forward_on_fence_stream = True
                cc._pending_d2h_events = ()
                if label == "selective":
                    cc._selective_load_calls = 0
                    cc._selective_load_d2h_waits = 0
                    cc._selective_load_fwd_waits = 0
                    cc._pending_d2h_events = (_FakeEvent(), _FakeEvent())
                    alloc.full_attn_allocator._pending_load_events = [_FakeEvent()]
                    alloc.swa_attn_allocator._pending_load_events = [_FakeEvent()]
                    expected_events = [
                        *cc._pending_d2h_events,
                        *alloc.pending_load_events(),
                    ]
                cc.kv_storage = kv_storage
                cc.mem_pool_device_allocator = alloc
                cc.load_queue = [CacheOperation(torch.arange(2), torch.arange(2), 1)]
                cc.ack_load_queue = []
                cc.transfer_layer_id_max = 1
                cc.layer_done_counter = SimpleNamespace(
                    update_producer=lambda: 0,
                    events=[
                        SimpleNamespace(
                            start_event=_FakeEvent(True), complete=lambda _: None
                        )
                    ],
                )

                def _submit(*a, **kw):
                    waited_before_submit.append(
                        (
                            list(h2d_stream.waited_streams),
                            list(h2d_stream.waited_events),
                        )
                    )
                    return SimpleNamespace(
                        start_event=_FakeEvent(True),
                        finish_event=_FakeEvent(True),
                        timing_enabled=False,
                    )

                cc.l2_transfer_engine = SimpleNamespace(
                    host_to_device_stream=h2d_stream, submit_host_to_device=_submit
                )
                cc._move_op_indices = lambda op: (
                    op.host_indices,
                    op.device_indices,
                    None,
                )
                cc._l2_load_transfers = lambda h, d, p: []
                cc._num_tokens_by_pool = lambda op: {}
                cc._transfer_num_bytes = lambda op: 0
                cc.start_loading()
                if label == "selective":
                    self.assertEqual(waited_before_submit, [([], expected_events)])
                    self.assertEqual(cc._selective_load_d2h_waits, 1)
                    self.assertEqual(cc._selective_load_fwd_waits, 1)
                else:
                    self.assertEqual(waited_before_submit, [([load_fence], [])])

    def test_scheduler_eligibility_gate(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        def _make_sched(**overrides):
            alloc = overrides.pop(
                "alloc",
                PagedTokenToKVPoolAllocator(
                    size=8,
                    page_size=2,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=None,
                    need_sort=False,
                ),
            )
            tc = overrides.pop("tc", UnifiedRadixCache.__new__(UnifiedRadixCache))
            tc.linker = None
            tc.buffer_pipeline = None
            cc = HybridCacheController.__new__(HybridCacheController)
            cc.kv_storage = None
            cc.mem_pool_device_allocator = alloc
            cc.mem_pool_host = SimpleNamespace(entry_map={"kv": object()})
            cc.enable_storage = False
            cc.selective_load_fence = False
            cc.forward_on_fence_stream = True
            fwd_stream = object()
            cc.load_fence_stream = fwd_stream
            cc.write_fence_stream = fwd_stream
            sched = Scheduler.__new__(Scheduler)
            sched.is_generation = True
            sched.spec_algorithm = SimpleNamespace(is_none=lambda: True)
            sched.enable_unified_memory = False
            sched.enable_unified_cache_external_linker = False
            sched.is_hybrid_ssm = False
            sched.token_to_kv_pool_allocator = alloc
            sched.tree_cache = tc
            sched.forward_stream = fwd_stream
            for k, v in overrides.items():
                target = cc if k.startswith("cc_") else sched
                setattr(target, k[3:] if k.startswith("cc_") else k, v)
            return sched, alloc, cc

        with (
            patch(
                "sglang.srt.managers.scheduler.current_disaggregation_mode",
                return_value=DisaggregationMode.NULL,
            ),
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(launches_before_result=True),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch(
                "sglang.srt.managers.scheduler.decode_offloads_kvcache",
                return_value=False,
            ),
            patch(
                "sglang.srt.managers.scheduler.is_war_barrier_enabled",
                return_value=True,
            ) as war_barrier,
        ):
            s_ok, a_ok, cc_ok = _make_sched()
            s_ok._maybe_enable_selective_load_fence(cc_ok)
            self.assertTrue(cc_ok.selective_load_fence)
            self.assertIsNotNone(a_ok.forward_steps)

            s_ssm, a_ssm, cc_ssm = _make_sched(is_hybrid_ssm=True)
            s_ssm._maybe_enable_selective_load_fence(cc_ssm)
            self.assertFalse(cc_ssm.selective_load_fence)
            self.assertIsNone(a_ssm.forward_steps)

            s_ns, a_ns, cc_ns = _make_sched(
                alloc=PagedTokenToKVPoolAllocator(
                    size=8,
                    page_size=2,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=None,
                    need_sort=True,
                ),
            )
            s_ns._maybe_enable_selective_load_fence(cc_ns)
            self.assertFalse(cc_ns.selective_load_fence)
            self.assertIsNone(a_ns.forward_steps)

            # Extra host entry (e.g. Mamba/state side pool) must be rejected!
            s_ex, a_ex, cc_ex = _make_sched(
                cc_mem_pool_host=SimpleNamespace(
                    entry_map={"kv": object(), "mamba": object()}
                ),
            )
            s_ex._maybe_enable_selective_load_fence(cc_ex)
            self.assertFalse(cc_ex.selective_load_fence)
            self.assertIsNone(a_ex.forward_steps)

            war_barrier.return_value = False
            for is_hip in (True, False):
                with (
                    self.subTest(is_hip=is_hip),
                    patch("sglang.srt.managers.scheduler._is_hip", is_hip),
                ):
                    sched, alloc, cc = _make_sched(
                        alloc=_make_swa_alloc(need_sort=False),
                        cc_mem_pool_host=SimpleNamespace(
                            entry_map={PoolName.KV: object(), PoolName.SWA: object()}
                        ),
                    )
                    sched._maybe_enable_selective_load_fence(cc)
                    self.assertIs(cc.selective_load_fence, is_hip)
                    self.assertIs(alloc.forward_steps is not None, is_hip)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP required")
class TestSelectiveLoadFenceGPU(CustomTestCase):
    def setUp(self):
        self.cycles = _calibrate_sleep_cycles(0.25)
        self.forward_stream = torch.cuda.Stream()

    def test_forward_read_and_reuse_h2d_race_with_negative_control(self):
        for unsafe_negative in (False, True):
            with self.subTest(unsafe_negative=unsafe_negative):
                alloc = PagedTokenToKVPoolAllocator(
                    size=8,
                    page_size=2,
                    dtype=torch.bfloat16,
                    device="cuda",
                    kvcache=None,
                    need_sort=True,
                )
                alloc.attach_forward_steps()
                steps = alloc.forward_steps
                dev = torch.arange(10, 20, dtype=torch.int64, device="cuda")
                src = torch.arange(70, 80, dtype=torch.int64, pin_memory=True)
                obs = torch.full((4,), -1, dtype=torch.int64, device="cuda")
                cc = _make_gpu_controller(
                    alloc, self.forward_stream, dev, src, selective=True
                )
                self.assertNotEqual(
                    int(self.forward_stream.cuda_stream),
                    int(cc.l2_transfer_engine.host_to_device_stream.cuda_stream),
                )
                # Pre-warm exact gather/scatter ops on their target streams so allocations cannot mask races.
                warm_idx = torch.arange(2, 6, dtype=torch.int64, device="cuda")
                h_idx = torch.arange(4, device="cuda")
                h2d_stream = cc.l2_transfer_engine.host_to_device_stream
                h2d_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(h2d_stream):
                    cc.mem_pool_host.load_to_device_per_layer_physical(
                        None, h_idx, warm_idx, 0, "kernel"
                    )
                h2d_stream.synchronize()
                dev.copy_(torch.arange(10, 20, dtype=torch.int64, device="cuda"))
                torch.cuda.synchronize()

                tok = alloc.alloc(8)
                target = tok[:4].contiguous()
                target_ready = torch.cuda.Event()
                target_ready.record(torch.cuda.current_stream())
                expected_old = dev.index_select(0, target).clone()
                expected_new = src[:4].to("cuda")

                ev = torch.cuda.Event()
                steps.forward_launched()
                with torch.cuda.stream(self.forward_stream):
                    self.forward_stream.wait_event(target_ready)
                    torch.cuda._sleep(self.cycles)
                    obs.copy_(dev.index_select(0, target))
                    ev.record(self.forward_stream)
                steps.forward_recorded(ev)
                try:
                    alloc.free_page_ids(target[::2] // 2)
                    reused = alloc.alloc(4)
                    if unsafe_negative:
                        # Suppress ONLY the settled-page event (still proves selective mode, not blanket).
                        alloc._pending_load_events = []
                    else:
                        self.assertEqual(alloc._pending_load_events, [ev])
                    cc.load_queue.append(CacheOperation(h_idx, reused, 1))
                    cc.start_loading()
                    h2d_stream.synchronize()
                    self.forward_stream.synchronize()
                finally:
                    self.forward_stream.synchronize()
                self.assertEqual(sorted(reused.tolist()), sorted(target.tolist()))
                if unsafe_negative:
                    self.assertTrue(
                        torch.equal(obs, expected_new),
                        f"unsafe obs={obs.tolist()} exp_new={expected_new.tolist()}",
                    )
                else:
                    self.assertTrue(
                        torch.equal(obs, expected_old),
                        f"safe obs={obs.tolist()} exp_old={expected_old.tolist()}",
                    )
                    self.assertTrue(
                        torch.equal(dev.index_select(0, reused), expected_new)
                    )
                    self.assertEqual(int(dev[0].item()), 10)  # untouched sentinel row 0

    def test_d2h_backup_and_h2d_reuse_race_with_negative_control(self):
        """Reusing a device page must not overwrite it before backup reads it."""
        for unsafe_negative in (False, True):
            with self.subTest(unsafe_negative=unsafe_negative):
                alloc = PagedTokenToKVPoolAllocator(
                    size=8,
                    page_size=2,
                    dtype=torch.bfloat16,
                    device="cuda",
                    kvcache=None,
                    need_sort=False,
                )
                alloc.attach_forward_steps()
                dev = torch.arange(50, 60, dtype=torch.int64, device="cuda")
                src = torch.arange(90, 100, dtype=torch.int64, pin_memory=True)
                dst = torch.full((10,), -1, dtype=torch.int64, pin_memory=True)
                flag = torch.ones(1, dtype=torch.int32, device="cuda")
                released = torch.empty_like(flag)
                release_stream = torch.cuda.Stream()

                def wait_for_release():
                    _wait_for_d2h_release[(1,)](flag, released, num_warps=1)

                cc = _make_gpu_controller(
                    alloc,
                    self.forward_stream,
                    dev,
                    src,
                    dst,
                    selective=True,
                    before_d2h_gather=wait_for_release,
                )
                d2h_stream = cc.l2_transfer_engine.device_to_host_stream
                h2d_stream = cc.l2_transfer_engine.host_to_device_stream
                self.assertNotEqual(d2h_stream.cuda_stream, h2d_stream.cuda_stream)
                # Compile the open gate and warm both transfer streams before the race.
                warm_idx = torch.arange(2, 6, dtype=torch.int64, device="cuda")
                h_idx = torch.arange(4, device="cuda")
                d2h_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(d2h_stream):
                    cc.mem_pool_host.backup_from_device_all_layer_physical(
                        None, h_idx, warm_idx, "kernel"
                    )
                h2d_stream.wait_stream(d2h_stream)
                with torch.cuda.stream(h2d_stream):
                    cc.mem_pool_host.load_to_device_per_layer_physical(
                        None, h_idx, warm_idx, 0, "kernel"
                    )
                h2d_stream.synchronize()
                dev.copy_(torch.arange(50, 60, dtype=torch.int64, device="cuda"))
                dst.fill_(-1)

                tok = alloc.alloc(4)
                flag.zero_()
                expected_d2h = dev.index_select(0, tok).cpu().clone()
                expected_h2d = src[:4].clone()
                try:
                    cc.write_queue.append(CacheOperation(h_idx, tok, 1))
                    cc.start_writing()
                    completion = cc.ack_write_queue[-1]
                    if unsafe_negative:
                        cc._pending_d2h_events = ()
                    alloc.free_page_ids(tok[::2] // 2)
                    reused = alloc.alloc(4)
                    cc.load_queue.append(CacheOperation(h_idx, reused, 2))
                    cc.start_loading()
                    h2d_done = cc.ack_load_queue[-1].finish_event
                    deadline = time.monotonic() + (1.0 if unsafe_negative else 0.01)
                    done = h2d_done.query()
                    while not done and time.monotonic() < deadline:
                        time.sleep(0.001)
                        done = h2d_done.query()
                    self.assertIs(done, unsafe_negative, "H2D ordering at closed gate")
                    self.assertFalse(completion.finish_event.query())
                finally:
                    with torch.cuda.stream(release_stream):
                        flag.fill_(1)
                    d2h_stream.synchronize()
                    h2d_stream.synchronize()
                    release_stream.synchronize()
                self.assertEqual(released.item(), 1, "D2H gate hit its iteration cap")
                self.assertEqual(sorted(reused.tolist()), sorted(tok.tolist()))
                # Final device state must hold H2D payload in BOTH modes.
                self.assertTrue(
                    torch.equal(dev.index_select(0, reused).cpu(), expected_h2d)
                )
                if unsafe_negative:
                    self.assertTrue(
                        torch.equal(dst[:4], expected_h2d),
                        f"unsafe_negative dst={dst[:4].tolist()} expected_h2d={expected_h2d.tolist()}",
                    )
                else:
                    self.assertTrue(
                        torch.equal(dst[:4], expected_d2h),
                        f"safe dst={dst[:4].tolist()} expected_d2h={expected_d2h.tolist()}",
                    )

    def test_selective_fence_relaxes_for_independent_pages_and_waits_for_settled_pages(
        self,
    ):
        alloc = PagedTokenToKVPoolAllocator(
            size=16,
            page_size=2,
            dtype=torch.bfloat16,
            device="cuda",
            kvcache=None,
            need_sort=False,
        )
        alloc.attach_forward_steps()
        steps = alloc.forward_steps
        dev = torch.zeros((20,), dtype=torch.int64, device="cuda")
        src = torch.arange(40, 60, dtype=torch.int64, pin_memory=True)
        cc = _make_gpu_controller(alloc, self.forward_stream, dev, src, selective=True)
        warm_idx = torch.arange(2, 6, dtype=torch.int64, device="cuda")
        h_idx = torch.arange(8, device="cuda")
        h2d_stream = cc.l2_transfer_engine.host_to_device_stream
        h2d_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(h2d_stream):
            cc.mem_pool_host.load_to_device_per_layer_physical(
                None, h_idx[:4], warm_idx, 0, "kernel"
            )
        h2d_stream.synchronize()
        dev.zero_()
        torch.cuda.synchronize()

        # Sub-check 1: independent pages complete WHILE forward_stream is still stalled!
        held = alloc.alloc(8)
        ev1 = torch.cuda.Event()
        l1 = steps.forward_launched()
        with torch.cuda.stream(self.forward_stream):
            torch.cuda._sleep(int(self.cycles * 1.5))
            ev1.record(self.forward_stream)
        steps.forward_recorded(ev1)
        alloc.free_page_ids(held[:4][::2] // 2)  # Pending under ev1.
        try:
            indep = alloc.alloc(4)
            cc.load_queue.append(CacheOperation(h_idx[:4], indep, 1))
            cid1 = cc.start_loading()
            cc.layer_done_counter.events[cid1].finish_event.synchronize()
            self.assertFalse(
                ev1.query(), "independent-page H2D blocked on forward_stream!"
            )
            self.assertTrue(set(indep.tolist()).isdisjoint(held[:4].tolist()))
            self.assertTrue(torch.equal(dev.index_select(0, indep).cpu(), src[:4]))
        finally:
            self.forward_stream.synchronize()
            steps.forward_processed(l1)

        # Sub-check 2: fresh stalled forward -> settled pages MUST wait for ev2!
        drain = alloc.alloc(8)
        self.assertIsNotNone(drain)
        ev2 = torch.cuda.Event()
        l2 = steps.forward_launched()
        with torch.cuda.stream(self.forward_stream):
            torch.cuda._sleep(int(self.cycles * 1.5))
            ev2.record(self.forward_stream)
        steps.forward_recorded(ev2)
        try:
            alloc.free_page_ids(drain[:4][::2] // 2)
            settled = alloc.alloc(4)
            self.assertEqual(alloc._pending_load_events, [ev2])
            cc.load_queue.append(CacheOperation(h_idx[4:], settled, 2))
            cid2 = cc.start_loading()
            cc.layer_done_counter.events[cid2].finish_event.synchronize()
            self.assertTrue(ev2.query(), "settled-page H2D did not wait for ev2!")
            self.assertEqual(sorted(settled.tolist()), sorted(drain[:4].tolist()))
            self.assertTrue(torch.equal(dev.index_select(0, settled).cpu(), src[4:8]))
        finally:
            self.forward_stream.synchronize()
            steps.forward_processed(l2)
        self.assertEqual(cc._selective_load_calls, 2)
        self.assertEqual(cc._selective_load_relaxed, 1)
        self.assertEqual(cc._selective_load_fwd_waits, 1)
        self.assertEqual(cc._selective_load_d2h_waits, 0)

    def test_swa_only_pending_page_triggers_load_wait(self):
        """Reusing just an SWA page still orders its H2D behind the forward."""
        for unsafe_negative in (False, True):
            with self.subTest(unsafe_negative=unsafe_negative):
                alloc = _make_swa_alloc(
                    size=8, size_swa=4, page_size=2, device="cuda", need_sort=False
                )
                alloc.attach_forward_steps()
                steps = alloc.forward_steps
                swa = alloc.swa_attn_allocator
                swa_target = swa.alloc(4)[:2]
                dev = torch.zeros(6, dtype=torch.int64, device="cuda")
                src = torch.arange(1, 3, dtype=torch.int64, pin_memory=True)
                h_idx = torch.arange(2, device="cuda")
                cc = _make_gpu_controller(alloc, self.forward_stream, dev, src)
                h2d_stream = cc.l2_transfer_engine.host_to_device_stream
                h2d_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(h2d_stream):
                    cc.mem_pool_host.load_to_device_per_layer_physical(
                        None, h_idx, swa_target, 0, "kernel"
                    )
                h2d_stream.synchronize()
                dev.zero_()
                expected_old = dev.index_select(0, swa_target)
                expected_new = src.to(dev.device)
                ev = torch.cuda.Event()
                launch = steps.forward_launched()
                self.forward_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.forward_stream):
                    torch.cuda._sleep(self.cycles)
                    obs = dev.index_select(0, swa_target)
                    ev.record()
                steps.forward_recorded(ev)
                try:
                    swa.free_page_ids(swa_target[:1] // 2)
                    reused_swa = swa.alloc(2)
                    self.assertEqual(swa._pending_load_events, [ev])
                    if unsafe_negative:
                        swa._pending_load_events = []
                    cc.load_queue.append(CacheOperation(h_idx, reused_swa, 1))
                    cc.start_loading()
                    h2d_stream.synchronize()
                    self.assertIs(ev.query(), not unsafe_negative)
                finally:
                    ev.synchronize()
                    steps.forward_processed(launch)
                if unsafe_negative:
                    self.assertTrue(torch.equal(obs, expected_new))
                else:
                    self.assertTrue(torch.equal(obs, expected_old))
                    self.assertTrue(
                        torch.equal(dev.index_select(0, reused_swa), expected_new)
                    )


if __name__ == "__main__":
    unittest.main()
