import gc
from array import array
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.messages import AbortNotification
from sglang.srt.disaggregation.fake.conn import FakeKVManager, FakeKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import MetadataBuffers, TransferBackend
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_retirer as retirer_mod
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeDeviceKV,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.device import async_d2h
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import (
    FakeNativeEngine,
    drain_mori_failures,
    install_mori_stub,
    mori_prefill_manager,
    open_mori_sender,
    run_mori_transfer_worker,
)
from sglang.test.scheduler_test_utils import (
    FakeReq,
    empty_request_lists,
    idle_sampling_params_pool,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Req(FakeReq):
    def __init__(self, *, allocated: bool = True):
        self.rid = "aborted-prefill"
        self.cache_request_handle = CacheRequestHandle(self.rid, 0)
        self.kv = ReqKvInfo(
            req_pool_idx=1 if allocated else None,
            kv_allocated_len=1 if allocated else 0,
            mamba_pool_idx=object() if allocated else None,
        )
        self.metadata_buffer_index = 7 if allocated else -1
        self.pending_bootstrap = allocated
        self.disagg_kv_sender = Mock()
        self.to_finish = FINISH_ABORT() if allocated else None
        self.finished_reason = None if allocated else FINISH_ABORT()
        self.discard_output_reason = None
        self.session = None
        self.get_mm_token_counts = Mock()
        self.release_mm_inputs_on_abort = Mock()
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.output_ids = []
        self.origin_input_ids = list(range(100))
        self.extend_end = None
        self.time_stats = SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_last_chunked_prefill_finish_time=Mock(),
            set_completion_time=Mock(),
        )

    def finished(self):
        return self.finished_reason is not None

    def update_finish_state(self):
        self.finished_reason = self.to_finish
        self.to_finish = None


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self):
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.tree_cache = Mock()
        self.request_retirer = release_only_retirer(self.tree_cache)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.send_kv = Mock()
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(init_sender=Mock())
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.enable_hicache_storage = True
        self.chunked_req = None


def _batch(req):
    return SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )


def _result():
    return GenerationBatchResult(next_token_ids=torch.tensor([11]))


def _free_req(req, _tree_cache, *, checkpoint):
    assert checkpoint is False
    req.kv.req_pool_idx = None
    req.kv.mark_kv_released()
    req.kv.mamba_pool_idx = None


def _send_scheduler(capacity):
    """A prefill scheduler as far as ``_send_kv`` reads it, with a
    one-row metadata buffer whose customized_info column holds ``capacity``."""
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.transfer_backend = TransferBackend.NIXL
    scheduler.enable_staging = False
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=1,
        translate_kv_indices_for_transfer=lambda indices: indices,
        storage=None,
    )
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=torch.tensor([[0]]))
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        kv_manager=SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
    )
    with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(capacity):
        scheduler.disagg_metadata_buffers = MetadataBuffers(
            size=1,
            hidden_size=1,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=1,
        )
    return scheduler


def _send_req(rid, customized_info, *, bootstrap_host):
    """A request whose prefill sampled one token; without a bootstrap host the
    prefill answers it by itself."""
    req = Req(
        rid,
        "",
        array("q", [1]),
        SamplingParams(max_new_tokens=1),
        bootstrap_host=bootstrap_host,
    )
    req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=1)
    req.metadata_buffer_index = 0
    req.extend_end = 1
    req.output_ids.append(2)
    req.customized_info = customized_info
    req.disagg_kv_sender = Mock()
    req.disagg_kv_sender.supports_host_tensor_indices = False
    return req


@pytest.mark.parametrize(
    "capacity,customized_info,error",
    [
        (4096, {1: ["x" * 8192]}, "exceeds"),
        (4096, {"scores": [lambda: None]}, "Invalid customized_info"),
        (4096, {1: [0.5]}, "Expected `str`"),
        (4096, {"scores": 1}, "Expected `array`"),
        (0, {"scores": [0.5]}, "SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES"),
    ],
    ids=["overflow", "encoding", "non-string-key", "non-list-value", "disabled"],
)
def test_customized_info_failure_is_request_local(capacity, customized_info, error):
    scheduler = _send_scheduler(capacity)
    valid_info = {"scores": [0.5]} if capacity else None
    for index, payload in enumerate((customized_info, valid_info)):
        req = _send_req(f"customized-info-{index}", payload, bootstrap_host="10.0.0.1")

        scheduler._send_kv(req, 1)

        if index == 0:
            assert isinstance(req.finished_reason, FINISH_ABORT)
            assert req.finished_reason.status_code == 500
            assert error in req.finished_reason.message
            req.disagg_kv_sender.abort.assert_called_once_with()
            req.disagg_kv_sender.send.assert_not_called()
            assert req.customized_info is None
        else:
            assert not req.finished()
            req.disagg_kv_sender.abort.assert_not_called()
            req.disagg_kv_sender.send.assert_called_once()
            assert (
                scheduler.disagg_metadata_buffers.get_customized_info(0)
                == req.customized_info
            )

    with (
        patch.object(
            scheduler.disagg_metadata_buffers,
            "set_buf",
            side_effect=RuntimeError("device failure"),
        ),
        pytest.raises(RuntimeError, match="device failure"),
    ):
        scheduler._send_kv(req, 1)


@pytest.mark.parametrize(
    "capacity,customized_info",
    [(4096, {"scores": ["x" * 8192]}), (0, {"scores": [0.5]})],
    ids=["overflow", "disabled"],
)
def test_request_answered_by_prefill_writes_no_metadata_row(capacity, customized_info):
    """No decode reads the metadata row of a request the prefill answers by
    itself, so customized_info the row cannot hold must not abort the request
    or be taken from its response."""
    scheduler = _send_scheduler(capacity)
    req = _send_req("answered-alone", customized_info, bootstrap_host=None)

    scheduler._send_kv(req, 1)

    assert not req.finished()
    assert req.customized_info is customized_info
    req.disagg_kv_sender.abort.assert_not_called()
    req.disagg_kv_sender.send.assert_called_once()
    assert scheduler.disagg_metadata_buffers.get_customized_info(0) is None


@pytest.mark.parametrize("host_indices", [False, True])
def test_send_without_aux_still_carries_the_requests_mamba_slot(host_indices):
    """A PP stage before the last sends the last chunk when its forward ends and
    leaves the aux to the last stage; its own state still rides that send, read
    from the slot the request's row names. A sender that takes host indices gets
    the slot as an async host copy, behind the send's indices event."""
    scheduler = _send_scheduler(4096)
    scheduler.disagg_prefill_bootstrap_queue.kv_manager.kv_args = SimpleNamespace(
        state_types=[StateType.MAMBA], state_sub_pools=[None]
    )
    scheduler.token_to_kv_pool_allocator.state_ids = lambda sub_pool: SimpleNamespace(
        ids=lambda slots: slots
    )
    scheduler.req_to_token_pool.state_sub_pool = "mamba"
    scheduler.req_to_token_pool.req_to_token = torch.tensor([[0], [1]])
    scheduler.req_to_token_pool.req_index_to_mamba_index_mapping = torch.tensor([9, 5])
    req = _send_req("early", None, bootstrap_host="10.0.0.1")
    req.kv = ReqKvInfo(req_pool_idx=1, kv_allocated_len=1)
    if host_indices:
        scheduler.device_module = Mock()
        req.disagg_kv_sender.supports_host_tensor_indices = True
        req.disagg_kv_sender.kv_mgr = SimpleNamespace(
            kv_shard_size=1, enable_all_cp_ranks_for_transfer=False
        )

    with (
        patch.object(scheduler.disagg_metadata_buffers, "set_buf") as set_buf,
        patch("sglang.srt.disaggregation.prefill.async_d2h", wraps=async_d2h) as d2h,
    ):
        scheduler._send_kv(req, 1, first_output_id=None, send_aux=False)

    set_buf.assert_not_called()
    (_, state_indices), kwargs = req.disagg_kv_sender.send.call_args
    assert kwargs["send_aux"] is False
    assert [[int(slot) for slot in entry] for entry in state_indices] == [[5]]
    # The slot, then the KV page: neither is read on the scheduler thread.
    assert [int(call.args[0]) for call in d2h.call_args_list] == (
        [5, 1] if host_indices else []
    )
    assert ("indices_event" in kwargs) is host_indices


class TestPrefillCompleteResult(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_ready_observes_accepted_token_and_speculative_sidecars(self, cache):
        scheduler = _Scheduler()
        scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
        req = _Req()
        req.to_finish = None
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        draft = SimpleNamespace(
            hidden_states=torch.tensor([[1.0, 2.0]]),
            topk_p=torch.tensor([[0.75, 0.25]]),
            topk_index=torch.tensor([[3, 4]]),
            dsa_topk_indices=torch.tensor([[5, 6]]),
        )
        batch = _batch(req)
        batch.spec_info = draft
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=draft
        )
        observed = []

        def ready():
            observed.append(
                (
                    list(req.output_ids),
                    req.hidden_states_tensor.tolist(),
                    req.output_dsa_topk_indices.tolist(),
                    req in scheduler.disagg_prefill_transfer_queue,
                )
            )

        req.disagg_kv_sender.mark_prefill_complete.side_effect = ready
        move([req], scheduler.prefill_launched_reqs)
        scheduler.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(observed, [([11], [1.0, 2.0], [5, 6], True)])
        self.assertTrue(req.pending_bootstrap)
        # The parked request's last send is built here, not at a later poll.
        scheduler.send_kv.assert_called_once_with(req)

    @patch(
        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
        side_effect=_free_req,
    )
    def test_aborted_final_result_never_publishes_ready(self, release):
        scheduler = _Scheduler()
        req = _Req()
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertTrue(req.finished())
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        release.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()

    @patch("sglang.srt.disaggregation.prefill.should_force_retry", return_value=True)
    def test_discarded_attempt_never_publishes_ready(self, force_retry):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None
        retried = []
        scheduler.optimistic_release_and_requeue = lambda r: retried.append(r)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertEqual(retried, [req])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()


class TestEarlySentLastChunkResult(CustomTestCase):
    """SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND: a PP stage may have sent the last chunk
    when its forward ended; the result never waits for it, and every stage holds the
    checkpoint's frees alike whether or not it sent early itself."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    def _process_result(self, early_sent, tree_cache, early_send_on=True):
        scheduler = _Scheduler()
        del scheduler.send_kv  # the real one, over a stub transfer
        scheduler._send_kv = Mock()
        scheduler.kv_checksum_computer = None
        scheduler.disagg_prefill_early_send_on = early_send_on
        scheduler.disagg_prefill_early_send_stats = {"deferred": 0}
        scheduler.disagg_prefill_deferred_frees = {}
        scheduler.tree_cache = tree_cache
        req = _Req()
        req.to_finish = None
        req.extend_end = len(req.origin_input_ids)
        req.pending_bootstrap = False
        req.return_sampling_mask = False
        req.bootstrap_host = "10.0.0.1"
        req.disagg_kv_sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=SimpleNamespace(
                kv_shard_size=1, enable_all_cp_ranks_for_transfer=False
            ),
        )
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        if early_sent:
            scheduler.disagg_prefill_early_sent_rids = {req.rid}
        move([req], scheduler.prefill_launched_reqs)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertIn(req, scheduler.disagg_prefill_transfer_queue)
        # A stage that did not send early sends the last chunk from the result.
        self.assertEqual(scheduler._send_kv.called, not early_sent)
        self.assertFalse(scheduler.disagg_prefill_early_sent_rids)
        return scheduler, req

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_disabled_early_send_keeps_the_regular_cache_checkpoint(self, checkpoint):
        # Non-unified caches fail the startup gate and keep the regular result path.
        cache = Mock(spec=RadixCache)
        scheduler, req = self._process_result(False, cache, early_send_on=False)
        checkpoint.assert_called_once_with(req, cache)
        self.assertEqual(scheduler.disagg_prefill_early_send_stats["deferred"], 0)
        self.assertFalse(scheduler.disagg_prefill_deferred_frees)

    def test_stages_that_disagree_on_early_send_hold_and_free_alike(self):
        # Stage A sent the last chunk early, stage B kept the result path (e.g. a
        # PP-matched decode). Both checkpoint now, hold the dedup's frees, and free
        # them at the same release.
        dup = torch.arange(4)
        state_free = FreeComponentDeviceSlot(
            indices=[torch.tensor([7])], component_type=ComponentType.MAMBA
        )

        # The insert found the prefix, and the state it added pushed an older one
        # past the path cap: free the duplicate pages and the trimmed state's slot.
        def checkpoint(req, tree_cache):
            tree_cache._apply_cache_actions([FreeDeviceKV(indices=[dup]), state_free])

        stages = []
        with patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache", checkpoint):
            for early_sent in (True, False):
                storage = SimpleNamespace(free_token_rows=Mock())
                mamba = Mock()
                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.cache_controller = None
                cache.kv_storage = lambda storage=storage: storage
                cache.components = {ComponentType.MAMBA: mamba}
                scheduler, req = self._process_result(early_sent, cache)
                stages.append((scheduler, req, storage, mamba))
        for scheduler, req, storage, mamba in stages:
            storage.free_token_rows.assert_not_called()
            mamba.apply_component_action.assert_not_called()
            self.assertIn(req, scheduler.disagg_prefill_deferred_frees)
        for scheduler, req, storage, mamba in stages:  # the consensus release
            scheduler._apply_deferred_frees(req)
            storage.free_token_rows.assert_called_once_with(dup, rotation_base=None)
            mamba.apply_component_action.assert_called_once_with(state_free)
            self.assertFalse(scheduler.disagg_prefill_deferred_frees)

    def test_inflight_release_applies_held_frees_before_retiring(self):
        for poll, requested_abort in (
            (KVPoll.Success, False),
            (KVPoll.Failed, False),
            (KVPoll.Failed, True),
        ):
            with (
                self.subTest(poll=poll, requested_abort=requested_abort),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                    return_value=([poll], {0} if requested_abort else set()),
                ),
            ):
                calls = Mock()
                scheduler = _Scheduler()
                scheduler.tree_cache = calls.tree_cache
                scheduler.request_retirer = calls.retirer
                scheduler.handle_inflight_transfer_failure = calls.failure
                scheduler._release_mm_inputs = Mock()
                scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
                scheduler.scheduler_stage_metrics = None
                req = _Req()
                req.pending_bootstrap = False
                req.return_routed_experts = False
                req.finished_reason = FINISH_ABORT()
                req.time_stats.set_prefill_kv_transfer_finish_time = Mock()
                frees = [FreeDeviceKV(indices=[torch.arange(4)])]
                scheduler.disagg_prefill_deferred_frees = {req: frees}
                move([req], scheduler.disagg_prefill_transfer_queue)
                self.assertEqual(
                    scheduler.process_disagg_prefill_transfer_queue(), [req]
                )
                self.assertFalse(scheduler.disagg_prefill_deferred_frees)
                names = [c[0] for c in calls.mock_calls]
                self.assertEqual(
                    names,
                    (["failure"] if poll == KVPoll.Failed else [])
                    + ["tree_cache.apply_deferred_frees", "retirer.release"],
                )
                calls.tree_cache.apply_deferred_frees.assert_called_once_with(frees)
                if poll == KVPoll.Failed:
                    calls.failure.assert_called_once_with(
                        req, requested_abort=requested_abort
                    )

    def test_eviction_runs_outside_a_deferral(self):
        # Eviction frees only unlocked nodes, so it must not join the held frees.
        class _Cache(UnifiedRadixCache):
            def __init__(self):
                self.sinks_seen = []

            @property
            def disable(self):  # read first by the eviction body
                self.sinks_seen.append(self._deferred_free_sink)
                return True

        cache, held = _Cache(), []
        with cache.defer_device_frees(held):
            cache._evict(EvictParams(num_tokens=1))
            self.assertIs(cache._deferred_free_sink, held)
        self.assertEqual(cache.sinks_seen, [None])


class TestReleaseAfterSendsDrain(CustomTestCase):
    """Failed or aborted rows always wait for the transfer worker to drain,
    bounded by one shared timeout per scheduler pass."""

    ROOM = 7

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    def _scheduler_with_chunk_in_flight(self):
        """A request whose room has one chunk dequeued by the transfer worker;
        ``calls`` records the release steps and the chunk's end in order."""
        calls = Mock()
        scheduler = _Scheduler()
        scheduler.tree_cache = calls.tree_cache
        scheduler.request_retirer = calls.retirer
        scheduler.req_to_metadata_buffer_idx_allocator = calls.metadata
        scheduler.feed_watchdog = Mock()
        scheduler.metrics_reporter.enable_metrics = True
        scheduler.metrics_collector = Mock()
        manager = CommonKVManager.__new__(CommonKVManager)
        manager._staging_outstanding = {self.ROOM: 1}
        manager._deferred_ack_poisoned_rooms = set()
        req = _Req()
        req.disagg_kv_sender = sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, self.ROOM
        sender.abort, sender.clear = calls.sender.abort, calls.sender.clear

        def chunk_ends(_interval):
            calls.chunk_ends()
            manager._staging_outstanding[self.ROOM] = 0

        return calls, scheduler, manager, req, chunk_ends

    def test_failed_transfer_frees_after_the_chunk_in_flight(self):
        calls, scheduler, manager, req, chunk_ends = (
            self._scheduler_with_chunk_in_flight()
        )
        scheduler.handle_inflight_transfer_failure = calls.failure
        scheduler._release_mm_inputs = Mock()
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
        scheduler.scheduler_stage_metrics = None
        req.pending_bootstrap = False
        req.finished_reason = FINISH_ABORT()
        frees = [FreeDeviceKV(indices=[torch.arange(4)])]
        scheduler.disagg_prefill_deferred_frees = {req: frees}
        move([req], scheduler.disagg_prefill_transfer_queue)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                return_value=([KVPoll.Failed], set()),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.time.sleep",
                side_effect=chunk_ends,
            ),
        ):
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [req])
            # The failure clears the room, so no later chunk is read; the
            # held frees are pages the chunk in flight may read.
            self.assertEqual(
                [c[0] for c in calls.mock_calls],
                ["failure", "chunk_ends", "tree_cache.apply_deferred_frees"]
                + ["retirer.release", "metadata.free"],
            )
            self.assertFalse(manager.awaits_dequeued_chunk(self.ROOM))
            scheduler.feed_watchdog.assert_called()
            observe = scheduler.metrics_collector.observe_prefill_release_drain
            observe.assert_called_once_with(ANY, "drained")

    def test_aborted_result_frees_after_the_chunk_in_flight(self):
        calls, scheduler, manager, req, chunk_ends = (
            self._scheduler_with_chunk_in_flight()
        )
        with (
            patch(
                "sglang.srt.disaggregation.prefill.time.sleep",
                side_effect=chunk_ends,
            ),
        ):
            self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            # The abort stops the chunks still queued; the metadata row and
            # the KV go once the chunk in flight ended.
            self.assertEqual(
                [c[0] for c in calls.mock_calls],
                [
                    "sender.abort",
                    "sender.clear",
                    "chunk_ends",
                    "metadata.free",
                    "retirer.release",
                ],
            )
            self.assertFalse(manager.awaits_dequeued_chunk(self.ROOM))

    def test_waits_of_one_pass_share_the_timeout(self):
        """Two rooms whose chunk never ends are released in one pass: the second
        release must not stall the scheduler for a timeout of its own."""
        calls, scheduler, manager, req, chunk_ends = (
            self._scheduler_with_chunk_in_flight()
        )
        clock = [0.0]

        def tick(_interval):
            clock[0] += 1
            self.assertLess(clock[0], 10, "waited past the timeout")

        sleeps = Mock(side_effect=tick)
        observe = scheduler.metrics_collector.observe_prefill_release_drain
        with (
            envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.override(3.0),
            patch(
                "sglang.srt.disaggregation.prefill.time",
                SimpleNamespace(monotonic=lambda: clock[0], sleep=sleeps),
            ),
            self.assertLogs("sglang.srt.disaggregation.prefill", "WARNING") as logs,
        ):
            for _ in range(2):
                req.metadata_buffer_index = 7
                self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            self.assertEqual(sleeps.call_count, 3)
            self.assertEqual(
                [c.args for c in observe.call_args_list],
                [(3.0, "timeout"), (0.0, "timeout")],
            )
            # The chunk never ended: the rows are freed as without the wait.
            self.assertTrue(manager.awaits_dequeued_chunk(self.ROOM))
            self.assertEqual(calls.retirer.release.call_count, 2)

            # The next poll of the transfer queue starts a new pass.
            scheduler.scheduler_stage_metrics = None
            scheduler.process_disagg_prefill_transfer_queue()
            sleeps.side_effect = chunk_ends
            req.metadata_buffer_index = 7
            self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            self.assertEqual(observe.call_args.args, (0.0, "drained"))
        self.assertEqual(len(logs.output), 2)
        self.assertIn("with a chunk still in flight", logs.output[0])

    def test_unsettled_send_is_not_waited_for(self):
        calls, scheduler, manager, req, _ = self._scheduler_with_chunk_in_flight()
        # The backend could not tell when the room's send ends: its count stays.
        manager._deferred_ack_targets = {}
        manager.poison_deferred_ack_room(self.ROOM)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.time.sleep",
                side_effect=AssertionError("waited for a count that never clears"),
            ),
            self.assertNoLogs("sglang.srt.disaggregation.prefill", "WARNING"),
        ):
            self.assertTrue(scheduler._retire_aborted_prefill_result(req))
        calls.retirer.release.assert_called_once_with(req, checkpoint=False)
        scheduler.metrics_collector.observe_prefill_release_drain.assert_not_called()

    def test_fake_sender_is_not_waited_for(self):
        """A warmup or health-check request has a fake sender, on the fake
        backend's manager or on a real one whose room number another request
        may be sending under."""
        _, scheduler, manager, req, _ = self._scheduler_with_chunk_in_flight()
        for kv_mgr in (FakeKVManager.__new__(FakeKVManager), manager):
            req.disagg_kv_sender = FakeKVSender(kv_mgr, "host:0", self.ROOM)
            req.metadata_buffer_index = 7
            with (
                self.subTest(manager=type(kv_mgr).__name__),
                patch(
                    "sglang.srt.disaggregation.prefill.time.sleep",
                    side_effect=AssertionError("waited for another sender's chunk"),
                ),
            ):
                self.assertTrue(scheduler._retire_aborted_prefill_result(req))


def _failing_engine():
    """A native engine whose every posted copy fails at once."""
    native = FakeNativeEngine()
    native.on_batch_write = lambda statuses: [
        native.settle(status, failed=True) for status in statuses
    ]
    return native


class TestMoriFailedChunkSettlement(CustomTestCase):
    """A failed MoRI chunk frees its source rows exactly when no write of it
    can still read them: at once when nothing is in flight, after the drain
    when some is, and never when a write's outcome is unknown off RDMA."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        install_mori_stub(cls)

    def _aborted_send(self, mgr, room, *chunks):
        native = mgr.transport._cpp_engine
        sender = open_mori_sender(mgr, room)
        native.on_batch_write = lambda _: sender.abort()
        for chunk in chunks:
            sender.send(np.array(chunk, dtype=np.int32))
        run_mori_transfer_worker(mgr)
        return sender

    def test_a_drain_item_settles_once_when_another_item_poll_raises(self):
        native = FakeNativeEngine()
        mgr = mori_prefill_manager(native)
        first = self._aborted_send(mgr, 7, [1, 2], [3, 4])
        second = self._aborted_send(mgr, 8, [1, 2, 3, 4])
        first_post, second_post = native.statuses
        native.settle(first_post)
        polled = mgr.transport.is_in_progress

        def is_in_progress(handle):
            if handle.transfer_status is second_post:
                raise RuntimeError("injected poll failure")
            return polled(handle)

        with patch.object(mgr.transport, "is_in_progress", is_in_progress):
            for _ in range(2):
                drain_mori_failures(mgr)

        record = first._send_record
        self.assertEqual((record.queued, record.finished), (2, 2))
        self.assertFalse(record.ack_poisoned)
        self.assertTrue(first.source_quiescent())
        self.assertFalse(second.source_quiescent())
        self.assertTrue(second._send_record.ack_poisoned)
        self.assertEqual(
            [settlement.record for settlement in mgr._drain_pending],
            [second._send_record],
        )

    def test_a_failed_chunk_whose_poll_raises_drains_instead_of_settling(self):
        mgr = mori_prefill_manager(FakeNativeEngine())
        with patch.object(
            mgr.transport, "is_in_progress", side_effect=RuntimeError("poll")
        ):
            sender = self._aborted_send(mgr, 7, [1, 2, 3, 4])

        record = sender._send_record
        self.assertFalse(sender.source_quiescent())
        self.assertEqual(mgr._drain_queue.qsize(), 1)
        self.assertEqual((record.ack_poisoned, record.quarantined), (True, False))
        mgr.transport._cpp_engine.settle_all()
        drain_mori_failures(mgr)
        self.assertTrue(sender.source_quiescent())

    def test_only_a_write_of_unknown_outcome_off_rdma_quarantines_the_source(self):
        """A failure before any post frees the rows at once, even off RDMA; a
        write in flight frees them once it settles; XGMI can fail a batch whose
        enqueued prefix still runs, so a failed or ambiguous post off RDMA pins
        them for good."""
        for name, make_engine, rdma_only, broken_peer, at_once, quarantined in (
            ("missing peer, XGMI", FakeNativeEngine, False, "missing", True, False),
            ("aux layout, XGMI", FakeNativeEngine, False, "layout", True, False),
            (
                "accepted then raised, RDMA",
                lambda: FakeNativeEngine(raise_at=1, accepted=True),
                True,
                None,
                False,
                False,
            ),
            (
                "raised, XGMI",
                lambda: FakeNativeEngine(raise_at=1),
                False,
                None,
                False,
                True,
            ),
            ("failed, RDMA", _failing_engine, True, None, True, False),
            ("failed, XGMI", _failing_engine, False, None, False, True),
        ):
            with self.subTest(name):
                native = make_engine()
                mgr = mori_prefill_manager(native, num_layers=2, rdma_only=rdma_only)
                if broken_peer == "missing":
                    mgr.decode_kv_args_table.clear()
                elif broken_peer == "layout":
                    mgr.decode_kv_args_table["decode"].aux_layout_error = "mismatch"
                sender = open_mori_sender(mgr, 7)
                sender.send(np.array([1, 2, 3, 4], dtype=np.int32))
                run_mori_transfer_worker(mgr)

                self.assertEqual(mgr.request_status[7], KVPoll.Failed)
                self.assertEqual(sender.source_quiescent(), at_once)
                native.settle_all()
                drain_mori_failures(mgr)
                self.assertEqual(sender._send_record.quarantined, quarantined)
                self.assertEqual(sender.source_quiescent(), not quarantined)
                self.assertEqual(mgr.has_unquiesced_source_leases(), quarantined)
                self.assertEqual(bool(mgr._live_handles), quarantined)

    def test_a_late_drain_failure_or_poll_error_off_rdma_quarantines_the_source(self):
        """A write the drain holds that then fails or cannot be polled is as
        unsafe as at failure time: off RDMA, XGMI may still run its enqueued
        prefix, so the source stays pinned for good and the drain drops the
        chunk; on RDMA a failed write settles and a poll error retries. Either
        way decode's ABORT is never ACKed."""
        for rdma_only in (False, True):
            for late in ("failed", "unknown"):
                with self.subTest(rdma_only=rdma_only, late=late):
                    native = FakeNativeEngine()
                    mgr = mori_prefill_manager(native, rdma_only=rdma_only)
                    sender = self._aborted_send(mgr, 7, [1, 2, 3, 4])
                    record = sender._send_record
                    mgr._on_abort_notification(
                        AbortNotification(7, "decode-host", 1, 1)
                    )
                    (posted,) = native.statuses
                    self.assertTrue(posted.InProgress())
                    if late == "failed":
                        posted.SetCode(native.codes.ERR_GPU_OP)
                    else:
                        mgr.transport.is_in_progress = Mock(
                            side_effect=RuntimeError("poll")
                        )
                    del posted
                    for _ in range(2):
                        drain_mori_failures(mgr)
                    gc.collect()

                    retrying = rdma_only and late == "unknown"
                    self.assertTrue(record.ack_poisoned)
                    self.assertEqual(record.quarantined, not rdma_only)
                    self.assertEqual(
                        sender.source_quiescent(), rdma_only and late == "failed"
                    )
                    self.assertEqual(
                        [settlement.record for settlement in mgr._drain_pending],
                        [record] if retrying else [],
                    )
                    mgr._send_abort_ack.assert_not_called()
                    if not rdma_only:
                        self.assertEqual(len(mgr._live_handles), 1)
                        self.assertEqual(len(native.statuses), 1)


class _ChunkedReq(FakeReq):
    """A request in the chunked slot with one launched step in flight; only the
    fields the abort and release paths touch."""

    request_finish = Req.request_finish
    clear_requested_finish = Req.clear_requested_finish
    finish_outside_step = Req.finish_outside_step
    to_finish = finished_reason = discard_output_reason = None
    prefill_weight_versions = cache_request_handle = None
    pending_bootstrap = pp_linker_verdict_pending = return_logprob = False

    def __init__(self, sender):
        super().__init__(
            rid="chunked-prefill",
            bootstrap_room=sender.bootstrap_room,
            disagg_kv_sender=sender,
            kv=SimpleNamespace(
                holds_kv=True, holds_mamba=False, retraction_backup=None
            ),
            metadata_buffer_index=7,
            inflight_steps=1,
            output_ids=[],
            weight_version_events=[],
            time_stats=Mock(),
        )

    def finished(self):
        return self.finished_reason is not None


def _list_kind(req):
    return None if req.owner_list is None else req.owner_list.kind


class TestHeldChunkedAbort(CustomTestCase):
    """A chunked prefill aborted with a step in flight is held in PD_RELEASING:
    its rows stay until that step ends too, and the step's late result neither
    releases nor answers it again."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        install_mori_stub(cls)

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology(disaggregation_mode="prefill"))
        world_size = patch.object(torch.distributed, "get_world_size", return_value=1)
        world_size.start()
        self.addCleanup(world_size.stop)

    def _scheduler(self, req):
        sched = Scheduler.__new__(Scheduler)
        sched.enable_unified_cache_external_linker = False
        empty_request_lists(sched)
        move([req], sched.chunked_reqs)
        sched._pending_chunked_abort_req = req
        sched._pending_chunked_abort_reason = None
        sched.attn_cp_cpu_group = sched.attn_tp_cpu_group = object()
        sched.req_to_metadata_buffer_idx_allocator = Mock()
        sched.tree_cache = Mock()
        sched.beam_coordinator = Mock()
        sched.ipc_channels = Mock()
        sched.output_streamer = Mock()
        sched.metrics_reporter = SimpleNamespace(enable_metrics=False)
        sched.mm_receiver = None
        sched.rust_server = None
        sched.scheduler_stage_metrics = None
        sched.sampling_params_pool = idle_sampling_params_pool()
        sched.init_request_retirer()
        return sched

    def test_a_held_chunked_abort_waits_for_its_step_and_ignores_the_late_result(self):
        mgr = mori_prefill_manager(FakeNativeEngine())
        req = _ChunkedReq(open_mori_sender(mgr, 7))
        sched = self._scheduler(req)
        answers = sched.ipc_channels.send_to_tokenizer.send_output

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache") as release_kv,
        ):
            sched.process_pending_chunked_abort()
            self.assertEqual(_list_kind(req), ListKind.PD_RELEASING)
            self.assertEqual(answers.call_count, 1)
            self.assertTrue(req.disagg_kv_sender.source_quiescent())
            sched.process_disagg_prefill_transfer_queue()
            self.assertEqual(_list_kind(req), ListKind.PD_RELEASING)

            self.assertFalse(sched._retire_aborted_prefill_result(req))
            self.assertEqual(answers.call_count, 1)
            release_kv.assert_not_called()

            ScheduleBatch.drop_inflight_step(SimpleNamespace(launched_reqs=(req,)))
            sched.process_disagg_prefill_transfer_queue()

        self.assertIsNone(req.owner_list)
        release_kv.assert_called_once()
        sched.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
