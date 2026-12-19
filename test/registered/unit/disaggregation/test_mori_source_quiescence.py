"""MoRI prefill frees a request's source rows only once its posted writes are
terminal: no failure, drain deadline, room reuse, abort or teardown may free
them, or the registrations under them, earlier."""

import gc
import threading
import time
import weakref
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.messages import AckTarget
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import _send_done, _send_peer
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import mori_stub
from sglang.test.scheduler_test_utils import (
    FakeReq,
    empty_request_lists,
    leaving_retirer,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_TIMEOUT_S = 10.0


class _Status:
    """Stands in for mori.cpp.TransferStatus; the test settles it."""

    def __init__(self):
        self.state = "pending"
        self.settled = threading.Event()

    def InProgress(self):
        return self.state == "pending"

    def Failed(self):
        return self.state == "failed"

    def Message(self):
        return "injected NIC error"

    def Wait(self):
        self.settled.wait()

    def settle(self, state="done"):
        self.state = state
        self.settled.set()


class _Engine:
    """A Mori IOEngine holding only weak references to the statuses it returns,
    so a status lives exactly as long as the prefill side keeps it. The post
    numbered `raise_on_post` raises; earlier copies of that batch_write are
    posted, but their statuses are never returned."""

    def __init__(self, *, raise_on_post=None):
        self.posted = []
        self.deregistered = []
        self.raise_on_post = raise_on_post
        self.on_post = None
        self._uid = 0

    def get_engine_desc(self):
        return SimpleNamespace(key="prefill", pack=lambda: b"")

    def allocate_transfer_uid(self):
        self._uid += 1
        return self._uid

    def batch_write(self, srcs, src_offsets, dsts, dst_offsets, lengths, uids):
        statuses = []
        for _ in srcs:
            if len(self.posted) == self.raise_on_post:
                raise RuntimeError("injected post failure")
            status = _Status()
            statuses.append(status)
            self.posted.append(weakref.ref(status))
            if self.on_post is not None:
                self.on_post()
        return statuses

    def wait_all(self, statuses, *, timeout_ms):
        from mori.io import StatusCode

        deadline = time.monotonic() + timeout_ms / 1000
        for status in statuses:
            status.settled.wait(max(0.0, deadline - time.monotonic()))
        if any(status.Failed() for status in statuses):
            return StatusCode.ERR_RDMA_OP
        if any(status.InProgress() for status in statuses):
            return StatusCode.IN_PROGRESS
        return StatusCode.SUCCESS

    def deregister_memory(self, desc):
        self.deregistered.append(desc)

    def status(self, index):
        return self.posted[index]()

    def settle_all(self, state="done"):
        for ref in self.posted:
            if ref() is not None and ref().InProgress():
                ref().settle(state)


class _MoriTestCase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori import conn as mori_conn
        from sglang.srt.disaggregation.mori import transport as mori_transport
        from sglang.srt.disaggregation.mori.buffers import BufferKeys

        cls.mori_conn = mori_conn
        cls.mori_transport = mori_transport
        cls.BufferKeys = BufferKeys

    def setUp(self):
        super().setUp()
        parallel = get_parallel().override(num_dp_ranks=1, pp_size=1)
        parallel.__enter__()
        self.addCleanup(parallel.__exit__, None, None, None)
        # No process group: the release polls answer as one rank.
        single_rank = patch.object(
            torch.distributed, "is_initialized", return_value=False
        )
        single_rank.start()
        self.addCleanup(single_rank.stop)

    def _manager(
        self, engine, *, num_layers=1, deferred=True, aux_copies=0, num_shards=1
    ):
        """A MoRI prefill manager without sockets, running its transfer worker
        and drain threads over the fake engine."""
        conn = self.mori_conn
        transport = self.mori_transport.MoriTransport(engine=engine)
        mgr = conn.MoriKVManager.__new__(conn.MoriKVManager)
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.enable_deferred_decode_kv_release = deferred
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        mgr.failure_records = {}
        mgr.failure_lock = threading.Lock()
        mgr._staging_outstanding = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._abort_ack_lock = threading.Lock()
        mgr.transfer_lock = threading.Lock()
        mgr._source_lock = threading.Lock()
        mgr._source_leases = {}
        mgr._next_lease_id = 0
        mgr._active_room_lease = {}
        mgr._drain_pending = []
        mgr._submission_local = conn._SubmissionLocal()
        mgr._wait_poll_ms = 1
        mgr._transfer_timeout_ms = 0
        mgr._num_shards = num_shards
        mgr._transfer_queues = [Queue() for _ in range(num_shards)]
        mgr._drain_queue = Queue()
        mgr._worker_threads = []
        mgr._stopped = False
        mgr.server_socket = Mock()
        mgr._zmq_ctx = Mock()
        mgr.transport = transport
        mgr.send_kv_status_message = Mock()
        mgr._send_abort_ack = Mock()
        mgr.kv_shard_size = 1
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.is_dummy_cp_rank = False
        mgr.attn_cp_size = 1
        mgr.is_mla_backend = True
        mgr.is_hybrid_mla_backend = False
        mgr.pp_group = SimpleNamespace(is_last_rank=True)
        mgr.kv_shard_state_peer_only = False
        mgr.aux_writer_tp = (1, 0)
        mgr._send_aux_rdma = True
        mgr.kv_args = SimpleNamespace(
            kv_item_lens=[16] * num_layers, aux_item_lens=[8] * aux_copies
        )
        keys = self.BufferKeys.for_buffers([0] * num_layers, [0] * aux_copies, [])
        mgr._local_keys = keys
        for key in (*keys.kv, *keys.aux):
            transport._registrations[key] = object()
        remote = self.mori_transport.MoriRemoteBuffers(
            {key: object() for key in (*keys.kv, *keys.aux)}
        )
        mgr._peers = {"decode": conn.PeerBuffers(remote=remote, keys=keys)}
        mgr.decode_kv_args_table = {
            "decode": SimpleNamespace(
                engine_key="decode",
                aux_layout_error=None,
                requires_dcp_relayout=False,
                dst_kv_layer_ids=None,
                decode_tp_rank=0,
                decode_tp_size=1,
                dst_aux_mem_descs=[b""] * aux_copies,
                dst_aux_item_lens=[8] * aux_copies,
            )
        }
        mgr._aux_copies = aux_copies
        self._start_threads(mgr, engine)
        return mgr

    def _start_threads(self, mgr, engine):
        self._start_worker(mgr)
        # The drain thread a real prefill manager starts: _drain_loop with source
        # leases, _drain_worker (deferred decode KV release only) before them.
        drain = threading.Thread(
            target=getattr(mgr, "_drain_loop", None) or mgr._drain_worker,
            daemon=True,
        )
        drain.start()
        mgr._drain_thread = drain
        # Holds no reference to the manager: a test may drop it.
        drain_queue = mgr._drain_queue

        def stop():
            engine.settle_all()
            if drain.is_alive():
                drain_queue.put(None)
                drain.join(_TIMEOUT_S)

        self.addCleanup(stop)

    def _start_worker(self, mgr):
        self._workers = []
        for queue in mgr._transfer_queues:
            worker = threading.Thread(
                target=mgr._transfer_worker, args=(queue,), daemon=True
            )
            worker.start()
            self._workers.append((worker, queue))
            self.addCleanup(self._stop_worker, worker, queue)

    @staticmethod
    def _stop_worker(worker, queue):
        if worker.is_alive():
            queue.put(None)
            worker.join(_TIMEOUT_S)

    @staticmethod
    def _transfer_info(mgr, room):
        return SimpleNamespace(
            room=room,
            engine_key="decode",
            required_dst_info_num=1,
            is_dummy=False,
            dst_kv_indices=np.arange(8, dtype=np.int32),
            dst_aux_index=1 if mgr._aux_copies else -1,
            decode_prefix_len=0,
            endpoint="decode-host",
            dst_port=1,
        )

    def _sender(self, mgr, room):
        """A bootstrapped room's sender, as the prefill bootstrap queue opens it."""
        mgr.transfer_infos[room] = {"decode": self._transfer_info(mgr, room)}
        sender = self.mori_conn.MoriKVSender(mgr, "prefill:8998", room)
        mgr.update_status(room, KVPoll.WaitingForInput)
        sender.init(num_kv_indices=2, aux_index=0)
        return sender

    def _send(self, sender):
        sender.send(np.array([3, 4], dtype=np.int32))

    def _abort_on_post(self, engine, sender):
        def abort():
            engine.on_post = None
            sender.abort()

        engine.on_post = abort

    def _finish_worker(self, mgr):
        """Wait until the transfer worker is done with every queued chunk."""
        for worker, queue in self._workers:
            queue.put(None)
            worker.join(_TIMEOUT_S)
            self.assertFalse(worker.is_alive())

    def _wait_for(self, predicate, what):
        deadline = time.monotonic() + _TIMEOUT_S
        while not predicate():
            if time.monotonic() > deadline:
                self.fail(f"timed out waiting for {what}")
            time.sleep(0.001)

    def _collected(self, ref):
        gc.collect()
        return ref() is None


class TestMoriSourceQuiescence(_MoriTestCase):
    def test_abort_mid_submission_stops_posting_and_keeps_handles(self):
        """An abort landing while a chunk is being posted stops the remaining
        layers, and the layers already posted stay referenced until terminal."""
        engine = _Engine()
        mgr = self._manager(engine, num_layers=4)
        sender = self._sender(mgr, 7)
        self._abort_on_post(engine, sender)
        self._send(sender)
        self._finish_worker(mgr)

        self.assertEqual(len(engine.posted), 1)
        gc.collect()
        self.assertIsNotNone(engine.status(0))
        self.assertFalse(sender.source_quiescent())
        engine.settle_all()
        self._wait_for(sender.source_quiescent, "the posted layer to settle")

    def test_submission_throw_keeps_posted_handles_alive_and_pins_source(self):
        """A batch_write that raises after earlier copies were posted must keep
        every status it returned alive, and the copy it may have posted without
        a status pins the source and every page move for good."""
        engine = _Engine(raise_on_post=2)
        mgr = self._manager(engine, deferred=False, aux_copies=2)
        sender = self._sender(mgr, 7)
        peer = _send_peer(sender)
        # A captured log record's traceback would keep the failed frames' handles.
        with patch.object(self.mori_conn.logger, "exception"):
            self._send(sender)
            self._finish_worker(mgr)

        self.assertEqual(
            mgr.send_kv_status_message.call_args.kwargs["status"], KVPoll.Failed
        )
        gc.collect()
        self.assertEqual([ref() is not None for ref in engine.posted], [True, True])
        self.assertFalse(_send_done(peer))
        engine.settle_all()
        self._wait_for(lambda: not mgr._drain_pending, "the posted copies to drain")
        self.assertFalse(_send_done(peer))
        self.assertFalse(sender.source_quiescent())
        self.assertTrue(mgr.has_unquiesced_source_leases())

    def test_page_move_waits_for_its_send_across_failure_and_room_reuse(self):
        """A page move must wait for a send still reading its rows, even once the
        room failed and a new request reopened it with no sends of its own."""
        engine = _Engine()
        mgr = self._manager(engine)
        sender = self._sender(mgr, 7)
        peer = _send_peer(sender)
        self._abort_on_post(engine, sender)
        self._send(sender)
        self._finish_worker(mgr)

        self.assertFalse(_send_done(peer))
        sender.clear()
        self._sender(mgr, 7)
        self.assertEqual(mgr.request_status[7], KVPoll.WaitingForInput)
        self.assertEqual(mgr.send_counts(7), (0, 0))
        self.assertFalse(_send_done(peer))
        engine.settle_all()
        self._wait_for(lambda: _send_done(peer), "the failed send to settle")

    def test_reused_room_keeps_its_count_ack_and_poison_from_an_old_drain(self):
        """A send of an earlier lifecycle of a reopened room settling or failing
        late must not count against, acknowledge or poison the new one, whose
        own transfer still writes decode's pages."""
        engine = _Engine()
        mgr = self._manager(engine)
        first = self._sender(mgr, 7)
        self._abort_on_post(engine, first)
        self._send(first)
        self._finish_worker(mgr)
        first.clear()

        second = self._sender(mgr, 7)
        self._start_worker(mgr)
        self._abort_on_post(engine, second)
        self._send(second)
        self._finish_worker(mgr)
        with mgr._abort_ack_lock:
            mgr.register_deferred_ack_target(
                7, AckTarget(ip="decode-host", port=1, generation=2)
            )
        first_post = engine.posted[0]
        first_post().settle("failed")
        self._wait_for(lambda: self._collected(first_post), "the first drain")

        self.assertEqual(mgr._staging_outstanding.get(7), 1)
        mgr._send_abort_ack.assert_not_called()
        self.assertNotIn(7, mgr._deferred_ack_poisoned_rooms)
        engine.settle_all()
        self._wait_for(lambda: mgr._send_abort_ack.called, "the second ACK")
        self.assertEqual(mgr._send_abort_ack.call_count, 1)

    def _failed_drain_of_cleared_sender(self, mgr, engine):
        """Room 7's first sender, cleared while its one post still drains;
        returns a function failing that post."""
        first = self._sender(mgr, 7)
        self._abort_on_post(engine, first)
        self._send(first)
        self._finish_worker(mgr)
        first.clear()
        first_post = engine.posted[0]

        def fail():
            first_post().settle("failed")
            self._wait_for(lambda: self._collected(first_post), "the first drain")

        return fail

    def test_old_drain_cannot_reclaim_a_room_its_successor_released(self):
        """Once a reopened room's newer lifecycle ended, the older one still
        draining owns nothing: its failure must not poison the room a request
        opening it before its sender exists will inherit."""
        engine = _Engine()
        mgr = self._manager(engine)
        fail_first = self._failed_drain_of_cleared_sender(mgr, engine)
        second = self._sender(mgr, 7)
        self._start_worker(mgr)
        self._abort_on_post(engine, second)
        self._send(second)
        self._finish_worker(mgr)
        second.clear()
        engine.posted[1]().settle()
        self._wait_for(second.source_quiescent, "the second drain")

        mgr._on_transfer(self._transfer_info(mgr, 7))
        fail_first()
        self.assertNotIn(7, mgr._deferred_ack_poisoned_rooms)
        self.assertEqual(mgr.request_status[7], KVPoll.WaitingForInput)

    def test_early_transfer_info_detaches_the_old_drain_from_the_room(self):
        """Decode may reopen a room with its TransferInfo before the new
        sender exists: the old lifecycle still draining must not poison it."""
        engine = _Engine()
        mgr = self._manager(engine)
        fail_first = self._failed_drain_of_cleared_sender(mgr, engine)

        mgr._on_transfer(self._transfer_info(mgr, 7))
        fail_first()
        self.assertNotIn(7, mgr._deferred_ack_poisoned_rooms)
        third = self.mori_conn.MoriKVSender(mgr, "prefill:8998", 7)
        third.init(num_kv_indices=2, aux_index=0)
        self.assertNotIn(7, mgr._deferred_ack_poisoned_rooms)
        self.assertFalse(mgr._staging_outstanding.get(7))

    def test_partial_early_transfer_info_drops_the_dead_lifecycle_ack_state(self):
        """The first of several TransferInfos reopening a room must already drop
        the stopped lifecycle's ACK state, or the new sender inherits it."""
        engine = _Engine()
        mgr = self._manager(engine)
        self._failed_drain_of_cleared_sender(mgr, engine)
        mgr._deferred_ack_poisoned_rooms.add(7)
        mgr._staging_outstanding[7] = 1
        mgr._deferred_ack_targets[7] = [AckTarget(ip="d", port=1, generation=1)]

        info = self._transfer_info(mgr, 7)
        info.required_dst_info_num = 2
        mgr._on_transfer(info)
        self.assertNotIn(7, mgr._deferred_ack_poisoned_rooms)
        self.assertNotIn(7, mgr._staging_outstanding)
        self.assertNotIn(7, mgr._deferred_ack_targets)

    def test_superseded_lease_exits_before_the_new_lifecycle_has_info(self):
        """A stopped lease's chunk reaching submission after a new lifecycle
        reopened the room, before its TransferInfo, stops instead of failing
        and pinning its source for good."""
        mgr = self._manager(_Engine())
        old = mgr.open_source_lease(7)
        mgr.open_source_lease(7)
        mgr.update_status(7, KVPoll.Bootstrapping)
        chunk = SimpleNamespace(
            room=7,
            prefill_kv_indices=np.array([3, 4], dtype=np.int32),
            index_slice=slice(0, 2),
            is_last_chunk=True,
            prefill_aux_index=None,
            state_indices=None,
            num_kv_tokens=None,
        )
        with self.assertRaises(self.mori_conn._SubmissionStopped):
            mgr._submit_transfer_chunk(chunk, old, [])
        self.assertFalse(old.permanently_unsettled)

    def test_teardown_keeps_memory_registered_under_a_live_write(self):
        """A role switch drops the manager right after teardown: memory a write
        may still read stays registered, and its status stays alive."""
        engine = _Engine()
        mgr = self._manager(engine)
        sender = self._sender(mgr, 7)
        self._abort_on_post(engine, sender)
        self._send(sender)
        self._finish_worker(mgr)

        mgr.teardown()
        self.assertEqual(engine.deregistered, [])
        posted = engine.posted[0]
        del mgr, sender
        self.assertFalse(self._collected(posted))


class _Store(dict):
    """PP0's PPConsensusStore, reporting what `calls.collect` returns."""

    def __init__(self, calls):
        super().__init__()
        self.collect = calls.collect


class TestPPSourceReleaseAgreesAcrossAttnTP(_MoriTestCase):
    def test_pp0_forwards_the_decision_its_attn_ranks_agree_on(self):
        """PP stage reports reach each attn TP rank of PP0 at its own pace, so
        PP0 must agree on a decision across them before forwarding it down the
        pipeline, or two TP ranks free different requests."""
        from sglang.srt.disaggregation import prefill as prefill_module

        calls = Mock()
        # This rank already saw both stages ready; a TP peer has not.
        calls.collect.return_value = [1, 1]
        calls.all_reduce.return_value = [0]
        calls.pp_sync.side_effect = lambda decision, *args: decision
        scheduler = object.__new__(Scheduler)
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(request_status=_Store(calls))
        )
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = None
        scheduler.pp_group = scheduler.pp_source_release_send_window = None
        req = SimpleNamespace(rid="r")
        with (
            get_parallel().override(pp_size=2, pp_rank=0),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(prefill_module, "all_reduce_attn_tp_cp", calls.all_reduce),
            patch.object(prefill_module, "pp_sync_polls", calls.pp_sync),
        ):
            decision = scheduler._agree_source_releases_pp([req], [1])

        self.assertEqual(decision, [0])
        self.assertEqual(
            [name for name, *_ in calls.mock_calls],
            ["collect", "all_reduce", "pp_sync"],
        )
        self.assertEqual(calls.all_reduce.call_args.args[0], [1])
        self.assertEqual(calls.pp_sync.call_args.args[0], [0])


class _SchedulerTestCase(_MoriTestCase):
    def _scheduler(self, mgr):
        mode = patch.object(
            Scheduler,
            "disaggregation_mode",
            new_callable=PropertyMock,
            return_value=DisaggregationMode.PREFILL,
        )
        mode.start()
        self.addCleanup(mode.stop)
        scheduler = object.__new__(Scheduler)
        empty_request_lists(scheduler)
        scheduler.collect_inflight_reqs = lambda: set()
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=IndexedReqList(ListKind.PD_BOOTSTRAP),
            room_waiters=IndexedReqList(ListKind.PD_ROOM_WAITERS),
            kv_manager=mgr,
        )
        scheduler.disagg_prefill_deferred_source_releases = IndexedReqList(
            ListKind.PD_RELEASING
        )
        scheduler.request_receiver = object.__new__(SchedulerRequestReceiver)
        object.__setattr__(scheduler.request_receiver, "input_blocker", None)
        scheduler.pause_state = SimpleNamespace(paused=False)
        scheduler.last_batch = None
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])
        scheduler.inflight_steps = []
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_lmcache = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.tree_cache = Mock()
        scheduler.request_retirer = leaving_retirer()
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        scheduler.scheduler_stage_metrics = None
        scheduler.disagg_prefill_release_waited = 0.0
        scheduler.feed_watchdog = Mock()
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler._pending_chunked_abort_req = None
        scheduler._pending_chunked_abort_reason = None
        return scheduler

    def _req(self, rid, sender, index):
        return FakeReq(
            rid=rid,
            disagg_kv_sender=sender,
            metadata_buffer_index=index,
            pending_bootstrap=False,
            finished_reason=None,
            to_finish=None,
            discard_output_reason=None,
            pp_linker_verdict_pending=False,
            return_logprob=False,
            time_stats=SimpleNamespace(trace_ctx=Mock()),
            clear_requested_finish=Mock(),
            finish_outside_step=Mock(),
        )


class TestAbortDefersSourceWithoutStalling(_SchedulerTestCase):
    def test_waiting_and_chunked_abort_answer_now_and_free_once_quiescent(self):
        """A queued or chunked abort answers the client and leaves its queue at
        once; no drain deadline frees its rows or metadata row while a write
        still reads them, the transfer-queue poll does once it settles."""
        engine = _Engine()
        # One shard per room: each send has its own transfer worker.
        mgr = self._manager(engine, num_shards=2)
        scheduler = self._scheduler(mgr)
        waiting = self._req("waiting", self._sender(mgr, 7), 5)
        chunked = self._req("chunked", self._sender(mgr, 8), 6)
        self._send(waiting.disagg_kv_sender)
        self._send(chunked.disagg_kv_sender)
        self._wait_for(lambda: len(engine.posted) == 2, "both posts")
        move([waiting], scheduler.waiting_queue)
        move([chunked], scheduler.chunked_reqs)
        retirer = scheduler.request_retirer
        free = scheduler.req_to_metadata_buffer_idx_allocator.free

        with envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.override(0.0):
            scheduler._abort_waiting(AbortReq(rid="waiting"))
            scheduler._pending_chunked_abort_req = chunked
            scheduler.process_pending_chunked_abort()
            self.assertEqual(retirer.abort.call_count, 2)
            free.assert_not_called()
            retirer.release.assert_not_called()
            scheduler.process_disagg_prefill_transfer_queue()
            free.assert_not_called()

            engine.settle_all()
            self._wait_for(
                lambda: not mgr.has_unquiesced_source_leases(), "both sends to settle"
            )
            scheduler.process_disagg_prefill_transfer_queue()
        self.assertEqual(list(scheduler.disagg_prefill_deferred_source_releases), [])
        self.assertEqual(
            [call.args[0] for call in retirer.release.call_args_list],
            [waiting, chunked],
        )
        self.assertEqual([call.args for call in free.call_args_list], [(5,), (6,)])


class TestHeldSourceBlocksIdle(_SchedulerTestCase):
    def test_held_source_blocks_idle_and_drains_while_paused(self):
        """Rows held for a write keep the scheduler from idling, so no cache
        flush, memory release or role switch runs under it; a paused engine
        still frees them once the write settles, or its flush would never run."""
        engine = _Engine()
        mgr = self._manager(engine)
        scheduler = self._scheduler(mgr)
        req = self._req("waiting", self._sender(mgr, 7), 5)
        self._send(req.disagg_kv_sender)
        self._wait_for(lambda: len(engine.posted) == 1, "the post")
        move([req], scheduler.waiting_queue)
        with envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.override(0.0):
            scheduler._abort_waiting(AbortReq(rid="waiting"))

        with get_context().override_server_args(disable_overlap_schedule=True):
            self.assertFalse(scheduler.is_fully_idle())
            self.assertFalse(scheduler.flush_cache())
            scheduler.tree_cache.reset.assert_not_called()

            scheduler.pause_state.paused = True
            engine.settle_all()
            self._wait_for(lambda: req.disagg_kv_sender.source_quiescent(), "settle")
            scheduler.gracefully_exit = False
            scheduler.increment_scheduler_iterations = Mock()
            scheduler.ingest_requests = Mock()
            scheduler._record_scheduler_state_for_paused_engine = Mock(
                side_effect=lambda: setattr(scheduler, "gracefully_exit", True)
            )
            scheduler.event_loop_normal_disagg_prefill()
            held = scheduler.disagg_prefill_deferred_source_releases
            self.assertEqual(list(held), [])
            self.assertTrue(scheduler.is_fully_idle())


if __name__ == "__main__":
    import unittest

    unittest.main()
