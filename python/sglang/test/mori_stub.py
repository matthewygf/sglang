"""A stand-in for the ``mori`` RDMA package, so its KV connector imports on runners without it."""

import importlib
import sys
import threading
import weakref
from enum import IntEnum
from queue import Empty, Queue
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


class _StatusCode(IntEnum):
    # The members and values of mori.io.StatusCode.
    SUCCESS = 0
    INIT = 1
    IN_PROGRESS = 2
    ERR_INVALID_ARGS = 11
    ERR_NOT_FOUND = 12
    ERR_RDMA_OP = 13
    ERR_BAD_STATE = 14
    ERR_GPU_OP = 15


class _TransferStatus:
    """mori.cpp.TransferStatus, as far as MoriTransport reads it."""

    def __init__(self):
        self.code = _StatusCode.INIT

    def Code(self):
        return self.code

    def SetCode(self, code):
        self.code = _StatusCode(code)

    def Message(self):
        return ""

    def Init(self):
        return self.code == _StatusCode.INIT

    def InProgress(self):
        return self.code == _StatusCode.IN_PROGRESS

    def Failed(self):
        return self.code > _StatusCode.IN_PROGRESS


def mori_stub():
    """A ``sys.modules`` patch standing in for ``mori``, or None when the real
    package imports."""
    try:
        importlib.import_module("mori.cpp")
        importlib.import_module("mori.io")
        return None
    except (ImportError, OSError):
        pass
    package = ModuleType("mori")
    package.__path__ = []
    cpp = ModuleType("mori.cpp")
    cpp.TransferStatus = _TransferStatus
    io = ModuleType("mori.io")
    for name in (
        "BackendType",
        "EngineDesc",
        "IOEngine",
        "IOEngineConfig",
        "MemoryDesc",
        "MemoryLocationType",
        "PollCqMode",
        "RdmaBackendConfig",
    ):
        setattr(io, name, type(name, (), {}))
    io.StatusCode = _StatusCode
    package.cpp, package.io = cpp, io
    return patch.dict(sys.modules, {"mori": package, "mori.cpp": cpp, "mori.io": io})


def install_mori_stub(cls):
    """Patch in ``mori_stub`` for a test class, when ``mori`` does not import."""
    stub = mori_stub()
    if stub is not None:
        stub.start()
        cls.addClassCleanup(stub.stop)


class FakeNativeEngine:
    """A mori.io.IOEngine and its native engine, whose writes the test settles.
    It holds the caller's statuses only weakly, as the NIC holds no Python
    reference. BatchWrite raises on copy ``raise_at`` (counted over all
    batches), after marking it IN_PROGRESS when ``accepted``."""

    def __init__(self, *, raise_at=None, accepted=False, complete_on_wait=False):
        from mori.io import StatusCode

        self._engine = self
        self.codes = StatusCode
        self.raise_at, self.accepted = raise_at, accepted
        # WaitAll completes the writes it waits for, as a healthy NIC would.
        self.complete_on_wait = complete_on_wait
        # Called with a batch's statuses once all are posted.
        self.on_batch_write = None
        self.posted = []
        self.deregistered = []

    def get_engine_desc(self):
        return SimpleNamespace(key="prefill", port=1, pack=lambda: b"")

    def allocate_transfer_uid(self):
        return len(self.posted)

    def deregister_memory(self, desc):
        self.deregistered.append(desc)

    def BatchWrite(self, srcs, src_offsets, dsts, dst_offsets, lengths, statuses, uids):
        for status in statuses:
            raising = len(self.posted) == self.raise_at
            self.posted.append(weakref.ref(status))
            if not raising or self.accepted:
                status.SetCode(self.codes.IN_PROGRESS)
            if raising:
                raise RuntimeError("injected native post failure")
        if self.on_batch_write is not None:
            self.on_batch_write(statuses)

    def wait_all(self, statuses, timeout_ms):
        if self.complete_on_wait:
            self.settle_all()
        codes = [status.Code() for status in statuses]
        for code in codes:
            if code not in (self.codes.SUCCESS, self.codes.IN_PROGRESS):
                return code
        if self.codes.IN_PROGRESS in codes:
            return self.codes.IN_PROGRESS
        return self.codes.SUCCESS

    @property
    def statuses(self):
        """The posted statuses still alive."""
        return [s for s in (ref() for ref in self.posted) if s is not None]

    def settle(self, status, *, failed=False):
        status.SetCode(self.codes.ERR_RDMA_OP if failed else self.codes.SUCCESS)

    def settle_all(self):
        for status in self.statuses:
            if status.InProgress():
                self.settle(status)


def mori_prefill_manager(native, *, num_layers=1, rdma_only=True):
    """A MoRI prefill manager over ``native`` without sockets or threads; the
    test runs its transfer worker and drain with the helpers below."""
    from sglang.srt.disaggregation.common.utils import FastQueue
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.disaggregation.mori import conn
    from sglang.srt.disaggregation.mori.buffers import BufferKeys
    from sglang.srt.disaggregation.mori.transport import (
        MoriRemoteBuffers,
        MoriTransport,
    )

    mgr = conn.MoriKVManager.__new__(conn.MoriKVManager)
    for name in (
        "request_status transfer_infos req_to_decode_prefix_len failure_records "
        "_staging_outstanding _deferred_ack_targets"
    ).split():
        setattr(mgr, name, {})
    for name in "failure_lock _status_lock transfer_lock _source_lock".split():
        setattr(mgr, name, threading.Lock())
    mgr.__dict__.update(
        disaggregation_mode=DisaggregationMode.PREFILL,
        enable_deferred_decode_kv_release=True,
        _deferred_ack_poisoned_rooms=set(),
        _live_handles=set(),
        _unquiesced_records=set(),
        _ack_poisoned_records=set(),
        _drain_pending=[],
        _drain_queue=Queue(),
        _drain_thread=None,
        _submission_local=conn._SubmissionLocal(),
        _wait_poll_ms=1,
        _transfer_timeout_ms=0,
        _num_shards=1,
        _transfer_queues=[FastQueue()],
        _worker_threads=[],
        server_socket=Mock(),
        _zmq_ctx=Mock(),
        transport=MoriTransport(engine=native, rdma_only=rdma_only),
        send_kv_status_message=Mock(),
        _send_abort_ack=Mock(),
        enable_all_cp_ranks_for_transfer=False,
        is_dummy_cp_rank=False,
        attn_cp_size=1,
        is_mla_backend=True,
        kv_args=SimpleNamespace(kv_item_lens=[16] * num_layers, aux_item_lens=[]),
        _local_keys=BufferKeys.for_buffers([0] * num_layers, [], []),
    )
    for key in mgr._local_keys.kv:
        mgr.transport._registrations[key] = object()
    remote = MoriRemoteBuffers({key: object() for key in mgr._local_keys.kv})
    mgr._peers = {"decode": conn.PeerBuffers(remote=remote, keys=mgr._local_keys)}
    mgr.decode_kv_args_table = {
        "decode": SimpleNamespace(
            engine_key="decode",
            aux_layout_error=None,
            requires_dcp_relayout=False,
            dst_kv_layer_ids=None,
        )
    }
    return mgr


def open_mori_sender(mgr, room):
    """A bootstrapped room's sender, as the prefill bootstrap queue opens it."""
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.mori.conn import MoriKVSender
    from sglang.srt.runtime_context import get_parallel

    mgr.transfer_infos[room] = {
        "decode": SimpleNamespace(
            room=room,
            engine_key="decode",
            is_dummy=False,
            dst_kv_indices=np.arange(8, dtype=np.int32),
            dst_aux_index=-1,
            decode_prefix_len=0,
            endpoint="decode-host",
            dst_port=1,
        )
    }
    with get_parallel().override(num_dp_ranks=1):
        sender = MoriKVSender(mgr, "prefill:8998", room)
    mgr.update_status(room, KVPoll.WaitingForInput)
    sender.init(num_kv_indices=4, aux_index=0)
    return sender


def run_mori_transfer_worker(mgr):
    """Run the shard worker on this thread over every chunk queued so far."""
    (queue,) = mgr._transfer_queues
    queue.put(None)
    mgr._transfer_worker(queue)


def drain_mori_failures(mgr):
    """One drain pass on this thread over every chunk handed to the drain."""
    while True:
        try:
            mgr._drain_pending.append(mgr._drain_queue.get_nowait())
        except Empty:
            break
    mgr._poll_drain_items()
