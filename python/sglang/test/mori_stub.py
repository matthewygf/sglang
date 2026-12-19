"""A stand-in for the ``mori`` RDMA package, so its KV connector imports on runners without it."""

import importlib
import sys
import threading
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
    """mori.cpp.TransferStatus: a code and message the engine sets."""

    def __init__(self):
        self._code = _StatusCode.INIT
        self._message = ""

    def Code(self):
        return self._code

    def SetCode(self, code):
        self._code = _StatusCode(code)

    def Message(self):
        return self._message

    def SetMessage(self, message):
        self._message = message

    def Init(self):
        return self._code == _StatusCode.INIT

    def InProgress(self):
        return self._code == _StatusCode.IN_PROGRESS

    def Succeeded(self):
        return self._code == _StatusCode.SUCCESS

    def Failed(self):
        return self._code > _StatusCode.IN_PROGRESS


class _IOEngine:
    """mori.io.IOEngine's wrappers over its native engine ``_engine``."""

    def get_engine_desc(self):
        return self._engine.GetEngineDesc()

    def allocate_transfer_uid(self):
        return self._engine.AllocateTransferUniqueId()

    def deregister_memory(self, mem_desc):
        return self._engine.DeregisterMemory(mem_desc)

    def wait_all(self, statuses, timeout_ms=-1):
        return self._engine.WaitAll(statuses, timeout_ms)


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
        "IOEngineConfig",
        "MemoryDesc",
        "MemoryLocationType",
        "PollCqMode",
        "RdmaBackendConfig",
    ):
        setattr(io, name, type(name, (), {}))
    io.IOEngine = _IOEngine
    io.StatusCode = _StatusCode
    package.cpp, package.io = cpp, io
    return patch.dict(sys.modules, {"mori": package, "mori.cpp": cpp, "mori.io": io})


class FakeNativeEngine:
    """A native Mori engine whose posts the test settles. BatchWrite fills the
    caller's statuses as the RDMA backend does: IN_PROGRESS before posting a
    copy, so a copy it raised on before posting stays INIT."""

    def __init__(self, *, raise_at_copy=None, complete_on_wait=False):
        from mori.io import StatusCode

        self.status_code = StatusCode
        self.batch_writes = []
        self.deregistered = []
        # The index, over every batch write's copies, of the copy to raise on.
        self.raise_at_copy = raise_at_copy
        self._num_copies = 0
        # The NIC completes the writes a WaitAll waits for, and only those.
        self.complete_on_wait = complete_on_wait
        # Called with the statuses after the posts, before BatchWrite returns.
        self.on_batch_write = None
        self._uid = 0
        self._settled = threading.Condition()

    def GetEngineDesc(self):
        return SimpleNamespace(key="prefill", pack=lambda: b"")

    def AllocateTransferUniqueId(self):
        self._uid += 1
        return self._uid

    def BatchWrite(self, srcs, src_offsets, dsts, dst_offsets, lengths, statuses, uids):
        self.batch_writes.append(list(statuses))
        for status in statuses:
            self._num_copies += 1
            if self._num_copies - 1 == self.raise_at_copy:
                raise RuntimeError("injected native post failure")
            status.SetCode(self.status_code.IN_PROGRESS)
        if self.on_batch_write is not None:
            self.on_batch_write(statuses)

    def WaitAll(self, statuses, timeout_ms):
        if self.complete_on_wait:
            for status in statuses:
                if status.InProgress():
                    self.settle(status)
        with self._settled:
            self._settled.wait_for(
                lambda: not any(status.InProgress() for status in statuses),
                timeout=timeout_ms / 1000,
            )
        for status in statuses:
            code = status.Code()
            if code not in (self.status_code.SUCCESS, self.status_code.IN_PROGRESS):
                return code
        if any(status.InProgress() for status in statuses):
            return self.status_code.IN_PROGRESS
        return self.status_code.SUCCESS

    def DeregisterMemory(self, desc):
        self.deregistered.append(desc)

    @property
    def statuses(self):
        return [status for batch in self.batch_writes for status in batch]

    def settle(self, status, *, failed=False):
        with self._settled:
            if failed:
                status.SetMessage("injected NIC error")
            status.SetCode(
                self.status_code.ERR_RDMA_OP if failed else self.status_code.SUCCESS
            )
            self._settled.notify_all()

    def settle_all(self):
        for status in self.statuses:
            if status.InProgress():
                self.settle(status)


class UnownedMoriEngine:
    """A mori.io engine of no known backend, whose batch_write makes the
    statuses inside and raises after posting some."""

    def get_engine_desc(self):
        return SimpleNamespace(key="prefill", pack=lambda: b"")

    def allocate_transfer_uid(self):
        return 1

    def batch_write(self, *args):
        raise RuntimeError("injected post failure")


def mori_io_engine(native):
    """A mori.io.IOEngine over ``native``, as MoriTransport.create() makes."""
    from mori.io import IOEngine

    engine = object.__new__(IOEngine)
    engine._engine = native
    return engine


def mori_prefill_manager(engine, *, num_layers=1, deferred=True):
    """A MoRI prefill manager without sockets or threads over ``engine``, a
    FakeNativeEngine or a mori.io-like engine; the test runs its transfer
    worker and drain through the helpers below."""
    from sglang.srt.disaggregation.common.utils import FastQueue
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.disaggregation.mori import conn
    from sglang.srt.disaggregation.mori.buffers import BufferKeys
    from sglang.srt.disaggregation.mori.transport import (
        MoriRemoteBuffers,
        MoriTransport,
    )

    if isinstance(engine, FakeNativeEngine):
        engine = mori_io_engine(engine)
    transport = MoriTransport(engine=engine, rdma_only=True)
    mgr = conn.MoriKVManager.__new__(conn.MoriKVManager)
    mgr.disaggregation_mode = DisaggregationMode.PREFILL
    mgr.enable_deferred_decode_kv_release = deferred
    mgr.deferred_bootstrap = None
    mgr.request_status = {}
    mgr.transfer_infos = {}
    mgr.req_to_decode_prefix_len = {}
    mgr.failure_records = {}
    mgr.failure_lock = threading.Lock()
    mgr._status_lock = threading.Lock()
    mgr._staging_lock = threading.Lock()
    mgr._staging_outstanding = {}
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr.transfer_lock = threading.Lock()
    mgr._source_lock = threading.Lock()
    mgr._live_handles = set()
    mgr._unquiesced_records = set()
    mgr._ack_poisoned_records = set()
    mgr._drain_pending = []
    mgr._drain_queue = Queue()
    mgr._drain_thread = None
    mgr._submission_local = conn._SubmissionLocal()
    mgr._wait_poll_ms = 1
    mgr._transfer_timeout_ms = 0
    mgr._num_shards = 1
    mgr._transfer_queues = [FastQueue()]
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
    mgr.kv_args = SimpleNamespace(kv_item_lens=[16] * num_layers, aux_item_lens=[])
    keys = BufferKeys.for_buffers([0] * num_layers, [], [])
    mgr._local_keys = keys
    for key in keys.kv:
        transport._registrations[key] = object()
    remote = MoriRemoteBuffers({key: object() for key in keys.kv})
    mgr._peers = {"decode": conn.PeerBuffers(remote=remote, keys=keys)}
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
        sender = MoriKVSender(
            mgr=mgr, bootstrap_addr="prefill:8998", bootstrap_room=room
        )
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
            item = mgr._drain_queue.get_nowait()
        except Empty:
            break
        mgr._drain_pending.append(item)
    mgr._poll_drain_items()
