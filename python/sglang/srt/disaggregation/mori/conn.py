from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
import uuid
from queue import Empty, Queue
from typing import Dict, List, Optional, Sequence, Set, Tuple

import msgspec
import numpy as np
import numpy.typing as npt
import zmq

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
    SendRecord,
)
from sglang.srt.disaggregation.common.header import has_wire_header
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AckTarget,
    Inbound,
    KvStatus,
    WireAuxData,
    WireRegister,
    WireTransfer,
)
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    FastQueue,
    TransferKVChunk,
    build_dcp_token_transfer_plan,
    group_concurrent_contiguous,
    run_on_device,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mori.buffers import (
    BufferKeys,
    BufferKind,
    MoriBufferKey,
    copy_ranges,
)
from sglang.srt.disaggregation.mori.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mori.transport import (
    MoriHandle,
    MoriRemoteBuffers,
    MoriTransport,
    _MoriNativeWriteError,
)
from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy
from sglang.srt.disaggregation.mori.wire import v1 as mori_v1
from sglang.srt.disaggregation.mori.wire.legacy import (
    AuxData,
    DecodeInbound,
    PrefillInbound,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.srt.disaggregation.utils import (
    align_window_tails,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    is_elided_entry,
    resolve_dcp_dst_entry_indices,
)
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

logger = logging.getLogger(__name__)


def _normalize_state_indices_per_component(
    state_indices: Optional[List],
) -> Optional[List[Optional[npt.NDArray[np.int32]]]]:
    if state_indices is None:
        return None
    out: List[Optional[npt.NDArray[np.int32]]] = []
    for entry in state_indices:
        if entry is None:
            out.append(None)
        else:
            out.append(np.asarray(entry, dtype=np.int32).ravel())
    return out


@dataclasses.dataclass
class TPSliceConfig:
    page_size: int
    src_item_len: int
    dst_item_len: int
    bytes_per_token_src: int
    bytes_per_token_dst: int
    src_head_slice_offset: int
    dst_head_slice_offset: int
    heads_bytes_per_token_to_send: int


@dataclasses.dataclass(frozen=True)
class GroupedIndexPlan:
    src_starts: List[int]
    dst_starts: List[int]
    counts: List[int]

    @classmethod
    def from_groups(
        cls, src_groups: List[List[int]], dst_groups: List[List[int]]
    ) -> GroupedIndexPlan:
        if len(src_groups) != len(dst_groups):
            raise ValueError("Source and destination groups must have the same length")
        return cls(
            src_starts=[int(group[0]) for group in src_groups],
            dst_starts=[int(group[0]) for group in dst_groups],
            counts=[len(group) for group in src_groups],
        )

    @classmethod
    def from_indices(
        cls,
        src_indices: npt.NDArray[np.int64],
        dst_indices: npt.NDArray[np.int64],
    ) -> GroupedIndexPlan:
        if src_indices.size != dst_indices.size:
            raise ValueError("Source and destination indices must have the same length")
        if src_indices.size == 0:
            return cls([], [], [])
        breaks = (
            np.flatnonzero((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))
            + 1
        )
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [src_indices.size]))
        return cls(
            src_starts=src_indices[starts].tolist(),
            dst_starts=dst_indices[starts].tolist(),
            counts=(ends - starts).tolist(),
        )

    def materialize(self, item_len: int) -> npt.NDArray[np.uint64]:
        return copy_ranges(
            (src * item_len, dst * item_len, count * item_len)
            for src, dst, count in zip(self.src_starts, self.dst_starts, self.counts)
        )


@dataclasses.dataclass(frozen=True)
class TransferTarget:
    info: TransferInfo
    peer_info: KVArgsRegisterInfo


class PeerBuffers(msgspec.Struct, frozen=True):
    """A decode peer as imported from its registration: the transport's handle
    and the keys of its buffers."""

    remote: MoriRemoteBuffers
    keys: BufferKeys


# Arbitrary; the drain thread polls only while a failed chunk's writes settle.
_DRAIN_POLL_S = 0.001
# Write states whose writes may still read the source.
_UNSETTLED = ("in_progress", "unknown")

# What a teardown under a live write, worker or drain left behind: the NIC may
# still touch the registered memory, so none of it is ever freed.
_LEAKED_ON_TEARDOWN: List[tuple] = []


class _MoriSendRecord(SendRecord):
    """One sender lifecycle's sends, kept until no write of them can still read
    its rows, also once its room failed, was cleared or reopened."""

    __slots__ = (
        "room",
        "stopped",
        "retired",
        "quarantined",
        "ack_poisoned",
        "pending_acks",
    )

    def __init__(self, room: int) -> None:
        super().__init__()
        self.room = room
        # Post nothing more: the sender ended, its room failed or reopened.
        self.stopped = False
        # The sender let go of it; only its unsettled writes still hold it.
        self.retired = False
        # A write may be in flight with no status to prove it done.
        self.quarantined = False
        # A write failed or may be in flight, so no ABORT of the room is ACKed.
        self.ack_poisoned = False
        self.pending_acks: List[_PendingAbortAck] = []

    @property
    def is_quiescent(self) -> bool:
        return not self.quarantined and self.finished >= self.queued


class _PendingAbortAck:
    """An ABORT's ACK, held until every send record of its room that was live
    at the ABORT quiesces; a poisoned one is never sent."""

    __slots__ = ("room", "target", "remaining", "poisoned")

    def __init__(self, room: int, target: AckTarget, remaining: Set[_MoriSendRecord]):
        self.room = room
        self.target = target
        self.remaining = remaining
        self.poisoned = False


class _ChunkSettlement:
    """A dequeued chunk's handles; finishes the chunk in its send record once."""

    __slots__ = ("record", "handles", "settled")

    def __init__(self, record: _MoriSendRecord):
        self.record = record
        self.handles: List[MoriHandle] = []
        self.settled = False


class _SubmissionStopped(Exception):
    """The chunk's record or the manager stopped before the next post."""


class _SubmissionLocal(threading.local):
    """The settlement of the chunk this thread is submitting; None outside one."""

    settlement: Optional[_ChunkSettlement] = None


class MoriKVManager(CommonKVManager):
    # Implements teardown() below, so runtime PD role switching is supported.
    supports_role_switch = True
    # The ABORT ack is held until the transfer worker or drainer quiesces the room.
    supports_deferred_decode_kv_release = True
    tracks_source_leases = True

    # The bootstrap socket carries several message kinds, so the status message
    # is tagged. Mori has always shipped the failure reason with it.
    kv_status_msg_tag = mori_legacy.GUARD
    kv_status_msg_carries_reason = True
    supported_versions = {0: (0, 0), 1: (1, 1)}
    wire_bodies = mori_v1.BODIES

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.init_engine()
        self._local_keys = BufferKeys.for_buffers(
            self.kv_args.kv_data_ptrs,
            self.kv_args.aux_data_ptrs,
            self.kv_args.state_data_ptrs,
        )
        # Prefill only: decode peers by engine key.
        self._peers: Dict[str, PeerBuffers] = {}
        # Prefill control thread only: the engine key each decode rank (host, port)
        # registered in hv1, whose messages name the rank by that address.
        self._peer_engines: Dict[Tuple[str, int], str] = {}
        self.transfer_lock = threading.Lock()
        self._submission_local = _SubmissionLocal()
        self._zmq_ctx = zmq.Context()
        # Set by teardown() to make worker threads exit (PoC: P<->D role switch).
        self._stopped = False
        self._worker_threads: List[threading.Thread] = []
        # Leaf lock over the send records' counts and flags, the handle and
        # record sets below and held ABORT ACKs; held over no ZMQ or RDMA call.
        self._source_lock = threading.Lock()
        # Every handle the engine may write under, from before its post until
        # it settles; a teardown under a live write leaks this very set.
        self._live_handles: Set[MoriHandle] = set()
        # Send records with a queued chunk not yet settled, or quarantined.
        self._unquiesced_records: Set[_MoriSendRecord] = set()
        # ACK-poisoned records until their room's next lifecycle binds.
        self._ack_poisoned_records: Set[_MoriSendRecord] = set()
        self._drain_thread: Optional[threading.Thread] = None
        # Drain thread only: failed chunks with a write not yet settled.
        self._drain_pending: List[_ChunkSettlement] = []
        self._send_aux_rdma = envs.SGLANG_MORI_SEND_AUX_RDMA.get()
        self._register_local_buffers()
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._num_shards = max(1, envs.SGLANG_MORI_TRANSFER_SHARDS.get())
            self._transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(self._num_shards)
            ]
            self._wait_poll_ms = envs.SGLANG_MORI_WAIT_POLL_MS.get()
            self._transfer_timeout_ms = envs.SGLANG_MORI_TRANSFER_TIMEOUT_MS.get()
            self._drain_queue: Queue[Optional[_ChunkSettlement]] = Queue()
            for shard, queue in enumerate(self._transfer_queues):
                # Track the thread so teardown() can join it: otherwise every
                # P->D->P flip that re-enters PREFILL leaks _num_shards threads
                # (each parked forever in FastQueue.get()).
                # Bind to this rank's device: _transfer_worker makes device calls
                # (wait_event.synchronize()) that would otherwise use device 0.
                t = threading.Thread(
                    target=run_on_device,
                    args=(self.kv_args.gpu_id, self._transfer_worker, queue),
                    daemon=True,
                    name=(
                        f"mori-xfer-dp{self.system_dp_rank}-"
                        f"tp{self.attn_tp_rank}-s{shard}"
                    ),
                )
                t.start()
                self._worker_threads.append(t)
            # Parked until a failed chunk leaves a write in flight; it alone keeps
            # that write's handles until they settle.
            self._drain_thread = threading.Thread(
                target=run_on_device,
                args=(self.kv_args.gpu_id, self._drain_loop),
                daemon=True,
                name=f"mori-drain-dp{self.system_dp_rank}-tp{self.attn_tp_rank}",
            )
            self._drain_thread.start()
            self._start_bootstrap_thread()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self._start_decode_thread()
            self._start_heartbeat_checker_thread()

    def init_engine(self) -> None:
        self.local_ip = get_local_ip_auto()
        engine_key = (
            f"io-{self.disaggregation_mode.value}-"
            f"dp{self.system_dp_rank}-tp{self.attn_tp_rank}-"
            f"pid{os.getpid()}-{self.local_ip}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        self.transport = MoriTransport.create(
            engine_key=engine_key,
            host=self.local_ip,
            ib_device=self.kv_args.ib_device,
            init_timeout_s=envs.SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT.get(),
        )

    def _register_local_buffers(self) -> None:
        keyed_ptrs = self._local_keys.pair(
            self.kv_args.kv_data_ptrs,
            self.kv_args.aux_data_ptrs,
            self.kv_args.state_data_ptrs,
        )
        lens = dict(
            self._local_keys.pair(
                self.kv_args.kv_data_lens,
                self.kv_args.aux_data_lens,
                self.kv_args.state_data_lens,
            )
        )
        for key, ptr in keyed_ptrs:
            if lens[key] == 0 and key.kind != BufferKind.STATE:
                # Only a state buffer may be empty: peers accept a None slot only in
                # the state list of the registration message.
                raise ValueError(f"MoRI cannot register a zero-length buffer {key!r}")
            self.transport.register(
                key=key,
                ptr=ptr,
                length=lens[key],
                device=-1 if key.kind == BufferKind.AUX else self.kv_args.gpu_id,
            )

    # ===== Send records =====

    def bind_sender_record(self, room: int) -> _MoriSendRecord:
        """A new sender lifecycle's record of the room; earlier lifecycles'
        records stop and no longer poison the room's ABORT ACKs."""
        record = _MoriSendRecord(room)
        with self._status_lock:
            if self._send_records is None:
                self._send_records = {}
            self._send_records[room] = record
            with self._source_lock:
                for old in (*self._unquiesced_records, *self._ack_poisoned_records):
                    if old.room == room:
                        old.stopped = old.retired = True
                self._ack_poisoned_records = {
                    old for old in self._ack_poisoned_records if old.room != room
                }
        return record

    def forget_send_record(self, record: _MoriSendRecord) -> None:
        """Drop the room's record if it is still this one."""
        with self._status_lock:
            if (self._send_records or {}).get(record.room) is record:
                del self._send_records[record.room]

    def has_unquiesced_source_leases(self) -> bool:
        with self._source_lock:
            return bool(self._unquiesced_records)

    def quarantined_source_lease_count(self) -> int:
        with self._source_lock:
            return sum(record.quarantined for record in self._unquiesced_records)

    def awaits_dequeued_chunk(self, bootstrap_room: int) -> bool:
        # A quarantined record never settles, so it is not waited for.
        with self._source_lock:
            return any(
                record.room == bootstrap_room and not record.quarantined
                for record in self._unquiesced_records
            )

    def _record_halted(self, record: _MoriSendRecord) -> bool:
        """Whether the chunk's record may post no more: stopped, or its room
        failed or cleared, which stops it so its later chunks skip too."""
        if self._stopped or record.stopped:
            return True
        if not self._should_skip_transfer(record.room):
            return False
        with self._source_lock:
            record.stopped = True
        return True

    def _conclude_for_record(
        self,
        record: _MoriSendRecord,
        status: KVPoll,
        failure_reason: Optional[str] = None,
    ) -> None:
        """conclude_transfer for the record's room, if it is still the room's
        record: a stale lifecycle's worker never touches a reopened room."""
        room = record.room
        with self._status_lock:
            owned = (self._send_records or {}).get(room) is record
            if not owned or room not in self.request_status:
                return
            status, failure_reason = self._resolve_conclusion(
                room, status, failure_reason
            )
            targets = self._room_notify_targets(room)
            notification = self._update_status_locked(room, status)
            # As in conclude_transfer: a failure that won the race owns decode's
            # notification.
            if (
                status == KVPoll.Success
                and self.deferred_bootstrap is not None
                and not self.deferred_bootstrap.conclude(room)
            ):
                notification = self._update_status_locked(room, KVPoll.Failed)
                targets = []
        self._notify_bootstrap(room, notification)
        self.send_kv_status_message(
            targets=targets,
            bootstrap_room=room,
            status=status,
            failure_reason=failure_reason,
        )

    # ===== Transfer worker and failure drain =====

    def _transfer_worker(self, queue: FastQueue) -> None:
        while True:
            kv_chunk = queue.get()
            # teardown() pushes a None sentinel to unblock get() and stop the
            # worker: FastQueue.get() blocks indefinitely, so checking _stopped
            # alone can never wake a parked worker during a role switch.
            if kv_chunk is None:
                break
            try:
                self._process_transfer_chunk(kv_chunk)
            except Exception:
                logger.exception(
                    "Mori transfer worker failed for room %s", kv_chunk.room
                )

    def _process_transfer_chunk(self, kv_chunk: TransferKVChunk) -> None:
        settlement = _ChunkSettlement(kv_chunk.send_record)
        try:
            self._transfer_chunk(kv_chunk, settlement)
        except _SubmissionStopped:
            self._fail_chunk(settlement, failure_reason=None)
        except _MoriNativeWriteError as exc:
            logger.exception("Mori transfer post failed for room %s", kv_chunk.room)
            self._fail_chunk(
                settlement,
                failure_reason=f"Transfer submission failed: {exc}",
                ambiguous=not exc.proven_no_untracked,
            )
        except Exception as exc:
            logger.exception("Mori transfer failed for room %s", kv_chunk.room)
            self._fail_chunk(
                settlement, failure_reason=f"transfer worker raised: {exc!r}"
            )

    def _transfer_chunk(
        self, kv_chunk: TransferKVChunk, settlement: _ChunkSettlement
    ) -> None:
        """Post the chunk and wait for its writes on this shard worker; only a
        failure, stop or SLA expiry hands a write still in flight to the drain."""
        record = settlement.record
        if not self._record_halted(record) and kv_chunk.wait_event is not None:
            kv_chunk.wait_event.synchronize()
        if self._record_halted(record):
            self._settle_chunk_once(settlement)
            return
        self._submit_transfer_chunk(kv_chunk, settlement)
        failure_reason = self._wait_transfer_completion(settlement.handles, record)
        if failure_reason is not None or not all(
            self.transport.status(handle).status is Status.DONE
            for handle in settlement.handles
        ):
            self._fail_chunk(settlement, failure_reason=failure_reason)
            return
        # Before Success: a scheduler that sees it must find the source settled.
        self._settle_chunk_once(settlement)
        if kv_chunk.is_last_chunk and not self._record_halted(record):
            self._conclude_for_record(record, KVPoll.Success)

    def _submit_transfer_chunk(
        self, kv_chunk: TransferKVChunk, settlement: _ChunkSettlement
    ) -> None:
        local = self._submission_local
        local.settlement = settlement
        try:
            self._submit_kv_transfer(
                kv_chunk.room,
                kv_chunk.prefill_kv_indices,
                kv_chunk.index_slice,
                kv_chunk.is_last_chunk,
                aux_index=kv_chunk.prefill_aux_index,
                state_indices=kv_chunk.state_indices,
                num_kv_tokens=kv_chunk.num_kv_tokens,
            )
        finally:
            local.settlement = None

    def _admit_handles(self, handles: Sequence[MoriHandle]) -> None:
        """Pin a batch's handles to the chunk before the engine may post them;
        a stopped record or manager posts nothing more."""
        settlement = self._submission_local.settlement
        with self._source_lock:
            self._live_handles.update(handles)
            settlement.handles.extend(handles)
            stopped = self._stopped or settlement.record.stopped
        if stopped:
            raise _SubmissionStopped()

    def _fail_chunk(
        self,
        settlement: _ChunkSettlement,
        *,
        failure_reason: Optional[str],
        ambiguous: bool = False,
    ) -> None:
        """Stop the chunk's record and tell decode of a failure; settle the
        chunk now, or once the drain sees its writes in flight settle. A write
        of unknown outcome off RDMA quarantines the record for good: an
        ambiguous post may have left a write without a handle, and XGMI may
        fail a batch whose enqueued prefix still runs."""
        record = settlement.record
        # Polled before _source_lock: no native call runs under it.
        states = [self._write_state(handle) for handle in settlement.handles]
        unsafe = ambiguous or "failed" in states or "unknown" in states
        quarantine = unsafe and not self.transport.rdma_only
        with self._source_lock:
            newly_stopped = not record.stopped
            record.stopped = True
            record.quarantined |= quarantine
            if unsafe:
                self._poison_record_locked(record)
        if newly_stopped and failure_reason is not None:
            self._conclude_for_record(record, KVPoll.Failed, failure_reason)
        if quarantine:
            logger.critical(
                "Mori write of room %s may be in flight untracked; its source "
                "rows stay pinned and its RDMA memory stays registered.",
                record.room,
            )
        elif any(state in _UNSETTLED for state in states):
            self._drain_queue.put(settlement)
        else:
            self._settle_chunk_once(settlement)

    def _write_state(self, handle: MoriHandle) -> str:
        """One of "in_progress", "unposted", "failed", "done", or "unknown"
        when polling the handle raised."""
        try:
            if self.transport.is_in_progress(handle):
                return "in_progress"
            if self.transport.is_unposted(handle):
                return "unposted"
            if self.transport.status(handle).status is Status.FAILED:
                return "failed"
            return "done"
        except Exception:
            logger.exception("Mori could not poll a write status")
            return "unknown"

    def _poison_record_locked(self, record: _MoriSendRecord) -> None:
        # FAILED makes no claim on what the write still puts into the decode's
        # pages, so the room never ACKs an ABORT and decode falls back to its
        # timeout.
        record.ack_poisoned = True
        for pending in record.pending_acks:
            pending.poisoned = True
        if not record.retired:
            self._ack_poisoned_records.add(record)

    def _settle_chunk_once(self, settlement: _ChunkSettlement) -> None:
        """Finish the chunk in its record and drop its handles, exactly once;
        a record that quiesces sends the ABORT ACKs it alone still held."""
        with self._source_lock:
            if settlement.settled:
                return
            settlement.settled = True
            record = settlement.record
            record.finished += 1
            self._live_handles.difference_update(settlement.handles)
            if not record.is_quiescent:
                return
            self._unquiesced_records.discard(record)
            acks = []
            for pending in record.pending_acks:
                pending.remaining.discard(record)
                if not pending.remaining and not pending.poisoned:
                    acks.append(pending)
            record.pending_acks = []
        for pending in acks:
            self._send_abort_ack(pending.room, pending.target)

    def _drain_loop(self) -> None:
        while True:
            try:
                item = self._drain_queue.get(
                    timeout=_DRAIN_POLL_S if self._drain_pending else None
                )
            except Empty:
                pass
            else:
                # teardown() pushes a None sentinel, as for the transfer workers.
                if item is None:
                    return
                self._drain_pending.append(item)
            self._poll_drain_items()

    def _poll_drain_items(self) -> None:
        """Settle each chunk whose writes all settled; one that raises keeps
        only itself pending. A late failure off RDMA quarantines the chunk's
        record as in _fail_chunk, dropping the chunk without settling it."""
        still_pending: List[_ChunkSettlement] = []
        for settlement in self._drain_pending:
            try:
                states = [self._write_state(h) for h in settlement.handles]
                unsafe = "failed" in states or "unknown" in states
                quarantine = unsafe and not self.transport.rdma_only
                if unsafe:
                    with self._source_lock:
                        settlement.record.quarantined |= quarantine
                        self._poison_record_locked(settlement.record)
                if quarantine:
                    logger.critical(
                        "Mori write of room %s may be in flight untracked; its "
                        "source rows stay pinned and its RDMA memory stays "
                        "registered.",
                        settlement.record.room,
                    )
                elif any(state in _UNSETTLED for state in states):
                    still_pending.append(settlement)
                else:
                    self._settle_chunk_once(settlement)
            except Exception:
                logger.exception(
                    "Mori drain failed for room %s; retrying", settlement.record.room
                )
                still_pending.append(settlement)
        self._drain_pending = still_pending

    def _should_skip_transfer(self, room: int) -> bool:
        # Single read: clear() may pop the room concurrently.
        status = self.request_status.get(room)
        if status is None or status == KVPoll.Failed:
            logger.debug(
                "Skipping chunk for room %s because it has already failed or been aborted",
                room,
            )
            return True
        return False

    def _wait_transfer_completion(
        self, statuses: List[MoriHandle], record: _MoriSendRecord
    ) -> Optional[str]:
        """The failure of the chunk's writes, or None once all are done or the
        record halted; a halted record's writes may still be in flight."""
        if not statuses:
            return None

        start = time.perf_counter()
        sla_ms = self._transfer_timeout_ms

        while True:
            result = self.transport.wait_all(statuses, timeout_ms=self._wait_poll_ms)
            if result.status is not Status.PENDING:
                if result.status is Status.DONE:
                    return None
                return result.reason
            if self._record_halted(record):
                return None
            if sla_ms > 0 and (time.perf_counter() - start) * 1000 >= sla_ms:
                return f"KV transfer exceeded SLA {sla_ms}ms"

    def prepare_send_state_indices(
        self, state_indices: Optional[List]
    ) -> Optional[List]:
        if self._should_skip_cp_replicated_state_transfer():
            return None
        return _normalize_state_indices_per_component(state_indices)

    def add_transfer_request(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        *,
        wait_event: Optional[object] = None,
        indices_event: Optional[object] = None,
        trace_ctx=None,
    ) -> None:
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        assert not is_last_chunk or (is_last_chunk and aux_index is not None)

        if (
            bootstrap_room not in self.request_status
            or self.check_status(bootstrap_room) == KVPoll.Failed
        ):
            logger.debug(
                "Request with bootstrap_room=%s already failed", bootstrap_room
            )
            return

        if bootstrap_room not in self.transfer_infos:
            return

        record = (self._send_records or {}).get(bootstrap_room)
        # Counted before the put: the source must not look quiescent while a
        # worker may still dequeue and post this chunk.
        with self._source_lock:
            if record is None or record.stopped or self._stopped:
                return
            record.queued += 1
            self._unquiesced_records.add(record)
        shard_idx = bootstrap_room % self._num_shards
        self._transfer_queues[shard_idx].put(
            TransferKVChunk(
                room=bootstrap_room,
                prefill_kv_indices=kv_indices,
                index_slice=index_slice,
                is_last_chunk=is_last_chunk,
                prefill_aux_index=aux_index,
                state_indices=state_indices,
                num_kv_tokens=num_kv_tokens,
                wait_event=wait_event,
                send_record=record,
            )
        )

    def _on_transfer(self, transfer_info: TransferInfo) -> None:
        with self.transfer_lock:
            # Accept metadata when room is not yet created (None) or
            # in Bootstrapping. Reject for active/terminal states where
            # the worker may already be using transfer_infos.
            # None is allowed because metadata can arrive from decode
            # before the prefill scheduler creates the MoriKVSender.
            current = self.request_status.get(transfer_info.room)
            if current is not None and current != KVPoll.Bootstrapping:
                logger.debug(
                    "Ignoring stale transfer info for room %s (status=%s)",
                    transfer_info.room,
                    current,
                )
                return
            infos = self.transfer_infos.setdefault(transfer_info.room, {})
            infos[transfer_info.engine_key] = transfer_info

            if len(infos) >= transfer_info.required_dst_info_num:
                chosen_prefix_len = self._on_transfer_info_ready(transfer_info.room)
                # 0 means "no prefix hit", which is the same as "feature off".
                if chosen_prefix_len > 0:
                    # Surface incremental KV transfer at INFO so it's
                    # visible without bumping the global log level.
                    logger.info(
                        "MoriKV incremental: room=%s prefix_len=%s peers=%s",
                        transfer_info.room,
                        chosen_prefix_len,
                        len(infos),
                    )
                else:
                    logger.debug(
                        "Bootstrap room %s got enough transfer info (%s), "
                        "decode_prefix_len=0",
                        transfer_info.room,
                        len(infos),
                    )

    def _on_abort_notification(self, notification: AbortNotification) -> None:
        """Handle ABORT and defer its ACK until every write of the room drains."""
        bootstrap_room = notification.room
        ack_target: Optional[AckTarget] = (
            notification.deferred_ack_target()
            if self.enable_deferred_decode_kv_release
            else None
        )
        status_notification = None
        send_ack_now = False
        with self.transfer_lock, self._status_lock:
            current = self.request_status.get(bootstrap_room)
            room_active = current is not None and current != KVPoll.Success
            if room_active and current != KVPoll.Failed:
                status_notification = self._update_status_locked(
                    bootstrap_room, KVPoll.Failed
                )
            record = (self._send_records or {}).get(bootstrap_room)
            with self._source_lock:
                if room_active and record is not None:
                    record.stopped = True
                live = {r for r in self._unquiesced_records if r.room == bootstrap_room}
                poisoned = any(
                    r.ack_poisoned or r.quarantined
                    for r in (*live, *self._ack_poisoned_records)
                    if r.room == bootstrap_room
                )
                if ack_target is not None and not poisoned:
                    if live:
                        pending = _PendingAbortAck(bootstrap_room, ack_target, live)
                        for r in live:
                            r.pending_acks.append(pending)
                    else:
                        send_ack_now = True
        self._notify_bootstrap(bootstrap_room, status_notification)

        if room_active:
            logger.debug("Room %s marked Failed via ABORT from decode", bootstrap_room)
        else:
            logger.debug(
                "ABORT for room %s is already complete or not tracked",
                bootstrap_room,
            )
        if send_ack_now:
            self._send_abort_ack(bootstrap_room, ack_target)

    def _serve_control_messages(self, recv, parse, handle) -> None:
        """Overrides CommonKVManager: log handler errors and keep serving,
        since _add_remote_peer rejects incompatible peers by raising."""
        while not self._stopped:
            try:
                msg = recv()
                if msg is None:
                    continue
                try:
                    parsed = parse(msg)
                except ValueError as e:
                    # WireError, msgspec.DecodeError, and the UnicodeDecodeError
                    # msgspec before 0.23 raises for a str field that is not UTF-8.
                    logger.error("Dropping a PD control message: %s", e)
                    continue
                if parsed is not None:
                    handle(parsed)
            except Exception:
                if self._stopped:
                    break
                logger.exception("Failed to handle a PD control message")

    def _parse_prefill_inbound(self, msg: List[bytes]) -> Optional[PrefillInbound]:
        """A message to this prefill rank, as the handlers take it; None or
        ValueError when it is to be dropped. Notes the version the sending
        decode rank speaks, which replies to it use."""
        if not msg or not has_wire_header(msg[0]):
            body = mori_legacy.parse_to_prefill(msg)
            self._note_sender_wire_version(body, LEGACY_WIRE)
            return body
        inbound = self.wire_codec.decode(msg)
        self._note_sender_wire_version(inbound.body, inbound.version)
        return self._from_versioned_to_prefill(inbound)

    def _note_sender_wire_version(self, body, version: WireVersion) -> None:
        if isinstance(body, (WireRegister, WireTransfer)):
            self.note_peer_wire_version(host=body.host, port=body.port, version=version)
        elif isinstance(body, (KVArgsRegisterInfo, TransferInfo)):
            self.note_peer_wire_version(
                host=body.endpoint, port=body.dst_port, version=version
            )
        elif isinstance(body, AbortNotification):
            # An ABORT can precede the decode rank's REGISTER.
            if body.decode_ip is not None and body.decode_port is not None:
                self.note_peer_wire_version(
                    host=body.decode_ip, port=body.decode_port, version=version
                )

    def _from_versioned_to_prefill(self, inbound: Inbound) -> Optional[PrefillInbound]:
        """An hv1 message to this prefill rank as its legacy parse would give
        it; a decode rank's address stands in for its engine key."""
        body = inbound.body
        if isinstance(body, WireRegister):
            return mori_v1.parse_register(inbound)
        if isinstance(body, WireTransfer):
            engine_key = self._peer_engines.get((body.host, body.port))
            if engine_key is None:
                self.drop_from_unregistered(body)
                return None
            return mori_v1.parse_transfer(inbound, engine_key=engine_key)
        return body

    def _on_prefill_inbound(self, body: PrefillInbound) -> None:
        if isinstance(body, AbortNotification):
            self._on_abort_notification(body)
        elif isinstance(body, KVArgsRegisterInfo):
            self._add_remote_peer(body)
            addr = (body.endpoint, body.dst_port)
            if (
                self.peer_wire_version(
                    host=body.endpoint, port=body.dst_port
                ).header_ver
                > 0
            ):
                self._peer_engines[addr] = body.engine_key
            else:
                self._peer_engines.pop(addr, None)
        elif isinstance(body, TransferInfo):
            self._on_transfer(body)
        else:
            logger.error(
                "Dropping unexpected %s on a prefill rank", type(body).__name__
            )

    def _parse_decode_inbound(self, msg: List[bytes]) -> Optional[DecodeInbound]:
        """A message to this decode rank, as the handlers take it; None or
        ValueError when it is to be dropped."""
        if msg and has_wire_header(msg[0]):
            return self._from_versioned_to_decode(self.wire_codec.decode(msg))
        return mori_legacy.parse_to_decode(
            msg,
            accept_abort_ack=self.enable_deferred_decode_kv_release,
            parse_kv_status=self.parse_legacy_kv_status,
        )

    def _from_versioned_to_decode(self, inbound: Inbound) -> Optional[DecodeInbound]:
        """An hv1 message to this decode rank as its legacy parse would give it."""
        if isinstance(inbound.body, WireAuxData):
            return mori_v1.parse_aux_data(inbound)
        return inbound.body

    def _on_decode_inbound(self, body: DecodeInbound) -> None:
        if isinstance(body, AuxData):
            self._on_aux_data(body)
        elif isinstance(body, AbortAck):
            self.on_abort_ack(body)
        elif isinstance(body, KvStatus):
            self.apply_kv_status(body)
        else:
            logger.error("Dropping unexpected %s on a decode rank", type(body).__name__)

    def _start_bootstrap_thread(self) -> None:
        t = threading.Thread(
            target=self._serve_control_messages,
            args=(
                self._make_worker_recv(self.server_socket),
                self._parse_prefill_inbound,
                self._on_prefill_inbound,
            ),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)

    def _start_decode_thread(self) -> None:
        t = threading.Thread(
            target=self._serve_control_messages,
            args=(
                self._make_worker_recv(self.server_socket),
                self._parse_decode_inbound,
                self._on_decode_inbound,
            ),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)

    def teardown(self) -> None:
        """Stop worker threads and release transport resources so this
        KVManager can be discarded during a P<->D role switch.

        The KV cache pool memory is owned by the scheduler and is NOT freed
        here; only mori-side registrations / sockets / engine are released.
        """
        # Under the lock, so no submission admits a handle after it.
        with self._source_lock:
            self._stopped = True
        # Transfer workers (PREFILL role) park in FastQueue.get(), which has no
        # timeout; push a None sentinel per shard to wake and stop them so the
        # join below returns instead of leaking the thread.
        for queue in getattr(self, "_transfer_queues", []):
            try:
                queue.put(None)
            except Exception:
                logger.exception("Failed to signal mori transfer worker on teardown")
        # Join workers before touching their sockets: ZMQ sockets aren't
        # thread-safe, so don't close server_socket while a worker may poll it.
        for t in self._worker_threads:
            t.join(timeout=3.0)
        workers_alive = any(t.is_alive() for t in self._worker_threads)
        self._worker_threads = []
        with self._source_lock:
            leaked = (
                workers_alive
                or bool(self._live_handles)
                or bool(self._unquiesced_records)
            )
        if not leaked and self._drain_thread is not None:
            self._drain_queue.put(None)
            self._drain_thread.join(timeout=3.0)
            # A drain stuck in a poll may still touch the engine and ZMQ.
            leaked = self._drain_thread.is_alive()
            if not leaked:
                self._drain_thread = None
        # Drop the queues so their buffered tasks/senders are released too.
        self._transfer_queues = []
        if leaked:
            # Deregistering under a live write lets the NIC touch freed memory,
            # and closing ZMQ under a live worker or drain can abort libzmq;
            # the caller drops this manager, so pin it all at module level.
            _LEAKED_ON_TEARDOWN.append(
                (
                    self.transport,
                    self._live_handles,
                    self._drain_thread,
                    self.server_socket,
                    self._zmq_ctx,
                    self.request_status,
                )
            )
            logger.critical(
                "MoriKVManager teardown left %d RDMA handles in flight, a worker "
                "alive or a source unsettled; keeping its memory registered.",
                len(self._live_handles),
            )
            return
        try:
            self.server_socket.close(linger=0)
        except Exception:
            logger.exception("Failed to close mori server_socket during teardown")
        # destroy() force-closes every socket in the context (incl. cached PUSH
        # sockets); plain term() would block waiting on them.
        try:
            self._zmq_ctx.destroy(linger=0)
        except Exception:
            logger.exception("Failed to destroy mori zmq context during teardown")
        # Deregister RDMA memory and drop the IOEngine reference.
        self.transport.close()
        if isinstance(self.request_status, PPConsensusStore):
            self.request_status.close()
        logger.info(
            "MoriKVManager torn down (was role=%s)", self.disaggregation_mode.value
        )

    def requires_dcp_relayout(self, dst_dcp_size: int, dst_dcp_rank: int) -> bool:
        relayout = super().requires_dcp_relayout(dst_dcp_size, dst_dcp_rank)
        if (
            relayout
            and is_gfx95_supported()
            and getattr(self.kv_args, "dsa_index_k_token_bytes", None)
        ):
            raise RuntimeError(
                f"MoRI PD cannot relayout a DSA index-K from DCP-{self.dcp_size} "
                f"to DCP-{dst_dcp_size}; use the same --dcp-size or Mooncake."
            )
        return relayout

    def _add_remote_peer(self, register_info: KVArgsRegisterInfo) -> None:
        engine_key = register_info.engine_key
        if engine_key in self.decode_kv_args_table:
            logger.debug("Remote peer %s already registered. Skipping.", engine_key)
            return
        register_info.requires_dcp_relayout = self.requires_dcp_relayout(
            register_info.dst_dcp_size, register_info.dst_dcp_rank
        )
        if register_info.requires_dcp_relayout:
            num_entries = len(self.kv_args.kv_item_lens)
            num_draft = self.kv_args.num_draft_entries
            # The wire format registers only the target page item length.
            dst_item_lens = [register_info.dst_kv_item_len] * (
                num_entries - num_draft
            ) + [None] * num_draft
            register_info.dcp_token_item_lens = self.prepare_dcp_token_item_lens(
                dst_item_lens, register_info.dst_dcp_size
            )
        self._peers[engine_key] = self._import_peer(register_info)
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.check_peer_aux_buffer_count(
                engine_key, len(register_info.dst_aux_mem_descs)
            )
            try:
                self.validate_aux_buffers(
                    register_info.dst_aux_mem_descs, register_info.dst_aux_item_lens
                )
            except ValueError as exc:
                register_info.aux_layout_error = str(exc)
        self.decode_kv_args_table[engine_key] = register_info
        logger.debug(
            "Registered decode peer %s (%s:%s)",
            engine_key,
            register_info.endpoint,
            register_info.dst_port,
        )

    def _import_peer(self, register_info: KVArgsRegisterInfo) -> PeerBuffers:
        # Keys follow the registration message's field order, as on decode.
        descs = (
            register_info.dst_kv_mem_descs,
            register_info.dst_aux_mem_descs,
            register_info.dst_state_mem_descs,
        )
        keys = BufferKeys.for_buffers(*descs)
        remote = self.transport.import_registration(
            engine_desc=register_info.engine_desc, descs=dict(keys.pair(*descs))
        )
        return PeerBuffers(remote=remote, keys=keys)

    def _get_mha_kv_key_slices(
        self,
        dst_keys: Sequence[MoriBufferKey],
        dst_kv_layer_ids: Optional[List[int]] = None,
    ) -> tuple[
        Sequence[MoriBufferKey],
        Sequence[MoriBufferKey],
        Sequence[MoriBufferKey],
        Sequence[MoriBufferKey],
        int,
    ]:
        src_keys = self._local_keys.kv
        if not src_keys:
            raise RuntimeError("KV memory descriptors are empty on prefill side")

        num_local_layers = len(src_keys) // 2
        src_k_keys = src_keys[:num_local_layers]
        src_v_keys = src_keys[num_local_layers:]

        # Both peers expose the same PP-local layout. Their descriptor indices
        # are already aligned, so applying the Prefill rank's global layer
        # offset would incorrectly index into a local list.
        if len(src_keys) == len(dst_keys):
            dst_k_keys = dst_keys[:num_local_layers]
            dst_v_keys = dst_keys[num_local_layers:]
            return (
                src_k_keys,
                src_v_keys,
                dst_k_keys,
                dst_v_keys,
                num_local_layers,
            )

        src_layer_ids = getattr(self.kv_args, "kv_layer_ids", None) or []
        if src_layer_ids or dst_kv_layer_ids:
            dst_indices = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                dst_kv_layer_ids or [],
                len(src_keys),
                len(dst_keys),
            )
            dst_k_keys = [dst_keys[dst_indices[i]] for i in range(num_local_layers)]
            dst_v_keys = [
                dst_keys[dst_indices[num_local_layers + i]]
                for i in range(num_local_layers)
            ]
            return (
                src_k_keys,
                src_v_keys,
                dst_k_keys,
                dst_v_keys,
                num_local_layers,
            )

        start_layer = self.kv_args.prefill_start_layer
        end_layer = start_layer + num_local_layers
        dst_total_layers = len(dst_keys) // 2
        if len(dst_keys) < 2 or end_layer > dst_total_layers:
            raise ValueError(
                "Destination KV descriptors do not match prefill pp configuration"
            )
        dst_k_keys = dst_keys[start_layer:end_layer]
        # Decode layout: [K_main..., V_main..., draft_K..., draft_V...]. V_main starts
        # after the model's layers, which a PP stage cannot count from its own keys.
        num_main_layers = (
            num_local_layers if self.pp_size == 1 else self.kv_args.hidden_kv_layers
        )
        # An SWA-hybrid pool lists full-attention layers only, fewer than the model
        # has: with no decode draft, V_main starts at the list's midpoint.
        dst_v_offset = min(num_main_layers, dst_total_layers)
        dst_v_keys = dst_keys[dst_v_offset + start_layer : dst_v_offset + end_layer]
        return src_k_keys, src_v_keys, dst_k_keys, dst_v_keys, num_local_layers

    def _get_mla_kv_key_slices(
        self,
        dst_keys: Sequence[MoriBufferKey],
        dst_kv_layer_ids: Optional[List[int]] = None,
    ) -> tuple[Sequence[MoriBufferKey], Sequence[MoriBufferKey], int]:
        src_keys = self._local_keys.kv
        num_local_layers = len(src_keys)
        # Same-PP peers register matching local descriptor lists.
        if len(src_keys) == len(dst_keys):
            return src_keys, dst_keys, num_local_layers

        src_layer_ids = getattr(self.kv_args, "kv_layer_ids", None) or []
        if src_layer_ids or dst_kv_layer_ids:
            dst_indices = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                dst_kv_layer_ids or [],
                num_local_layers,
                len(dst_keys),
            )
            return (
                src_keys,
                [dst_keys[i] for i in dst_indices],
                num_local_layers,
            )

        start_layer = self.kv_args.prefill_start_layer
        end_layer = start_layer + num_local_layers
        if end_layer > len(dst_keys):
            raise ValueError(
                "Destination MLA KV descriptors do not match prefill pp configuration"
            )
        dst_slice = dst_keys[start_layer:end_layer]
        return src_keys, dst_slice, num_local_layers

    def _submit_batch_transfer_plan(
        self,
        remote: MoriRemoteBuffers,
        src: MoriBufferKey,
        dst: MoriBufferKey,
        plan: npt.NDArray[np.uint64],
    ) -> List[MoriHandle]:
        if not len(plan):
            return []

        return self.transport.write_all(
            remote=remote,
            copies=[Copy(src=src, dst=dst, ranges=plan)],
            on_handles=self._admit_handles,
        )

    def _build_contiguous_transfer_plan(
        self, grouped_plan: GroupedIndexPlan, item_len: int
    ) -> npt.NDArray[np.uint64]:
        # Reuse grouped indices across all layers/tensors that share the same item length.
        return grouped_plan.materialize(item_len)

    def _build_tp_slice_config(self, peer_info: KVArgsRegisterInfo) -> TPSliceConfig:
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )

        page_size = self.kv_args.page_size

        src_item_len = self.kv_args.kv_item_lens[0]
        dst_item_len = peer_info.dst_kv_item_len

        bytes_per_token_src = src_item_len // page_size
        bytes_per_token_dst = dst_item_len // page_size

        prefill_tp_size = self.attn_tp_size
        decode_tp_size = peer_info.decode_tp_size

        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * prefill_tp_size

        dst_heads_per_rank = max(1, total_kv_heads // decode_tp_size)

        bytes_per_head_slice = bytes_per_token_dst // dst_heads_per_rank
        if bytes_per_head_slice == 0:
            raise ValueError("Head slice size evaluates to zero")

        src_head_start, num_heads_to_send, dst_head_start, _ = (
            compute_head_slice_params(
                prefill_tp_size,
                decode_tp_size,
                self.kv_args.engine_rank,
                peer_info.decode_tp_rank,
                total_kv_heads,
            )
        )

        src_head_slice_offset = src_head_start * bytes_per_head_slice
        dst_head_slice_offset = dst_head_start * bytes_per_head_slice
        heads_bytes_per_token = num_heads_to_send * bytes_per_head_slice

        if heads_bytes_per_token > bytes_per_token_dst:
            raise ValueError(
                "Slice size exceeds destination token capacity for TP slice transfer"
            )

        return TPSliceConfig(
            page_size=page_size,
            src_item_len=src_item_len,
            dst_item_len=dst_item_len,
            bytes_per_token_src=bytes_per_token_src,
            bytes_per_token_dst=bytes_per_token_dst,
            src_head_slice_offset=src_head_slice_offset,
            dst_head_slice_offset=dst_head_slice_offset,
            heads_bytes_per_token_to_send=heads_bytes_per_token,
        )

    def _build_tp_slice_transfer_plan(
        self,
        kv_indices: npt.NDArray[np.int32],
        dst_indices: npt.NDArray[np.int32],
        tp_cfg: TPSliceConfig,
    ) -> npt.NDArray[np.uint64]:
        if kv_indices.size == 0 or dst_indices.size == 0:
            return np.empty((0, 3), dtype=np.uint64)

        limit = min(kv_indices.size, dst_indices.size)
        if not limit:
            return np.empty((0, 3), dtype=np.uint64)

        src_pages = kv_indices[:limit].astype(np.int64)
        dst_pages = dst_indices[:limit].astype(np.int64)
        token_slots = np.arange(tp_cfg.page_size, dtype=np.int64)

        src_page_bases = src_pages * tp_cfg.src_item_len
        dst_page_bases = dst_pages * tp_cfg.dst_item_len

        src_token_offsets = token_slots * tp_cfg.bytes_per_token_src
        dst_token_offsets = token_slots * tp_cfg.bytes_per_token_dst

        local_offsets = (
            src_page_bases[:, np.newaxis]
            + src_token_offsets
            + tp_cfg.src_head_slice_offset
        ).flatten()
        remote_offsets = (
            dst_page_bases[:, np.newaxis]
            + dst_token_offsets
            + tp_cfg.dst_head_slice_offset
        ).flatten()

        num_transfers = limit * tp_cfg.page_size

        if not local_offsets.size:
            return np.empty((0, 3), dtype=np.uint64)

        plan = np.empty((num_transfers, 3), dtype=np.uint64)
        plan[:, 0] = local_offsets
        plan[:, 1] = remote_offsets
        plan[:, 2] = tp_cfg.heads_bytes_per_token_to_send
        return plan

    def send_kvcache(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
    ) -> List[MoriHandle]:
        grouped_plan = GroupedIndexPlan.from_groups(
            *group_concurrent_contiguous(
                prefill_kv_indices,
                dst_kv_indices,
            )
        )
        statuses: List[MoriHandle] = []
        kv_item_len = self.kv_args.kv_item_lens[0]
        peer = self._peers[peer_info.engine_key]

        if self.is_mla_backend or self.is_hybrid_mla_backend:
            src_keys, dst_keys, layers_current_pp_stage = self._get_mla_kv_key_slices(
                peer.keys.kv, peer_info.dst_kv_layer_ids
            )
            for layer_id in range(layers_current_pp_stage):
                layer_plan = self._build_contiguous_transfer_plan(
                    grouped_plan, self.kv_args.kv_item_lens[layer_id]
                )
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=peer.remote,
                        src=src_keys[layer_id],
                        dst=dst_keys[layer_id],
                        plan=layer_plan,
                    )
                )
            return statuses

        (
            src_k_keys,
            src_v_keys,
            dst_k_keys,
            dst_v_keys,
            layers_current_pp_stage,
        ) = self._get_mha_kv_key_slices(peer.keys.kv, peer_info.dst_kv_layer_ids)

        if peer_info.decode_tp_size != self.attn_tp_size:
            tp_cfg = self._build_tp_slice_config(peer_info)
            slice_plan = self._build_tp_slice_transfer_plan(
                prefill_kv_indices, dst_kv_indices, tp_cfg
            )
            for layer_id in range(layers_current_pp_stage):
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=peer.remote,
                        src=src_k_keys[layer_id],
                        dst=dst_k_keys[layer_id],
                        plan=slice_plan,
                    )
                )
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=peer.remote,
                        src=src_v_keys[layer_id],
                        dst=dst_v_keys[layer_id],
                        plan=slice_plan,
                    )
                )
            return statuses

        layer_plan = self._build_contiguous_transfer_plan(grouped_plan, kv_item_len)
        for layer_id in range(layers_current_pp_stage):
            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=peer.remote,
                    src=src_k_keys[layer_id],
                    dst=dst_k_keys[layer_id],
                    plan=layer_plan,
                )
            )
            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=peer.remote,
                    src=src_v_keys[layer_id],
                    dst=dst_v_keys[layer_id],
                    plan=layer_plan,
                )
            )
        return statuses

    def send_kvcache_dcp(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_indices: npt.NDArray[np.int32],
        *,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: Optional[int],
    ) -> List[MoriHandle]:
        if num_kv_tokens is None:
            raise ValueError("PD DCP transfer requires num_kv_tokens")

        plan = build_dcp_token_transfer_plan(
            prefill_kv_indices,
            dst_kv_indices,
            physical_page_size=self.kv_args.page_size,
            dcp_size=peer_info.dst_dcp_size,
            dcp_rank=peer_info.dst_dcp_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
        )
        target_plan = GroupedIndexPlan.from_indices(
            plan.target_src_token_indices, plan.target_dst_token_indices
        )
        num_draft = self.kv_args.num_draft_entries
        num_target = len(self.kv_args.kv_item_lens) - num_draft
        draft_plan = (
            GroupedIndexPlan.from_indices(
                plan.draft_src_token_indices, plan.draft_dst_token_indices
            )
            if num_draft
            else None
        )
        token_item_lens = peer_info.dcp_token_item_lens
        if token_item_lens is None:
            raise RuntimeError("Missing Mori DCP token item lengths")

        # DCP relayout supports MLA and hybrid MLA, both with latent KV entries.
        peer = self._peers[peer_info.engine_key]
        src_keys, dst_keys, num_layers = self._get_mla_kv_key_slices(
            peer.keys.kv, peer_info.dst_kv_layer_ids
        )
        key_pairs = zip(src_keys[:num_layers], dst_keys[:num_layers])

        statuses: List[MoriHandle] = []
        plan_cache: Dict[tuple[bool, int], npt.NDArray[np.uint64]] = {}
        for entry_idx, (src_key, dst_key) in enumerate(key_pairs):
            item_len = token_item_lens[entry_idx]
            is_draft = entry_idx >= num_target
            cache_key = (is_draft, item_len)
            if cache_key not in plan_cache:
                grouped_plan = draft_plan if is_draft else target_plan
                plan_cache[cache_key] = grouped_plan.materialize(item_len)
            transfer_plan = plan_cache[cache_key]
            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=peer.remote, src=src_key, dst=dst_key, plan=transfer_plan
                )
            )
        return statuses

    def send_aux(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_aux_index: int,
        dst_aux_index: int,
        room: int,
    ) -> List[MoriHandle]:
        if self._send_aux_rdma:
            return self.send_aux_rdma(peer_info, prefill_aux_index, dst_aux_index, room)
        return self.send_aux_tcp(peer_info, prefill_aux_index, dst_aux_index, room)

    def send_aux_rdma(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_aux_index: int,
        dst_aux_index: int,
        room: int,
    ) -> List[MoriHandle]:
        if (
            not self._local_keys.aux
            or len(self._local_keys.aux) != len(peer_info.dst_aux_mem_descs)
            or peer_info.dst_aux_item_lens is None
        ):
            return self.send_aux_tcp(peer_info, prefill_aux_index, dst_aux_index, room)

        peer = self._peers[peer_info.engine_key]
        copies = []
        # validate_aux_buffers admits a decode whose hidden-states row is longer
        # than ours.
        dst_item_lens = peer_info.dst_aux_item_lens
        for i in range(len(self._local_keys.aux)):
            item_len = self.kv_args.aux_item_lens[i]
            copies.append(
                Copy(
                    src=self._local_keys.aux[i],
                    dst=peer.keys.aux[i],
                    ranges=copy_ranges(
                        [
                            (
                                prefill_aux_index * item_len,
                                dst_aux_index * dst_item_lens[i],
                                item_len,
                            )
                        ]
                    ),
                )
            )
        return self.transport.write_all(
            remote=peer.remote, copies=copies, on_handles=self._admit_handles
        )

    def send_aux_tcp(
        self,
        peer_info: KVArgsRegisterInfo,
        prefill_aux_index: int,
        dst_aux_index: int,
        room: int,
    ) -> List[MoriHandle]:
        # Stop at the shorter list; see check_peer_aux_buffer_count.
        num_bufs = min(
            len(self.kv_args.aux_data_ptrs), len(peer_info.dst_aux_mem_descs)
        )
        for i in range(num_bufs):
            length = self.kv_args.aux_item_lens[i]
            src_addr = self.kv_args.aux_data_ptrs[i] + length * prefill_aux_index
            data = AuxDataCodec.serialize_data_from_buffer(src_addr, length)
            self._send_aux_data_to_endpoint(
                remote=peer_info.endpoint,
                dst_port=peer_info.dst_port,
                room=room,
                buffer_index=i,
                aux_index=dst_aux_index,
                data=data,
            )
        return []  # TCP path has no TransferStatus to poll

    def _send_aux_data_to_endpoint(
        self, remote, dst_port, room, buffer_index, aux_index, data
    ):
        na = NetworkAddress(remote, dst_port)
        aux = AuxData(
            room=room, buffer_index=buffer_index, aux_index=aux_index, data=data
        )
        version = self.peer_wire_version(host=remote, port=dst_port)
        if version.header_ver == 0:
            frames = mori_legacy.encode_aux_data(aux)
        else:
            body, blobs = mori_v1.encode_aux_data(aux)
            frames = self.wire_codec.encode(body, version=version, blobs=blobs)
        # Share the status PUSH socket so AUX_DATA stays ordered before Success.
        self._send_multipart_locked(na.to_tcp(), frames, is_ipv6=na.is_ipv6)

    def send_state(
        self,
        peer_info: KVArgsRegisterInfo,
        src_state_indices: List[npt.NDArray[np.int32]],
        dst_state_indices: List[npt.NDArray[np.int32]],
    ) -> List[MoriHandle]:
        # Guard: no local state tensors -> no-op (e.g. SWA layers=0 on this PP rank)
        if not self._local_keys.state:
            return []

        state_types = self.kv_args.state_types
        if not state_types:
            raise RuntimeError(
                "PD state transfer failed: kv_args.state_types is empty but "
                "state_indices were provided"
            )

        if len(peer_info.dst_state_mem_descs) != len(self._local_keys.state):
            raise RuntimeError(
                f"PD state transfer failed: state component count mismatch "
                f"(local={len(self._local_keys.state)}, "
                f"remote={len(peer_info.dst_state_mem_descs)})"
            )

        src_state_indices = align_window_tails(
            self.kv_args, src_state_indices, dst_state_indices
        )
        src_state_item_lens = self.kv_args.state_item_lens
        src_state_dim_per_tensor = self.kv_args.state_dim_per_tensor
        peer_state_keys = self._peers[peer_info.engine_key].keys.state

        statuses: List[MoriHandle] = []
        for i, st in enumerate(state_types):
            src_indices = src_state_indices[i] if i < len(src_state_indices) else None
            dst_indices = dst_state_indices[i] if i < len(dst_state_indices) else None
            if src_indices is None or src_indices.size == 0:
                continue
            if dst_indices is None or dst_indices.size == 0:
                continue

            src_keys = self._local_keys.state[i]
            dst_keys = peer_state_keys[i]
            src_lens = src_state_item_lens[i] if i < len(src_state_item_lens) else []
            dst_lens = (
                peer_info.dst_state_item_lens[i]
                if i < len(peer_info.dst_state_item_lens)
                else []
            )
            src_dims = (
                src_state_dim_per_tensor[i] if i < len(src_state_dim_per_tensor) else []
            )
            dst_dims = (
                peer_info.dst_state_dim_per_tensor[i]
                if i < len(peer_info.dst_state_dim_per_tensor)
                else []
            )
            src_layer_ids = (
                self.kv_args.state_layer_ids[i]
                if i < len(self.kv_args.state_layer_ids)
                else []
            )
            dst_layer_ids = (
                peer_info.dst_state_layer_ids[i]
                if i < len(peer_info.dst_state_layer_ids)
                else []
            )

            if st == "mamba":
                if peer_info.decode_tp_size != self.state_tp_size and 0 in src_dims:
                    raise RuntimeError(
                        "Replicated Mamba PD state transfer currently requires "
                        "matching prefill/decode attention TP sizes"
                    )
                statuses.extend(
                    self._send_mamba_state(
                        peer_info,
                        src_indices,
                        dst_indices,
                        src_keys,
                        dst_keys,
                        src_lens,
                        dst_lens,
                        src_dims,
                        dst_dims,
                        self.kv_args.state_conv_shard_groups[i],
                        self.kv_args.state_slice_outer_counts[i],
                        src_layer_ids,
                        dst_layer_ids,
                    )
                )
            elif st in (
                "swa",
                "dsa",
                "qsa_pending",
                "qsa_compressed",
                "swa_ring",
                "c128_state",
                "minimax_index_k",
                "minimax_dense_kv",
            ):
                statuses.extend(
                    self._send_swa_dsa_state(
                        peer_info,
                        src_indices,
                        dst_indices,
                        src_keys,
                        src_lens,
                        dst_keys,
                        dst_lens,
                        st,
                        src_layer_ids,
                        dst_layer_ids,
                    )
                )
            else:
                raise RuntimeError(f"PD state transfer failed: unknown state_type={st}")

        return statuses

    def _send_mamba_state(
        self,
        peer_info: KVArgsRegisterInfo,
        src_state_indices: npt.NDArray[np.int32],
        dst_state_indices: npt.NDArray[np.int32],
        src_keys: Sequence[MoriBufferKey],
        dst_keys: Sequence[MoriBufferKey],
        src_state_item_lens: List[int],
        dst_state_item_lens: List[int],
        src_state_dim_per_tensor: List[int],
        dst_state_dim_per_tensor: List[int],
        src_state_conv_shard_groups: List[Optional[List[int]]],
        src_state_slice_outer_counts: List[int],
        src_layer_ids: List[int],
        dst_layer_ids: List[int],
    ) -> List[MoriHandle]:
        if src_state_indices.size != 1 or dst_state_indices.size != 1:
            raise RuntimeError(
                f"PD state transfer failed: mamba requires single state index, "
                f"got src={src_state_indices.size}, dst={dst_state_indices.size}"
            )

        tp_mismatch = peer_info.decode_tp_size != self.state_tp_size

        # If dim info missing, silently degrade to whole-item copy (Mooncake compat)
        if tp_mismatch and (
            not src_state_dim_per_tensor or not dst_state_dim_per_tensor
        ):
            tp_mismatch = False

        if tp_mismatch:
            logger.warning_once(
                "Using Mamba state slice transfer for different TP sizes between prefill and decode. "
                f"Prefill attn_tp_size={self.state_tp_size}, Decode attn_tp_size={peer_info.decode_tp_size}. "
                "Performance may be affected."
            )

        src_idx = int(src_state_indices[0])
        dst_idx = int(dst_state_indices[0])
        statuses: List[MoriHandle] = []
        remote = self._peers[peer_info.engine_key].remote

        local_tp_rank = self.kv_args.engine_rank % self.state_tp_size
        dst_tp_rank = peer_info.decode_tp_rank % peer_info.decode_tp_size

        pairs = build_transfer_entry_pairs(
            src_layer_ids,
            dst_layer_ids,
            len(src_keys),
            len(dst_keys),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            src_item_len = src_state_item_lens[i]

            if not tp_mismatch:
                # same-TP: whole item copy
                blocks = [
                    (src_idx * src_item_len, dst_idx * src_item_len, src_item_len)
                ]
            else:
                dst_item_len = dst_state_item_lens[j]
                src_dim = src_state_dim_per_tensor[i]
                dst_dim = dst_state_dim_per_tensor[j]
                conv_shard_groups = (
                    src_state_conv_shard_groups[i]
                    if i < len(src_state_conv_shard_groups)
                    else None
                )
                outer_count = (
                    src_state_slice_outer_counts[i]
                    if i < len(src_state_slice_outer_counts)
                    else 1
                )
                blocks = [
                    (
                        src_idx * src_item_len + src_offset,
                        dst_idx * dst_item_len + dst_offset,
                        size,
                    )
                    for src_offset, dst_offset, size in compute_mamba_state_slice_byte_blocks(
                        src_item_len=src_item_len,
                        dst_item_len=dst_item_len,
                        src_dim=src_dim,
                        dst_dim=dst_dim,
                        outer_count=outer_count,
                        src_attn_tp_size=self.state_tp_size,
                        dst_attn_tp_size=peer_info.decode_tp_size,
                        dst_tp_rank_in_group=dst_tp_rank,
                        local_tp_rank_in_group=local_tp_rank,
                        conv_shard_groups=conv_shard_groups,
                    )
                ]

            for src_offset, dst_offset, size in blocks:
                statuses.extend(
                    self._submit_batch_transfer_plan(
                        remote=remote,
                        src=src_keys[i],
                        dst=dst_keys[j],
                        plan=copy_ranges([(src_offset, dst_offset, size)]),
                    )
                )

        return statuses

    def _send_swa_dsa_state(
        self,
        peer_info: KVArgsRegisterInfo,
        src_state_indices: npt.NDArray[np.int32],
        dst_state_indices: npt.NDArray[np.int32],
        src_keys: Sequence[MoriBufferKey],
        src_state_item_lens: List[int],
        dst_keys: Sequence[MoriBufferKey],
        dst_state_item_lens: List[int],
        state_type: str,
        src_layer_ids: List[int],
        dst_layer_ids: List[int],
    ) -> List[MoriHandle]:
        # TP mismatch check for non-MLA SWA
        if (
            state_type == "swa"
            and not self.is_mla_backend
            and peer_info.decode_tp_size != self.attn_tp_size
        ):
            raise RuntimeError(
                f"PD state transfer does not support TP-mismatched non-MLA SWA models "
                f"(prefill_tp_size={self.attn_tp_size}, decode_tp_size={peer_info.decode_tp_size})"
            )
        if state_type in (
            "qsa_pending",
            "qsa_compressed",
            "minimax_index_k",
            "minimax_dense_kv",
        ):
            if self.pp_size is not None and self.pp_size > 1:
                # MORI registration does not exchange state_layer_ids. Compact
                # sparse-state lists therefore cannot be paired safely across
                # pipeline stages until that metadata is added to its protocol.
                raise RuntimeError(
                    f"MORI PD disaggregation requires PP=1 for {state_type}; "
                    "PP>1 needs peer state_layer_ids for global-layer descriptor "
                    "pairing."
                )
            # QSA state is whole on every rank, so it pairs by state TP.
            src_tp_size = (
                self.state_tp_size
                if state_type in ("qsa_pending", "qsa_compressed")
                else self.attn_tp_size
            )
            if peer_info.decode_tp_size != src_tp_size:
                raise RuntimeError(
                    f"PD disagg: heterogeneous TP not supported for {state_type} yet."
                )

        common_len = min(src_state_indices.size, dst_state_indices.size)
        if (
            state_type == "c128_state"
            and common_len == 0
            and src_state_indices.size == 0
            and dst_state_indices.size == 0
        ):
            return []
        if common_len == 0 and max(src_state_indices.size, dst_state_indices.size) > 0:
            raise RuntimeError(
                f"No overlapping state indices for state_type={state_type}"
            )
        if src_state_indices.size != dst_state_indices.size:
            # These components are position- or request-indexed: truncating
            # silently misaligns rows and corrupts KV. Paged swa/dsa tolerate
            # a 1-page drift -> keep truncation.
            if state_type in (
                "qsa_pending",
                "qsa_compressed",
                "swa_ring",
                "c128_state",
                "minimax_dense_kv",
            ):
                raise RuntimeError(
                    f"{state_type.upper()} state index length mismatch: "
                    f"src={src_state_indices.size}, dst={dst_state_indices.size}"
                )
            logger.warning(
                "State index length mismatch for %s: src=%d dst=%d; truncating to common prefix=%d",
                state_type,
                src_state_indices.size,
                dst_state_indices.size,
                common_len,
            )
            src_state_indices = src_state_indices[:common_len]
            dst_state_indices = dst_state_indices[:common_len]

        # Group contiguous indices and issue per-tensor transfers
        grouped_plan = GroupedIndexPlan.from_groups(
            *group_concurrent_contiguous(src_state_indices, dst_state_indices)
        )

        statuses: List[MoriHandle] = []
        remote = self._peers[peer_info.engine_key].remote
        n_src, n_dst = len(src_keys), len(dst_keys)
        if (
            state_type == StateType.DSA
            and self.pp_size is not None
            and self.pp_size > 1
            and not src_layer_ids
            and not dst_layer_ids
            and n_src != n_dst
            # A hybrid linear+DSA pool lists only its full-attention layers, so a
            # model-layer slice would mispair them; it still needs layer ids.
            and not self.is_hybrid_mla_backend
        ):
            # DSA state is registered without layer ids; slice the decode entries for
            # this PP stage the same way Mooncake's no-layer-id path does.
            src_entries, dst_entries, n_stage = self.get_mla_kv_ptrs_with_pp(
                list(range(n_src)), list(range(n_dst)), StateType.DSA
            )
            if len(dst_entries) < n_stage:
                raise RuntimeError(
                    "Destination DSA state descriptors do not match prefill pp "
                    f"configuration: start={self.kv_args.prefill_start_layer} "
                    f"src={n_src} dst={n_dst}"
                )
            pairs = list(zip(src_entries[:n_stage], dst_entries[:n_stage]))
        else:
            pairs = build_transfer_entry_pairs(
                src_layer_ids,
                dst_layer_ids,
                n_src,
                n_dst,
                allow_positional_fallback=self.pp_size == 1,
            )
        if state_type == StateType.QSA_PENDING:
            # Each peer sizes its ring from its own speculative width, and both
            # offsets use the source item length: reject a mismatch before any
            # entry can overwrite another request's rows.
            if len(src_state_item_lens) != n_src or len(dst_state_item_lens) != n_dst:
                raise RuntimeError(
                    f"{state_type.upper()} item-length metadata is inconsistent"
                )
            mismatches = [
                (i, j, src_state_item_lens[i], dst_state_item_lens[j])
                for i, j in pairs
                if src_state_item_lens[i] != dst_state_item_lens[j]
            ]
            if mismatches:
                raise RuntimeError(
                    f"{state_type.upper()} layout differs between mapped "
                    f"prefill and decode entries: {mismatches}"
                )
        for i, j in pairs:
            state_item_len = src_state_item_lens[i]
            if is_elided_entry(
                state_item_len,
                dst_state_item_lens,
                j,
                allow_dst_elision=state_type == StateType.DSA,
            ):
                # DSA index-K elision gives every shared-topk layer a 0-row
                # buffer; either peer eliding it means nothing moves, and the
                # descriptor describes an empty allocation. Skipping keeps the
                # index alignment with the state keys that registration relies on.
                continue

            statuses.extend(
                self._submit_batch_transfer_plan(
                    remote=remote,
                    src=src_keys[i],
                    dst=dst_keys[j],
                    plan=self._build_contiguous_transfer_plan(
                        grouped_plan, state_item_len
                    ),
                )
            )

        return statuses

    def _on_aux_data(self, aux: AuxData) -> None:
        self._store_aux_row(
            room=aux.room,
            buffer_index=aux.buffer_index,
            aux_index=aux.aux_index,
            data=aux.data,
        )

    def _submit_kv_transfer(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List[npt.NDArray[np.int32]]] = None,
        num_kv_tokens: Optional[int] = None,
    ) -> List[MoriHandle]:
        assert self.disaggregation_mode == DisaggregationMode.PREFILL

        if (
            bootstrap_room not in self.request_status
            or self.request_status.get(bootstrap_room) == KVPoll.Failed
        ):
            return []

        targets: List[TransferTarget] = []
        with self.transfer_lock:
            current = self.request_status.get(bootstrap_room)
            if current is None or current == KVPoll.Failed:
                return []

            transfer_infos = self.transfer_infos.get(bootstrap_room)
            if not transfer_infos:
                raise RuntimeError(
                    f"No transfer info found for bootstrap_room={bootstrap_room}"
                )

            self._mark_room_transferring(bootstrap_room)
            for info in transfer_infos.values():
                peer_info = self.decode_kv_args_table.get(info.engine_key)
                if not peer_info:
                    raise RuntimeError(
                        f"Peer info missing for engine {info.engine_key}"
                    )
                if peer_info.aux_layout_error is not None:
                    raise ValueError(peer_info.aux_layout_error)
                targets.append(TransferTarget(info=info, peer_info=peer_info))

        result_statuses: List[MoriHandle] = []
        for target in targets:
            info = target.info
            peer_info = target.peer_info

            if not info.is_dummy:
                if peer_info.requires_dcp_relayout:
                    result_statuses.extend(
                        self.send_kvcache_dcp(
                            peer_info,
                            kv_indices,
                            info.dst_kv_indices,
                            src_page_offset=index_slice.start or 0,
                            decode_prefix_len=info.decode_prefix_len or 0,
                            num_kv_tokens=num_kv_tokens,
                        )
                    )
                else:
                    result_statuses.extend(
                        self.send_kvcache(
                            peer_info,
                            kv_indices,
                            info.dst_kv_indices[index_slice],
                        )
                    )

            if (
                is_last_chunk
                and state_indices is not None
                and not info.is_dummy
                and self._local_keys.state
            ):
                result_statuses.extend(
                    self.send_state(peer_info, state_indices, info.dst_state_indices)
                )

            if (
                is_last_chunk
                and aux_index is not None
                and info.dst_aux_index >= 0
                and self.pp_group.is_last_rank
                # One rank per decode slot writes the aux row.
                and self._is_aux_writer(
                    dst_tp_rank=peer_info.decode_tp_rank,
                    dst_attn_tp_size=peer_info.decode_tp_size,
                )
            ):
                result_statuses.extend(
                    self.send_aux(
                        peer_info, aux_index, info.dst_aux_index, bootstrap_room
                    )
                )

        return result_statuses

    def _mark_room_transferring(self, room: int) -> None:
        # Checked with the update, so a stale lifecycle's chunk never moves a
        # reopened room.
        settlement = self._submission_local.settlement
        with self._status_lock:
            if settlement is not None and (
                settlement.record.stopped
                or self._send_records.get(room) is not settlement.record
            ):
                raise _SubmissionStopped()
            self._update_status_locked(room, KVPoll.Transferring)

    def _registration(self) -> KVArgsRegisterInfo:
        """This decode rank's own REGISTER contents."""
        kv_args = self.kv_args
        transport = self.transport
        return KVArgsRegisterInfo(
            endpoint=self.local_ip,
            dst_port=self.rank_port,
            engine_key=transport.engine_key,
            engine_desc=transport.engine_desc_blob,
            dst_kv_mem_descs=transport.mem_desc_blobs(self._local_keys.kv),
            dst_aux_mem_descs=transport.mem_desc_blobs(self._local_keys.aux),
            dst_state_mem_descs=[
                transport.mem_desc_blobs(keys) for keys in self._local_keys.state
            ],
            gpu_id=kv_args.gpu_id,
            decode_tp_size=self.attn_tp_size,
            decode_tp_rank=kv_args.engine_rank,
            dst_kv_item_len=kv_args.kv_item_lens[0],
            dst_state_item_lens=kv_args.state_item_lens,
            dst_state_dim_per_tensor=kv_args.state_dim_per_tensor,
            dst_dcp_size=self.dcp_size,
            dst_dcp_rank=self.dcp_rank,
            dst_state_layer_ids=kv_args.state_layer_ids,
            dst_kv_layer_ids=kv_args.kv_layer_ids,
            dst_aux_item_lens=list(kv_args.aux_item_lens),
        )

    def build_receiver_registration_message(self) -> List[bytes]:
        return mori_legacy.encode_register(self._registration())

    def build_registration_frames(self, *, version: WireVersion) -> List[bytes]:
        if version.header_ver == 0:
            return self.build_receiver_registration_message()
        body, blobs = mori_v1.encode_register(self._registration())
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def build_transfer_frames(
        self,
        *,
        version: WireVersion,
        bootstrap_room: int,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        **fields,
    ) -> List[bytes]:
        # Mori prefill never reads device KV indices, so neither format sends them.
        if version.header_ver == 0:
            return self.build_receiver_metadata_message(
                bootstrap_room=bootstrap_room, **fields
            )
        body, blobs = common_v1.encode_transfer(
            room=bootstrap_room, host=self.local_ip, port=self.rank_port, **fields
        )
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def build_receiver_metadata_message(
        self,
        *,
        bootstrap_room: int,
        required_dst_info_num: int,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int],
        state_indices: Optional[List],
        decode_prefix_len: Optional[int],
        is_dummy: bool,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    ) -> List[bytes]:
        return mori_legacy.encode_transfer(
            room=bootstrap_room,
            host=self.local_ip,
            port=self.rank_port,
            engine_key=self.transport.engine_key,
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=(
                None
                if is_dummy
                else _normalize_state_indices_per_component(state_indices)
            ),
            required_dst_info_num=required_dst_info_num,
            decode_prefix_len=decode_prefix_len,
            is_dummy=is_dummy,
        )


class MoriKVSender(CommonKVSender):
    def __init__(
        self, mgr: MoriKVManager, bootstrap_addr: str, bootstrap_room: int, **kwargs
    ):
        super().__init__(mgr, bootstrap_addr, bootstrap_room, **kwargs)
        if self._owns_bootstrap_room:
            # After the base opens the room, which drops the room's earlier record.
            self._send_record = self.kv_mgr.bind_sender_record(self.bootstrap_room)
            return
        # A rejected duplicate: a detached record leaves the room owner's alone.
        self._send_record = _MoriSendRecord(self.bootstrap_room)
        self._send_record.stopped = True

    def source_quiescent(self) -> bool:
        with self.kv_mgr._source_lock:
            return self._send_record.is_quiescent

    def source_send_count(self) -> int:
        with self.kv_mgr._source_lock:
            return self._send_record.queued

    def source_send_done(self, queued_before: int) -> bool:
        # Chunks settle in queue order until the record stops, so a stopped
        # one answers for all its sends.
        record = self._send_record
        with self.kv_mgr._source_lock:
            if record.stopped or record.quarantined:
                return record.is_quiescent
            return record.queued <= queued_before or record.finished > queued_before

    def source_send_quarantined(self) -> bool:
        with self.kv_mgr._source_lock:
            return self._send_record.quarantined

    def _stop_record(self) -> None:
        with self.kv_mgr._source_lock:
            self._send_record.stopped = True

    def abort(self) -> None:
        self._stop_record()
        super().abort()

    def clear(self) -> None:
        self._stop_record()
        super().clear()

    def _retire_sends(self) -> None:
        # Only this lifecycle's record: the room may already have a newer one.
        self.kv_mgr.forget_send_record(self._send_record)


class MoriKVReceiver(CommonKVReceiver):
    pass


class MoriKVBootstrapServer(CommonKVBootstrapServer):
    pass
