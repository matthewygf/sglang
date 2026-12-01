"""Opt-in, single-node TP8 AllGather via native MORI CCO SDMA."""

from __future__ import annotations

import hashlib
import logging
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.mori_ccosdma_rs import (
    MoriHipInitError,
    clear_peer_access_already_enabled,
)

logger = logging.getLogger(__name__)
_RANKS = 8


def _load_module():
    from sglang.kernels.jit.utils import load_jit

    # Must be the header from the same MORI build as the Python bindings:
    # the device communicator is a native C++ struct, not a stable wire ABI.
    include = Path(os.getenv("SGLANG_MORI_CCO_INCLUDE", "/sgl-workspace/mori/include"))
    header = include / "mori/cco/cco.hpp"
    digest = hashlib.sha256(header.read_bytes()).hexdigest()
    return load_jit(
        "mori_ccosdma_ag_hip",
        digest,
        cuda_files=["distributed/mori_ccosdma_ag_hip.cuh"],
        cuda_wrappers=[
            (name, f"mori_ccosdma_ag::{name}")
            for name in (
                "window_bytes",
                "has_queues",
                "init",
                "post_sdma",
                "wait_and_copy",
                "onehop_init",
                "onehop_post_and_self_copy_and_wait",
                "onehop_release_credit",
                "ext_vmm_alloc",
                "ext_vmm_free",
            )
        ],
        extra_include_paths=[str(include.resolve())],
        extra_cuda_cflags=["-DBUILD_CCO_SDMA=1"],
    )


class _CudaArray:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _as_uint8_view(ptr, nbytes, device):
    view = torch.as_tensor(_CudaArray(ptr, nbytes), device=device)
    if view.device != device or view.dtype != torch.uint8 or view.data_ptr() != ptr:
        raise RuntimeError("expected a zero-copy uint8 view of external VMM")
    return view


class _CcoSdmaAllGather:
    @classmethod
    def _try_create(
        cls,
        group,
        max_shard_bytes,
        post_stream,
        copy_stream=None,
        sdma_queue_count=2,
        *,
        record_streams: bool = True,
        one_hop: bool = False,
    ):
        """Collective setup **outside capture**; return None on unavailable CCO/JIT.

        All ranks must opt in together. Only setup uses CPU rendezvous. Once a post is
        launched there is no rank-local fallback. Both streams must belong to
        the local rank's GPU (MORI expects local device ordinal == LSA rank).
        With ``record_streams=False``, callers must order buffer reuse on the
        allocation stream after all CCO accesses.
        """
        if group.world_size != _RANKS or group.cpu_group is None:
            return None
        cpu_group, rank, device = (
            group.cpu_group,
            group.rank_in_group,
            group.device,
        )
        copy_stream = post_stream if copy_stream is None else copy_stream
        error = None
        uid = None
        try:
            if torch.version.hip is None or not torch.cuda.is_available():
                raise RuntimeError("ROCm is required")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare CCO outside graph capture")
        except RuntimeError as exc:
            # Never enter any host rendezvous when called from a capture.
            logger.warning("CCO SDMA AllGather unavailable: %s", exc)
            return None

        try:
            if not (0 < max_shard_bytes <= 0x3FFFFFE0 and max_shard_bytes % 16 == 0):
                raise ValueError(
                    "max_shard_bytes must be 16-byte aligned and fit one SDMA packet"
                )
            if type(sdma_queue_count) is not int or sdma_queue_count not in (1, 2, 4):
                raise ValueError("sdma_queue_count must be 1, 2, or 4")
            if (
                post_stream.device != device
                or copy_stream.device != device
                or device.index != rank
            ):
                raise ValueError("CCO SDMA requires streams on GPU ordinal == LSA rank")
            if (
                os.getenv("MORI_ENABLE_SDMA") != "1"
                or os.getenv("CCO_UNCACHED_WINDOW", "1") != "1"
            ):
                raise RuntimeError(
                    "set MORI_ENABLE_SDMA=1 and leave CCO uncached windows enabled"
                )
            from mori import cco

            if one_hop and not hasattr(cco.Communicator, "register_external_window"):
                raise RuntimeError("CCO external-window bindings are unavailable")
            reqs = cco.CCODevCommRequirements()
            reqs.gda_connection_type = cco.GDA_CONNECTION_NONE
            reqs.gda_context_count = reqs.gda_signal_count = reqs.gda_counter_count = 0
            reqs.sdma_queue_count = sdma_queue_count
            if reqs.sdma_queue_count != sdma_queue_count:
                raise RuntimeError("unable to request the CCO SDMA queues")
            with torch.cuda.device(device):
                module = _load_module()
            if rank == 0:
                uid = cco.Communicator.get_unique_id()
        except Exception as exc:
            error = str(exc)

        peers = [None] * _RANKS
        dist.all_gather_object(
            peers,
            (error, socket.gethostname(), max_shard_bytes, sdma_queue_count, uid),
            group=cpu_group,
        )
        errors = [p[0] for p in peers if p[0] is not None]
        if errors or len({p[1:4] for p in peers}) != 1:
            logger.warning(
                "CCO SDMA AllGather unavailable: %s",
                errors or "incompatible rank setup",
            )
            return None

        def agree(local_error):
            errors = [None] * _RANKS
            dist.all_gather_object(errors, local_error, group=cpu_group)
            return next((error for error in errors if error is not None), None)

        with torch.cuda.device(device):
            comm = cco.Communicator.init(
                _RANKS, rank, peers[0][4], per_rank_vmm=4 << 30
            )
            data_ptr = 0
            data_size = 2 * _RANKS * max_shard_bytes if one_hop else 0

            def destroy():
                comm.destroy()
                if data_ptr:
                    module.ext_vmm_free(data_ptr, data_size)

            try:
                hip_error = None
                try:
                    clear_peer_access_already_enabled()
                except MoriHipInitError as exc:
                    hip_error = str(exc)
                hip_error = agree(hip_error)
                if hip_error is not None:
                    raise MoriHipInitError(hip_error)
                # Allocate locally, agree before the next native collective.
                size = 4096 if one_hop else module.window_bytes(max_shard_bytes)
                error = None
                try:
                    memory = comm.alloc_mem(size)
                    if one_hop:
                        data_ptr = module.ext_vmm_alloc(data_size)
                        slot_size = data_size // 2
                        buf_views = tuple(
                            _as_uint8_view(
                                data_ptr + slot * slot_size, slot_size, device
                            )
                            for slot in range(2)
                        )
                except Exception as exc:
                    error = str(exc)
                error = agree(error)
                if error is not None and not one_hop:
                    raise RuntimeError(error)
            except Exception:
                destroy()
                raise
            if error is not None:
                destroy()
                logger.warning("One-hop CCO SDMA AllGather unavailable: %s", error)
                return None

            try:
                window = comm.register_window(memory.ptr, size)
                if one_hop:
                    data_window = comm.register_external_window(data_ptr, data_size)
                dev = comm.create_dev_comm(reqs)
                error = None
                try:
                    # f39fa765 exposes host_ptr on the low-level DevComm only.
                    # Inspect the *actual* connected queue count without a D2H copy.
                    if not (
                        dev.ptr
                        and dev.lsa_size == _RANKS
                        and dev.lsa_rank == rank
                        and module.has_queues(dev._dev_comm.host_ptr, sdma_queue_count)
                    ):
                        raise RuntimeError(
                            "expected TP8 LSA and the requested SDMA queue count"
                        )
                    with torch.cuda.stream(post_stream):
                        ok_flag = torch.empty(1, dtype=torch.int32, device=device)
                        init = module.onehop_init if one_hop else module.init
                        init(
                            window.handle,
                            dev.ptr,
                            ok_flag.data_ptr(),
                            post_stream.cuda_stream,
                        )
                    post_stream.synchronize()
                    if not bool(ok_flag.item()):
                        raise RuntimeError("disconnected CCO SDMA peer pair")
                except Exception as exc:
                    error = str(exc)
                error = agree(error)
            except Exception:
                destroy()
                raise
            if error is not None:
                destroy()
                logger.warning("CCO SDMA AllGather unavailable: %s", error)
                return None

        if one_hop:
            return cls(
                comm,
                window.handle,
                data_window.handle,
                dev.ptr,
                module,
                max_shard_bytes,
                post_stream,
                data_ptr,
                buf_views,
            )
        return cls(
            comm,
            window.handle,
            dev.ptr,
            module,
            max_shard_bytes,
            post_stream,
            copy_stream,
            record_streams=record_streams,
        )

    def _check_stream(self, stream, expected):
        if self._failed or not self._comm.is_valid:
            raise RuntimeError("CCO SDMA AllGather is closed or failed")
        if stream != expected or torch.cuda.current_device() != stream.device.index:
            raise ValueError("use the configured stream and current HIP device")

    def _check_tensor(self, tensor):
        if (
            tensor.device != self._post_stream.device
            or tensor.ndim == 0
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError("expected a contiguous 16-byte-aligned HIP tensor")

    def _input_signature(self, input):
        self._check_tensor(input)
        shard_bytes = input.nbytes
        if not (0 < shard_bytes <= self._capacity and shard_bytes % 16 == 0):
            raise ValueError(
                "input must be a nonempty 16-byte-aligned shard within capacity"
            )
        return ((input.shape[0] * _RANKS, *input.shape[1:]), input.dtype, shard_bytes)


class CcoSdmaAllGather(_CcoSdmaAllGather):
    """Bind one communicator to a fixed post stream and a fixed copy stream.

    All ranks must enqueue the same collectives (order, shape, dtype). Callers
    order input producers before the post stream and output consumers after the
    copy stream. Keep the input unchanged until both SDMA and the copy finish,
    and keep buffers and this object alive across graph replays.
    Use one host submitter; do not run graphs for this object concurrently or
    interleave graph replay and eager calls on independent streams. When using
    two streams in a graph, capture on the post stream and join the copy stream
    back into it before ending capture (the combined API does this).
    Serialize replays on the same stream, ordered after setup's post stream.
    """

    @classmethod
    def try_create(
        cls,
        group,
        max_shard_bytes,
        post_stream,
        copy_stream=None,
        sdma_queue_count=2,
        *,
        record_streams: bool = True,
    ):
        """Collectively prepare outside capture; callers agree on opt-in and layout."""
        return cls._try_create(
            group,
            max_shard_bytes,
            post_stream,
            copy_stream,
            sdma_queue_count,
            record_streams=record_streams,
        )

    def __init__(
        self,
        comm,
        window,
        dev,
        module,
        capacity,
        post_stream,
        copy_stream,
        record_streams: bool = True,
    ):
        self._comm = comm  # owns the registered window and device communicator
        self._window = window
        self._dev = dev
        self._module = module
        self._capacity = capacity
        self._post_stream = post_stream
        self._copy_stream = copy_stream
        self._record_streams = bool(record_streams)
        self._pending = None  # host enqueue pairing only, never an epoch or slot
        self._failed = False

    def close(self):
        """Release resources only after all ranks have drained and retired graphs."""
        if self._pending is not None:
            raise RuntimeError("unpaired CCO SDMA post")
        with torch.cuda.device(self._post_stream.device):
            self._comm.destroy()

    def _check_output(self, output, signature, input):
        self._check_tensor(output)
        shape, dtype, shard_bytes = signature
        if output.shape != shape or output.dtype != dtype:
            raise ValueError("output must match eight input shards in shape and dtype")
        in_ptr, out_ptr = input.data_ptr(), output.data_ptr()
        local_ptr = out_ptr + self._post_stream.device.index * shard_bytes
        # A different output slice could overwrite input before its copy reads it.
        if (
            in_ptr != local_ptr
            and in_ptr < out_ptr + _RANKS * shard_bytes
            and out_ptr < in_ptr + shard_bytes
        ):
            raise ValueError("input may overlap output only as the exact local shard")

    def post_sdma(self, input, stream, *, record_streams: bool | None = None):
        """Enqueue PUT and local drain; also wait for arrivals on a single stream.

        Must be paired with wait_and_copy before the next post. Disabling stream
        recording requires the caller to order buffer reuse after all accesses.
        """
        self._check_stream(stream, self._post_stream)
        if self._pending is not None:
            raise RuntimeError("unpaired CCO SDMA post")
        signature = self._input_signature(input)
        record = self._record_streams if record_streams is None else record_streams
        if record:
            input.record_stream(stream)
        try:
            self._module.post_sdma(
                self._window,
                self._dev,
                input.data_ptr(),
                self._capacity,
                signature[2],
                self._post_stream == self._copy_stream,
                stream.cuda_stream,
            )
        except Exception:
            self._failed = True
            raise
        self._pending = (input, signature)

    def wait_and_copy(self, output, stream, *, record_streams: bool | None = None):
        """Enqueue a GPU dependency on the post, the copy, then credit release."""
        self._check_stream(stream, self._copy_stream)
        if self._pending is None:
            raise RuntimeError("no CCO SDMA post to consume")
        input, signature = self._pending
        self._check_output(output, signature, input)
        _, _, shard_bytes = signature
        same_stream = self._post_stream == self._copy_stream
        record = self._record_streams if record_streams is None else record_streams
        try:
            if not same_stream:
                stream.wait_stream(self._post_stream)
                if record:
                    input.record_stream(stream)
            if record:
                output.record_stream(stream)
            self._module.wait_and_copy(
                self._window,
                self._dev,
                input.data_ptr(),
                output.data_ptr(),
                self._capacity,
                shard_bytes,
                same_stream,
                stream.cuda_stream,
            )
        except Exception:
            self._failed = True
            raise
        self._pending = None

    def all_gather(self, output, input, stream, *, record_streams: bool | None = None):
        """Enqueue a complete AllGather, with output ready in `stream` order."""
        self._check_output(output, self._input_signature(input), input)
        self.post_sdma(input, stream, record_streams=record_streams)
        self.wait_and_copy(output, self._copy_stream, record_streams=record_streams)
        if stream != self._copy_stream:
            try:
                stream.wait_stream(self._copy_stream)
            except Exception:
                self._failed = True
                raise


class CcoSdmaOneHopAllGather(_CcoSdmaAllGather):
    """Eager TP8 gather into two borrowed, dense slots (no gather copy-out).

    Callers enqueue matching collectives on all ranks and order producers before
    the side stream. Wait for the side stream's gather before reading the view,
    then enqueue release_credit after its final read. Do not use the view after
    release or keep it across close. Use one host submitter.
    """

    @classmethod
    def try_create(cls, group, max_shard_bytes, side_stream, sdma_queue_count=2):
        """Collectively prepare outside capture; None if the backend is unavailable."""
        return cls._try_create(
            group,
            max_shard_bytes,
            side_stream,
            sdma_queue_count=sdma_queue_count,
            one_hop=True,
        )

    def __init__(
        self, comm, ctrl, data, dev, module, capacity, side_stream, data_ptr, buf_views
    ):
        self._comm = comm
        self._ctrl = ctrl
        self._data = data
        self._dev = dev
        self._module = module
        self._capacity = capacity
        self._post_stream = side_stream
        self._data_ptr = data_ptr
        self.buf_views = buf_views
        self._host_epoch = 1  # Match device init; never replayed in a graph.
        self._pending = False
        self._failed = False
        self._release_stream = None

    def post_sdma(self, input, stream):
        self._check_stream(stream, self._post_stream)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("one-hop CCO SDMA is eager-only")
        if self._pending:
            raise RuntimeError("unreleased one-hop CCO SDMA gather")
        shape, dtype, shard_bytes = self._input_signature(input)
        ptr = input.data_ptr()
        if (
            ptr < self._data_ptr + 2 * _RANKS * self._capacity
            and self._data_ptr < ptr + shard_bytes
        ):
            raise ValueError("one-hop CCO SDMA input may not alias the data window")
        slot = self._host_epoch & 1
        view = self.buf_views[slot][: _RANKS * shard_bytes].view(dtype).view(shape)
        local_shard = view.data_ptr() + stream.device.index * shard_bytes
        input.record_stream(stream)
        try:
            self._module.onehop_post_and_self_copy_and_wait(
                self._ctrl,
                self._data,
                self._dev,
                ptr,
                local_shard,
                self._capacity,
                shard_bytes,
                stream.cuda_stream,
            )
        except BaseException:
            self._failed = True
            raise
        self._host_epoch += 1
        self._pending = True
        return view

    def release_credit(self, stream):
        if self._failed or not self._comm.is_valid:
            raise RuntimeError("CCO SDMA AllGather is closed or failed")
        if (
            stream.device != self._post_stream.device
            or torch.cuda.current_device() != stream.device.index
            or torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError("release credit eagerly on the gather's HIP device")
        if not self._pending:
            raise RuntimeError("no one-hop CCO SDMA gather to release")
        try:
            if self._release_stream is not None and self._release_stream != stream:
                # The device consume epoch is shared across compute streams.
                stream.wait_stream(self._release_stream)
            self._module.onehop_release_credit(
                self._ctrl, self._dev, stream.cuda_stream
            )
        except BaseException:
            self._failed = True
            raise
        self._release_stream = stream
        self._pending = False

    def close(self):
        """Free the mappings after all ranks stop borrowing/posting the slots."""
        if not self._data_ptr:
            return
        if self._pending:
            raise RuntimeError("unreleased one-hop CCO SDMA gather")
        with torch.cuda.device(self._post_stream.device):
            self._post_stream.synchronize()
            if self._release_stream is not None:
                self._release_stream.synchronize()
            self._comm.destroy()
            self.buf_views = ()
            self._module.ext_vmm_free(self._data_ptr, 2 * _RANKS * self._capacity)
            self._data_ptr = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            logger.exception("Failed to close one-hop CCO SDMA AllGather")
