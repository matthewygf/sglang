"""Opt-in, single-node TP8 ReduceScatter via native MORI CCO SDMA."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)
_RANKS = 8
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class MoriHipInitError(RuntimeError):
    """Fatal HIP state after MORI initialization; do not fall back."""


def clear_peer_access_already_enabled() -> None:
    # Avoid touching the runtime in CPU tests (including mocked HIP builds).
    if not torch.version.hip or not torch.cuda.is_initialized():
        return
    try:
        path = None
        try:
            with open("/proc/self/maps") as maps:
                for line in maps:
                    if "libamdhip64" in line:
                        path = line.split()[-1]
                        break
        except OSError:
            pass
        get_last_error = ctypes.CDLL(path or "libamdhip64.so").hipGetLastError
        get_last_error.argtypes = []
        get_last_error.restype = ctypes.c_int
        error = get_last_error()
    except (OSError, AttributeError) as exc:
        raise MoriHipInitError("Cannot check HIP error after MORI init") from exc
    # hipSuccess and hipErrorPeerAccessAlreadyEnabled (ROCm hip_runtime_api.h).
    if error not in (0, 704):
        raise MoriHipInitError(f"MORI init left unexpected HIP error {error}")


def _load_module():
    from sglang.kernels.jit.utils import load_jit

    # Must be the header from the same MORI build as the Python bindings:
    # the device communicator is a native C++ struct, not a stable wire ABI.
    include = Path(os.getenv("SGLANG_MORI_CCO_INCLUDE", "/sgl-workspace/mori/include"))
    header = include / "mori/cco/cco.hpp"
    digest = hashlib.sha256(header.read_bytes()).hexdigest()
    return load_jit(
        "mori_ccosdma_rs_hip",
        digest,
        cuda_files=["distributed/mori_ccosdma_rs_hip.cuh"],
        cuda_wrappers=[
            (name, f"mori_ccosdma_rs::{name}")
            for name in (
                "window_bytes",
                "has_queues",
                "init",
                "post",
                "post_and_wait",
                "consume",
            )
        ],
        extra_include_paths=[str(include.resolve())],
        extra_cuda_cflags=["-DBUILD_CCO_SDMA=1"],
    )


class CcoSdmaReduceScatter:
    """Bind one communicator to a fixed post stream and a fixed reduce stream.

    All ranks must enqueue the same collectives (order, shape, dtype). Callers
    order input producers before the post stream and output consumers after the
    reduce stream. SDMA reads the input directly; its local shard must stay
    unchanged until the reduction, and all input shards must stay unchanged
    until their SDMA reads complete. Keep buffers and this object alive across
    graph replays.
    Use one host submitter; do not run graphs for this object concurrently or
    interleave graph replay and eager calls on independent streams. When using
    two streams in a graph, capture on the post stream and join the reduce
    stream back into it before ending capture (the combined API does this).
    Serialize replays on the same stream, ordered after setup's post stream.
    """

    @classmethod
    def try_create(
        cls,
        tp_group,
        *,
        max_shard_bytes,
        post_stream,
        reduce_stream=None,
        enabled=False,
        sdma_queue_count=2,
        record_streams: bool = True,
    ):
        """Collective setup **outside capture**; return None on unavailable CCO/JIT.

        Opt-in is rank-uniform. Only setup uses CPU rendezvous. Once a post is
        launched there is no rank-local fallback. Both streams must belong to
        the local rank's GPU (MORI expects local device ordinal == LSA rank).
        With ``record_streams=False``, callers must order buffer reuse on the
        allocation stream after all CCO accesses.
        """
        if not enabled or tp_group.world_size != _RANKS or tp_group.cpu_group is None:
            return None
        group, rank, device = (
            tp_group.cpu_group,
            tp_group.rank_in_group,
            tp_group.device,
        )
        reduce_stream = post_stream if reduce_stream is None else reduce_stream
        error = None
        uid = None
        try:
            if torch.version.hip is None or not torch.cuda.is_available():
                raise RuntimeError("ROCm is required")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare CCO outside graph capture")
        except RuntimeError as exc:
            # Never enter any host rendezvous when called from a capture.
            logger.warning("CCO SDMA ReduceScatter unavailable: %s", exc)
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
                or reduce_stream.device != device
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
            group=group,
        )
        errors = [p[0] for p in peers if p[0] is not None]
        if errors or len({p[1:4] for p in peers}) != 1:
            logger.warning(
                "CCO SDMA ReduceScatter unavailable: %s",
                errors or "incompatible rank setup",
            )
            return None

        def agree(local_error):
            errors = [None] * _RANKS
            dist.all_gather_object(errors, local_error, group=group)
            return next((error for error in errors if error is not None), None)

        with torch.cuda.device(device):
            comm = cco.Communicator.init(
                _RANKS, rank, peers[0][4], per_rank_vmm=4 << 30
            )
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
                size = module.window_bytes(max_shard_bytes)
                error = None
                try:
                    memory = comm.alloc_mem(size)
                except Exception as exc:
                    error = str(exc)
                error = agree(error)
                if error is not None:
                    raise RuntimeError(error)
                window = comm.register_window(memory.ptr, size)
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
                        module.init(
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
                comm.destroy()
                raise
            if error is not None:
                comm.destroy()
                logger.warning("CCO SDMA ReduceScatter unavailable: %s", error)
                return None

        return cls(
            comm,
            window.handle,
            dev.ptr,
            module,
            max_shard_bytes,
            post_stream,
            reduce_stream,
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
        reduce_stream,
        record_streams: bool = True,
    ):
        self._comm = comm  # owns the registered window and device communicator
        self._window = window
        self._dev = dev
        self._module = module
        self._capacity = capacity
        self._post_stream = post_stream
        self._reduce_stream = reduce_stream
        self._record_streams = bool(record_streams)
        self._pending = None  # host enqueue pairing only, never an epoch or slot
        self._failed = False

    def close(self):
        """Release resources only after all ranks have drained and retired graphs."""
        if self._pending is not None:
            raise RuntimeError("unpaired CCO SDMA post")
        with torch.cuda.device(self._post_stream.device):
            self._comm.destroy()

    def _check_stream(self, stream, expected):
        if self._failed or not self._comm.is_valid:
            raise RuntimeError("CCO SDMA ReduceScatter is closed or failed")
        if stream != expected or torch.cuda.current_device() != stream.device.index:
            raise ValueError("use the configured stream and current HIP device")

    def _check_tensor(self, tensor):
        if (
            tensor.device != self._post_stream.device
            or tensor.dtype not in _DTYPES
            or tensor.ndim == 0
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                "expected a contiguous 16-byte-aligned HIP tensor (BF16/FP16/FP32)"
            )

    def _input_signature(self, input):
        self._check_tensor(input)
        bytes_per_shard = input.nbytes // _RANKS
        if input.shape[0] % _RANKS or not (
            0 < bytes_per_shard <= self._capacity and bytes_per_shard % 16 == 0
        ):
            raise ValueError(
                "input must have eight equal, 16-byte-aligned shards within capacity"
            )
        return (
            (input.shape[0] // _RANKS, *input.shape[1:]),
            input.dtype,
            bytes_per_shard,
        )

    def _check_output(self, output, signature, input):
        self._check_tensor(output)
        shape, dtype, bytes_per_shard = signature
        if output.shape != shape or output.dtype != dtype:
            raise ValueError("output must match one input shard")
        local_ptr = input.data_ptr() + self._post_stream.device.index * bytes_per_shard
        output_ptr = output.data_ptr()
        if 0 < abs(output_ptr - local_ptr) < bytes_per_shard:
            raise ValueError("output must not partially overlap the local input shard")

    def post_sdma(self, input, stream):
        """Enqueue PUT and local drain; also wait for arrivals on a single stream.

        Must be paired with wait_and_reduce before the next post.
        """
        self._check_stream(stream, self._post_stream)
        if self._pending is not None:
            raise RuntimeError("unpaired CCO SDMA post")
        signature = self._input_signature(input)
        if self._record_streams:
            input.record_stream(stream)
        try:
            post = (
                self._module.post_and_wait
                if self._post_stream == self._reduce_stream
                else self._module.post
            )
            post(
                self._window,
                self._dev,
                self._capacity,
                input.data_ptr(),
                signature[2],
                stream.cuda_stream,
            )
        except Exception:
            self._failed = True
            raise
        self._pending = (input, signature)

    def wait_and_reduce(self, output, stream):
        """Enqueue a GPU dependency on the post, the reduction, then credit release."""
        self._check_stream(stream, self._reduce_stream)
        if self._pending is None:
            raise RuntimeError("no CCO SDMA post to consume")
        input, signature = self._pending
        self._check_output(output, signature, input)
        _, dtype, bytes_per_shard = signature
        skip_wait = self._post_stream == self._reduce_stream
        try:
            if not skip_wait:
                stream.wait_stream(self._post_stream)
                if self._record_streams:
                    input.record_stream(stream)
            if self._record_streams:
                output.record_stream(stream)
            self._module.consume(
                self._window,
                self._dev,
                self._capacity,
                input.data_ptr(),
                output.data_ptr(),
                bytes_per_shard,
                _DTYPES.index(dtype),
                int(skip_wait),
                stream.cuda_stream,
            )
        except Exception:
            self._failed = True
            raise
        self._pending = None

    def reduce_scatter_async(self, output, input, stream):
        """Enqueue a complete ReduceScatter, with output ready in `stream` order."""
        self._check_output(output, self._input_signature(input), input)
        self.post_sdma(input, stream)
        self.wait_and_reduce(output, self._reduce_stream)
        if stream != self._reduce_stream:
            try:
                stream.wait_stream(self._reduce_stream)
            except Exception:
                self._failed = True
                raise
