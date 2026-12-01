"""Reserve gfx950 runtime memory outside torch's allocator."""

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported


def reserve_runtime_memory(*, device: str, gpu_id: int) -> None:
    # HSA allocates a new hardware queue's scratch outside torch and aborts the process
    # (HSA_STATUS_ERROR_OUT_OF_RESOURCES) when none is free, so cap torch's share.
    reserve_gb = envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.get()
    if envs.SGLANG_AMD_SDMA_OVERLAP.get():
        # CCO SDMA allocates ~1.0 GiB of windows at TP8 (the shared RS/AG inbox
        # plus the 1-hop AG window) + peer mappings + Anvil SDMA queues +
        # side-stream AQL scratch outside torch's allocator.
        reserve_gb += 2.0
    if not (device == "cuda" and reserve_gb > 0 and is_gfx95_supported()):
        return
    total = torch.cuda.get_device_properties(gpu_id).total_memory
    torch.cuda.set_per_process_memory_fraction(
        1.0 - reserve_gb * (1 << 30) / total, gpu_id
    )
