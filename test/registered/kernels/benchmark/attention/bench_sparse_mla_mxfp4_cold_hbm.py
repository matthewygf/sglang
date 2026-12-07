"""Stage 0 cold-HBM sparse MLA decode on MI355X. Run explicitly with --run.

Measures one full decode graph replay (including splits, combine, and any Q
quantization), excluding the preceding 2-GiB cache eviction and CPU overhead.
"""

import argparse
import math
import statistics
from functools import partial

import torch

ROWS = 3_145_728
EVICT_BYTES = 2 * 1024**3
WARMUPS = 20
SAMPLES = 100
BATCHES = (1, 4, 16, 32, 64, 128)
TOPK = 2048
D, DR = 512, 64
SCALE = 1 / math.sqrt(D + DR)


def make_pools(device, rng):
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
    from sglang.kernels.ops.quantization.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    kv4 = torch.empty((ROWS, 1, 400), device=device, dtype=torch.uint8)
    kv8 = torch.empty((ROWS, 1, 656), device=device, dtype=torch.uint8)
    # Encode identical source rows in both formats; bound peak setup memory.
    for start in range(1, ROWS, 32_768):
        end = min(start + 32_768, ROWS)
        k = torch.randn(
            (end - start, 1, D + DR), device=device, generator=rng
        ).bfloat16()
        loc = torch.arange(start, end, device=device, dtype=torch.int32)
        set_mla_kv_buffer_mxfp4(kv4, loc, k[..., :D], k[..., D:])
        kv8[start:end].copy_(
            quantize_k_cache(k.unsqueeze(1), dv=D).view(torch.uint8).squeeze(1)
        )
    # Slot zero is reserved by the MXFP4 writer and never sampled.
    return kv4, kv8


def make_arms(device, rng, kv4, kv8, heads, bs, prefix):
    from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import (
        sparse_mla_decode_gfx950,
    )
    from sglang.kernels.ops.attention.dsa.sparse_mla_decode_mxfp4_gfx950 import (
        sparse_mla_decode_mxfp4_gfx950,
    )
    from sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950 import (
        sparse_mla_decode_splits,
        sparse_mla_split_gfx950,
    )
    from sglang.kernels.ops.attention.dsa.sparse_mla_prefill_mxfp4_gfx950 import (
        sparse_mla_mxfp4_decode_splits,
        sparse_mla_split_mxfp4_gfx950,
    )
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
        triton_sparse_mla_decode_splitk,
    )

    q = torch.randn((bs, heads, D + DR), device=device, generator=rng).bfloat16()
    qn, qr = q[..., :D], q[..., D:]
    table = torch.full((bs, 1, TOPK), -1, dtype=torch.int32, device=device)
    # Select distinct slots uniformly over the full physical pool. Reuse the
    # same indices and Q for every arm.
    slots = torch.randperm(ROWS - 1, device=device, dtype=torch.int32, generator=rng)
    table[..., :prefix] = 1 + slots[: bs * prefix].view(bs, 1, prefix)
    lengths = torch.full((bs,), prefix, dtype=torch.int32, device=device)
    triton_args = {}
    if heads == 12:
        hip4 = partial(
            sparse_mla_split_mxfp4_gfx950,
            splits=sparse_mla_mxfp4_decode_splits(bs, TOPK),
        )
        hip8 = partial(sparse_mla_split_gfx950, splits=sparse_mla_decode_splits(bs))
    else:
        # 96 heads use the decode kernels for DCP-style valid prefixes and LSE.
        decode_args = dict(topk_length=lengths, expected_topk=prefix)
        hip4 = partial(sparse_mla_decode_mxfp4_gfx950, **decode_args)
        hip8 = partial(sparse_mla_decode_gfx950, **decode_args)
        triton_args = dict(
            lengths=lengths, expected_topk=prefix, return_lse=True, natural_lse=True
        )
    return {
        "400B HIP": partial(hip4, qn, qr, kv4, table, SCALE),
        "400B Triton": partial(
            triton_sparse_mla_decode_splitk,
            qn,
            qr,
            kv4,
            table,
            SCALE,
            kv_format="mxfp4",
            workspace=[],
            **triton_args,
        ),
        "656B FP8 HIP": partial(hip8, qn, qr, kv8, table, SCALE),
    }


def measure(arms, eviction):
    stream = torch.cuda.Stream(device=eviction.device)
    stream.wait_stream(torch.cuda.current_stream(eviction.device))
    with torch.cuda.stream(stream):
        for arm in arms.values():
            arm()  # compile and allocate workspace outside capture
        graphs, outputs = {}, {}
        for name, arm in arms.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs[name] = arm()
            graphs[name] = graph
        for _ in range(WARMUPS):
            for graph in graphs.values():
                graph.replay()

        # Check replay outputs before collecting any timing samples.
        values = {}
        for name, result in outputs.items():
            out = result[0] if isinstance(result, tuple) else result
            if not torch.isfinite(out).all().item() or not out.any().item():
                raise RuntimeError(f"{name}: non-finite or all-zero output")
            values[name] = out
        max_abs_diff = (
            (values["400B HIP"].float() - values["400B Triton"].float())
            .abs().max().item()
        )

        names = list(graphs)
        events = {name: [] for name in names}
        for i in range(SAMPLES):
            # Rotate arm order to avoid always measuring one arm first.
            for j in range(len(names)):
                name = names[(i + j) % len(names)]
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                eviction.add_(1)  # touch all 2 GiB on the same stream, outside timing
                start.record(stream)
                graphs[name].replay()
                end.record(stream)
                events[name].append((start, end))
    stream.synchronize()
    timings = {
        name: [1000 * start.elapsed_time(end) for start, end in pairs]
        for name, pairs in events.items()
    }

    return timings, max_abs_diff


@torch.inference_mode()
def run():
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Stage 0 requires ROCm on MI355X")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if (
        props.gcnArchName.split(":")[0] != "gfx950"
        or "MI355X" not in props.name.upper()
    ):
        raise RuntimeError(
            f"Stage 0 requires MI355X, found {props.name} ({props.gcnArchName})"
        )
    rng = torch.Generator(device=device).manual_seed(20261129)
    print(
        f"{props.name}: rows={ROWS}, eviction={EVICT_BYTES} B, warmups={WARMUPS}, cold samples={SAMPLES}/arm",
        flush=True,
    )
    kv4, kv8 = make_pools(device, rng)
    eviction = torch.zeros(EVICT_BYTES // 4, device=device, dtype=torch.int32)
    print("heads,prefix,batch,arm,p50_us,p95_us,min_us,max_us,mxfp4_max_abs_diff", flush=True)
    for heads, prefix in ((12, TOPK), (96, 256), (96, TOPK)):
        for bs in BATCHES:
            arms = make_arms(device, rng, kv4, kv8, heads, bs, prefix)
            timings, max_abs_diff = measure(arms, eviction)
            for name, samples in timings.items():
                p95 = sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
                print(
                    f"{heads},{prefix},{bs},{name},{statistics.median(samples):.3f},{p95:.3f},"
                    f"{min(samples):.3f},{max(samples):.3f},{max_abs_diff:.6g}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="opt in to GPU allocation, capture and timing",
    )
    if not parser.parse_args().run:
        parser.print_help()
        return
    run()


if __name__ == "__main__":
    main()
