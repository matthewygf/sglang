"""CPU/meta tests for native MXFP4 admission and ordinary decode dispatch.

Run this file directly with CPU PyTorch. Isolate the backend method from the
server's optional GPU imports, and use real meta shapes/strides for both guards.
"""

import ast
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

SGLANG = Path(__file__).resolve().parents[5] / "python/sglang"
DSA = "sglang.kernels.ops.attention.dsa."
PREFILL = "sparse_mla_prefill_mxfp4_gfx950"
GATE = "SGLANG_MXFP4_NATIVE_DECODE_GFX950"
DEVICE = torch.device("cuda:3")


def load_wrapper(name):
    path = SGLANG / "kernels/ops/attention/dsa" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(DSA + name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "sglang.kernels.jit.utils": SimpleNamespace(
                cache_once=lambda fn: fn, load_jit=Mock(side_effect=AssertionError)
            ),
            DSA + "sparse_mla_decode_gfx950": SimpleNamespace(
                _merge_kernel=Mock(), num_splits_for=Mock()
            ),
        },
    ):
        spec.loader.exec_module(module)
    return module


def load_backend_method():
    path = SGLANG / "srt/layers/attention/dsa_backend.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    backend = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekSparseAttnBackend"
    )
    method = next(
        node
        for node in backend.body
        if isinstance(node, ast.FunctionDef) and node.name == "_forward_triton_decode"
    )
    namespace = {"os": os, "torch": torch}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[method.name]


class MockCudaMeta:
    """Only fake the device identity; all layout metadata is from PyTorch."""

    device = DEVICE

    def __init__(self, tensor):
        self.tensor = tensor

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def unsqueeze(self, dim):
        return MockCudaMeta(self.tensor.unsqueeze(dim))


def meta(*shape, dtype=torch.bfloat16):
    return MockCudaMeta(torch.empty(shape, device="meta", dtype=dtype))


def kv_meta(rows, stride=400):
    return MockCudaMeta(
        torch.empty_strided(
            (rows, 1, 400), (stride, 400, 1), device="meta", dtype=torch.uint8
        )
    )


class TestNativeMxfp4Cpu(unittest.TestCase):
    def test_byte_extent(self):
        old_rows = 0x7FFFFFFF // 400
        new_rows = 0xFFFFFFFF // 400
        cases = (
            (old_rows, 400, True),
            (old_rows + 1, 400, True),
            (new_rows, 400, True),
            (new_rows + 1, 400, False),
            (2, 0xFFFFFE60, True),  # (2 - 1) * stride + 400 == 0xfffffff0
            (2, 0xFFFFFE70, False),  # span == 4 GiB
            (1, 0xFFFFFFF0, True),
            (0, 0xFFFFFFF0, True),
            (1, 0x100000000, False),
            (0, 0x100000000, False),
            (1, 401, False),
            (1, 384, False),
        )
        for kind in ("decode", "prefill"):
            name = f"sparse_mla_{kind}_mxfp4_gfx950"
            supports = getattr(load_wrapper(name), "supports_" + name)
            q, qr = meta(1, 16, 512), meta(1, 16, 64)
            with (
                patch.object(torch.version, "hip", "mock"),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(gcnArchName="gfx950"),
                ),
            ):
                for rows, stride, expected in cases:
                    with self.subTest(kind=kind, rows=rows, stride=hex(stride)):
                        self.assertIs(
                            supports(q, qr, kv_meta(rows, stride), 512), expected
                        )

    def test_decode_dispatch(self):
        prefill = load_wrapper(PREFILL)
        forward = load_backend_method()
        triton = Mock()
        # Run every in-range batch, plus independent guard misses.
        cases = [({"bs": bs}, True) for bs in range(1, 129)]
        cases += [
            ({"flag": None}, False),
            ({"flag": "0"}, False),
            ({"arch": "gfx942"}, False),
            ({"heads": 16}, False),
            ({"bs": 0}, False),
            ({"bs": 129}, False),
            ({"topk": 1024}, False),
            ({"dcp": 2}, False),
            ({"mxfp4": False}, False),
            ({"kv": kv_meta(2, 0xFFFFFE60)}, True),
            ({"kv": kv_meta(2, 0xFFFFFE70)}, False),
            ({"kv": kv_meta(2, 402)}, False),
        ]
        with (
            patch.dict(
                sys.modules,
                {
                    DSA + PREFILL: prefill,
                    DSA + "triton_sparse_mla_decode": SimpleNamespace(
                        triton_sparse_mla_decode_splitk=triton
                    ),
                },
            ),
            patch.object(torch.version, "hip", "mock"),
            patch.object(torch.cuda, "get_device_properties") as props,
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=7),
            ) as stream,
            patch.object(prefill, "sparse_mla_split_mxfp4_gfx950") as native,
            patch.dict(os.environ),
        ):
            for kwargs, expected in cases:
                with self.subTest(**kwargs):
                    bs = kwargs.get("bs", 1)
                    heads = kwargs.get("heads", 12)
                    mxfp4 = kwargs.get("mxfp4", True)
                    backend = SimpleNamespace(
                        attn_dcp_size=kwargs.get("dcp", 1),
                        dsa_kv_cache_store_mxfp4=mxfp4,
                        _triton_sparse_mla_workspaces={},
                    )
                    q, qr = meta(bs, heads, 512), meta(bs, heads, 64)
                    kv = kwargs.get("kv", kv_meta(2))
                    table = meta(bs, kwargs.get("topk", 2048), dtype=torch.int32)
                    props.return_value = SimpleNamespace(
                        gcnArchName=kwargs.get("arch", "gfx950:sramecc+")
                    )
                    flag = kwargs.get("flag", "1")
                    if flag is None:
                        os.environ.pop(GATE, None)
                    else:
                        os.environ[GATE] = flag
                    for mock in (props, stream, triton, native):
                        mock.reset_mock()
                    out = torch.empty((1, bs, heads, 512), device="meta")
                    native.return_value = triton.return_value = out
                    self.assertEqual(
                        forward(backend, q, qr, kv, 512, table, 0.125).shape,
                        out.shape[1:],
                    )
                    if expected:
                        splits = 32 if bs <= 6 else 16 if bs <= 12 else 8
                        native.assert_called_once_with(
                            q, qr, kv, table, 0.125, splits, d_v=512, return_lse=False
                        )
                        props.assert_called_once_with(DEVICE)
                        triton.assert_not_called()
                        stream.assert_not_called()
                        self.assertEqual(backend._triton_sparse_mla_workspaces, {})
                    else:
                        native.assert_not_called()
                        stream.assert_called_once_with(DEVICE)
                        triton.assert_called_once()
                        args = triton.call_args.kwargs
                        self.assertIs(args["kv"], kv)
                        self.assertEqual(
                            args["indices"].shape, (bs, 1, table.shape[-1])
                        )
                        self.assertIs(
                            args["workspace"], backend._triton_sparse_mla_workspaces[7]
                        )
                        self.assertEqual(
                            args["kv_format"], "mxfp4" if mxfp4 else "auto"
                        )


if __name__ == "__main__":
    unittest.main()
