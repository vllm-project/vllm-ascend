# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only host layout and real-wrapper argument checks; no Triton import."""

import ast
from pathlib import Path

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/step5/summary_update.py"


class LaunchRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


@pytest.fixture
def host_functions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    names = {"summary_layout", "_summary_quantization_layout", "update_decode", "update_verify", "update_prefill"}
    selected: list[ast.stmt] = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {
        "torch": torch,
        "PROXY_DIM": 256,
        "REGION_SIZE": 8,
        "RING_ROW_ELEMENTS": 512,
        "DENOMINATOR_FLOOR": 1e-20,
        "METADATA_WIDTH": 10,
    }
    for name in ("_update_decode", "_update_verify", "_update_prefill", "_write_ring"):
        scope[name] = LaunchRecorder()
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), scope)
    scope["kernel_parameters"] = {
        node.name: [arg.arg for arg in node.args.args]
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_update_")
    }
    return scope


def _padded_cache():
    backing = torch.zeros((2, 16, 288), dtype=torch.uint8)
    mean = backing[..., :256].view(torch.int8)
    scale = backing[..., 256:].view(torch.float16)[..., :1]
    return backing, mean, scale


def test_interleaved_288_byte_cache(host_functions):
    _, mean, scale = _padded_cache()
    result = host_functions["_summary_quantization_layout"](mean, scale)
    assert result[0] is scale
    assert result[1:] == (288, 2304, 144, True)
    assert host_functions["summary_layout"](mean) == (4608, 128)


@pytest.mark.parametrize("bad_layout", ["missing", "compact", "unaligned", "short_tail"])
def test_invalid_int8_scale_layout_rejected(host_functions, bad_layout):
    _, mean, scale = _padded_cache()
    if bad_layout == "missing":
        scale = None
    elif bad_layout == "compact":
        scale = torch.empty((2, 16, 1), dtype=torch.float16)
    elif bad_layout == "unaligned":
        backing = torch.empty(2 * 16 * 16 + 1, dtype=torch.float16)
        scale = backing[1:].as_strided((2, 16, 1), (256, 16, 1))
    else:
        scale = torch.empty_strided((2, 16, 1), (256, 16, 1), dtype=torch.float16)
    with pytest.raises(ValueError):
        host_functions["_summary_quantization_layout"](mean, scale)


def test_fp8_layout_without_scale_preserved(host_functions):
    mean = torch.zeros((2, 19, 256), dtype=torch.uint8)[:, :16]
    result = host_functions["_summary_quantization_layout"](mean, None)
    assert result[0] is mean
    assert result[1:] == (256, 0, 0, False)
    assert host_functions["summary_layout"](mean) == (19 * 256, 128)


@pytest.mark.parametrize("operation", ["decode", "verify", "prefill"])
def test_wrapper_passes_cache_views_and_all_strides(host_functions, operation):
    _, mean, scale = _padded_cache()
    key = torch.zeros((2, 1, 256), dtype=torch.bfloat16)
    z = key.clone()
    slots = torch.tensor([7, 15], dtype=torch.int64)
    positions = slots.clone()
    bases = torch.tensor([0, 16], dtype=torch.int64)
    ring = torch.zeros((32, 512), dtype=torch.bfloat16)
    if operation == "decode":
        host_functions["update_decode"](key[:, 0], z[:, 0], slots, positions, bases, mean, ring, 16, mean_scale=scale)
    elif operation == "verify":
        host_functions["update_verify"](
            key,
            z,
            slots,
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([8, 16], dtype=torch.int32),
            bases,
            mean,
            ring,
            16,
            mean_scale=scale,
        )
    else:
        host_functions["update_prefill"](
            key, z, torch.zeros((2, 10), dtype=torch.int64), positions, bases, slots, mean, ring, 16, mean_scale=scale
        )
    kernel = "_update_" + operation
    _, args, kwargs = host_functions[kernel].calls[0]
    parameters = host_functions["kernel_parameters"][kernel]
    assert len(args) == len(parameters), "Wrapper launch does not match the real JIT kernel signature"
    bound = dict(zip(parameters, args))
    assert bound["mean_ptr"] is mean and bound["mean_scale_ptr"] is scale and bound["ring_ptr"] is ring
    assert {
        name: bound[name]
        for name in (
            "MEAN_BLOCK_STRIDE",
            "BLOCK_TOKENS",
            "MEAN_REGION_STRIDE",
            "SCALE_BLOCK_STRIDE",
            "SCALE_REGION_STRIDE",
            "INT8_SUMMARY",
        )
    } == {
        "MEAN_BLOCK_STRIDE": 4608,
        "BLOCK_TOKENS": 128,
        "MEAN_REGION_STRIDE": 288,
        "SCALE_BLOCK_STRIDE": 2304,
        "SCALE_REGION_STRIDE": 144,
        "INT8_SUMMARY": True,
    }
    assert kwargs["enable_fp_fusion"] is False
