# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for WholeKDA scheduling, workspace binding and replay checks."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.kda_verify_utils import check_errors


@pytest.fixture(scope="module")
def kda():
    # Load the real binding and its relative imports without initializing vLLM's
    # accelerator plugins or requiring an Ascend TileLang compiler in CPU CI.
    directory = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops" / "tilelang" / "megaKda"
    package = ModuleType("_test_mega_kda")
    package.__path__ = [str(directory)]
    placeholders = {
        name: Mock()
        for name in (
            "tilelang",
            "tilelang.ascend",
            "tilelang.ascend.language",
            "tilelang.language",
            "tilelang.language.builtin",
            "tvm",
        )
    }
    with patch.dict(sys.modules, {package.__name__: package, **placeholders}):
        spec = importlib.util.spec_from_file_location(f"{package.__name__}.kda", directory / "kda.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def operator(kda):
    op = kda.WholeKDA.__new__(kda.WholeKDA)
    op.config = (1e-6, -5, (10, 2, 3, 4, 5, 16, 16))
    op.tokens_capacity = 16
    op.paired_batch10 = True
    for field in ("win", "wo", "wf", "wg", "cw", "conv", "state", "a", "dt", "nw", "corr", "kg"):
        setattr(op, field, object())
    return op


@pytest.mark.parametrize(
    ("batch", "tokens", "atlas_850e", "tile_rows", "single", "simd", "paired"),
    [
        (1, 6, True, 16, True, False, False),
        (9, 6, True, 64, False, False, False),
        (10, 6, True, 64, False, True, True),
        (10, 6, False, 64, False, True, False),
        (11, 6, True, 80, False, True, False),
        (50, 6, True, 304, False, True, False),
        (51, 6, True, 320, False, True, False),
        (31, 10, False, 320, False, True, False),
        (32, 16, False, 512, False, True, False),
        (57, 9, False, 288, False, True, False),
        (60, 10, False, 320, False, True, False),
        (1, 16, True, 16, True, False, False),
        (2, 9, False, 32, False, False, False),
        (50, 16, True, 416, False, True, False),
    ],
)
@pytest.mark.parametrize("workspace_size", [None, 3, 5])
def test_whole_kda_dispatch(kda, operator, batch, tokens, atlas_850e, tile_rows, single, simd, paired, workspace_size):
    # Meta tensors exercise shapes, dtype and view semantics without allocating the model.
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    op = operator
    op.paired_batch10 = atlas_850e
    workspace = None if workspace_size is None else op.allocate(x)[:workspace_size]
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        result = op(x, metadata, workspace)
    compile_kernel.assert_called_once_with(*op.config, tile_rows, single, simd, paired, tokens)
    compile_kernel.return_value.assert_called_once()
    args = compile_kernel.return_value.call_args.args
    assert args[0] is x and args[10] is metadata
    buffers = (args[4], args[14], args[3], args[16], args[17])
    padded = (rows + 63) // 64 * 64
    gates = ((rows + 31) // 32 * 32, 64, 128)
    assert [tuple(buf.shape) for buf in buffers] == [(padded, 24896), (rows, 8192), (padded, 4096), gates, gates]
    assert (rows + tile_rows - 1) // tile_rows * tile_rows <= padded
    if workspace is not None:
        assert all(actual is expected for actual, expected in zip(buffers, workspace))
    assert result.shape == (rows, 4096)
    assert result._base is buffers[2]


@pytest.mark.parametrize("tokens", range(1, 17))
def test_each_window_length_launches_one_kernel(kda, operator, tokens):
    batch = 10
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        assert operator(x, metadata).shape == x.shape
    compile_kernel.assert_called_once_with(*operator.config, ((rows + 15) // 16) * 16, False, True, tokens == 6, tokens)
    compile_kernel.return_value.assert_called_once()


@pytest.mark.parametrize(("tokens", "separate_gates"), [(8, False), (9, True), (16, True)])
def test_single_request_gate_schedule(kda, tokens, separate_gates):
    config = SimpleNamespace(batch=1, tokens=tokens, tile_rows=16, simd=False)
    phase = SimpleNamespace(
        kernel_source='extern "C" __global__ void main_kernel(int32_t B) {\n}',
        device_mod=SimpleNamespace(functions={}),
    )
    with (
        patch.object(kda, "program"),
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "small_batch_program") as middle,
    ):
        source, _, _ = kda.compose(config, (), lambda _: phase)
    assert middle.call_args.kwargs["batch_gates"] is separate_gates
    assert ("piece_g(B);" in source) is separate_gates


@pytest.mark.parametrize(("rows", "batch", "capacity"), [(0, 1, 16), (10, 0, 16), (11, 2, 16), (17, 1, 17), (6, 1, 5)])
def test_invalid_window_rejected_before_compilation(kda, operator, rows, batch, capacity):
    operator.tokens_capacity = capacity
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel, pytest.raises(ValueError):
        operator(x, metadata)
    compile_kernel.assert_not_called()


@pytest.mark.parametrize("invalid", [0.012, float("nan")])
def test_replay_rejects_bad_gated_norm_even_when_final_projection_matches(invalid):
    errors = dict.fromkeys(("in_proj", "gated_norm", "o_proj", "conv", "correction", "kg"), 0.0)
    check_errors(errors)
    errors["gated_norm"] = invalid
    with pytest.raises(AssertionError, match="gated_norm"):
        check_errors(errors)
