# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for WholeKDA scheduling, workspace binding and replay checks."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch

from benchmarks.kernels.kda_verify.replay.verify_whole_kda import check_errors


@pytest.fixture(scope="module")
def kda():
    # Load the real binding and its relative imports without initializing vLLM's
    # accelerator plugins or requiring an Ascend TileLang compiler in CPU CI.
    directory = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops" / "tilelang"
    package = ModuleType("_test_tilelang_ops")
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


@pytest.mark.parametrize(
    ("batch", "atlas_850e", "tile_rows", "single", "simd", "paired"),
    [
        (1, True, 16, True, False, False),
        (9, True, 64, False, False, False),
        (10, True, 64, False, True, True),
        (10, False, 64, False, True, False),
        (11, True, 80, False, True, False),
        (50, True, 304, False, True, False),
        (51, True, 64, False, True, False),
    ],
)
@pytest.mark.parametrize("workspace_size", [None, 3, 5])
def test_whole_kda_dispatch(kda, batch, atlas_850e, tile_rows, single, simd, paired, workspace_size):
    # Meta tensors exercise shapes, dtype and view semantics without allocating the model.
    rows = batch * 6
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    op = kda.WholeKDA.__new__(kda.WholeKDA)
    op.config = (1e-6, -5, (10, 2, 3, 4, 5))
    op.paired_batch10 = atlas_850e
    for field in ("win", "wo", "wf", "wg", "cw", "conv", "state", "a", "dt", "nw", "corr", "kg"):
        setattr(op, field, object())
    workspace = None if workspace_size is None else op.allocate(x)[:workspace_size]
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        result = op(x, metadata, workspace)
    compile_kernel.assert_called_once_with(*op.config, tile_rows, single, simd, paired)
    compile_kernel.return_value.assert_called_once()
    args = compile_kernel.return_value.call_args.args
    assert args[0] is x and args[10] is metadata
    buffers = (args[4], args[14], args[3], args[16], args[17])
    padded = (rows + 63) // 64 * 64
    gates = ((rows + 31) // 32 * 32, 64, 128)
    assert [tuple(buf.shape) for buf in buffers] == [(padded, 24896), (rows, 8192), (padded, 4096), gates, gates]
    if workspace is not None:
        assert all(actual is expected for actual, expected in zip(buffers, workspace))
    assert result.shape == (rows, 4096)
    assert result._base is buffers[2]


@pytest.mark.parametrize("invalid", [0.012, float("nan")])
def test_replay_rejects_bad_gated_norm_even_when_final_projection_matches(invalid):
    errors = dict.fromkeys(("in_proj", "gated_norm", "o_proj", "conv", "correction", "kg"), 0.0)
    check_errors(errors)
    errors["gated_norm"] = invalid
    with pytest.raises(AssertionError, match="gated_norm"):
        check_errors(errors)
