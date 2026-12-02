# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for native projections, TileLang dispatch and replay checks."""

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
    # Meta tensors exercise native GEMMs and view semantics without allocating model weights.
    def tensor(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="meta", dtype=dtype)

    layer = SimpleNamespace(
        kv_cache=(tensor(82, 18, 24576), tensor(82, 64, 128, 128, dtype=torch.float32)),
        recoverssm_records=SimpleNamespace(
            correction=tensor(80, 64, 16, 128, dtype=torch.float32),
            key_gate=tensor(80, 64, 16, 256),
            decay_cache=tensor(80, 64, 16, 128),
            normalized_key_cache=tensor(80, 64, 16, 128),
        ),
        _conv_state_dim_first=False,
        kda_lower_bound=-5,
        in_proj_qkvbfg_a=SimpleNamespace(weight=tensor(24896, 4096)),
        o_proj=SimpleNamespace(weight=tensor(4096, 8192)),
        f_b_proj=SimpleNamespace(weight=tensor(8192, 128)),
        g_b_proj=SimpleNamespace(weight=tensor(8192, 128)),
        conv1d=SimpleNamespace(weight=tensor(24576, 1, 4)),
        A_log=tensor(64),
        dt_bias=tensor(8192),
        o_norm=SimpleNamespace(weight=tensor(128), eps=1e-6),
    )
    npu = SimpleNamespace(npu_format_cast=lambda weight, fmt: weight)
    with patch.dict(sys.modules, {"torch_npu": npu}), patch.object(torch, "npu", create=True) as device:
        device.get_device_name.return_value = "Ascend950DT_9581"
        return kda.FusedMiddle(layer)


@pytest.mark.parametrize(
    ("batch", "tokens", "board", "separate_gates", "fast_math", "input_rows", "output_rows"),
    [
        (1, 1, "Ascend950DT_9581", False, True, 1, 1),
        (4, 6, "Ascend950PR_958b", False, False, 24, 24),
        (5, 6, "Ascend950PR_958b", True, False, 30, 30),
        (7, 6, "Ascend950DT_9581", True, False, 54, 42),
        (5, 8, "Ascend950PR_958b", False, False, 40, 40),
        (5, 8, "Ascend950DT_9581", True, True, 40, 40),
        (10, 13, "Ascend950DT_9581", True, True, 143, 160),
        (32, 16, "Ascend950PR_958b", True, True, 512, 512),
        (51, 6, "Ascend950DT_9581", True, False, 306, 306),
    ],
)
@pytest.mark.parametrize("workspace_size", [None, 3, 5])
def test_native_projections_around_middle(
    kda, operator, batch, tokens, board, separate_gates, fast_math, input_rows, output_rows, workspace_size
):
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    operator.board = board
    workspace = None if workspace_size is None else operator.allocate(x)[:workspace_size]

    # A single recorder checks the order across native GEMMs and compiled launches.
    calls = Mock()
    calls.mm.side_effect = torch.mm
    with (
        patch.object(torch, "mm", calls.mm),
        patch.object(kda, "compile_gate", return_value=calls.gates),
        patch.object(kda, "compile_middle", return_value=calls.middle) as compile_middle,
    ):
        result = operator(x, metadata, workspace)

    names = [call[0] for call in calls.mock_calls]
    assert names == (["mm", "gates", "middle", "mm"] if separate_gates else ["mm", "middle", "mm"])
    compile_middle.assert_called_once_with(*operator.config, batch, tokens, separate_gates, fast_math)
    first, last = calls.mm.call_args_list
    assert first.args[0].shape == (input_rows, 4096)
    assert first.args[1]._base is operator.win
    assert last.args[0].shape == (output_rows, 8192)
    assert last.args[1]._base is operator.wo
    middle_args = calls.middle.call_args.args
    projected, gate_f, gate_g = middle_args[:3]
    normalized, correction, kg = middle_args[10:13]
    assert projected.shape == (rows, 24896)
    assert projected._base is first.kwargs["out"]._base
    assert middle_args[6] is metadata
    assert normalized.shape == (rows, 8192)
    assert correction is operator.corr and kg is operator.kg
    assert middle_args[13] is operator.decay and middle_args[14] is operator.normalized_key
    if separate_gates:
        assert calls.gates.call_args.args[0] is projected
        assert gate_f.shape == gate_g.shape == (rows, 8192)
    else:
        assert gate_f is operator.wf and gate_g is operator.wg
    assert result.shape == (rows, 4096)
    assert result._base is last.kwargs["out"]._base
    if workspace is not None:
        assert projected._base is workspace[0] and normalized._base is workspace[1] and result._base is workspace[2]


@pytest.mark.parametrize(("rows", "batch", "capacity"), [(0, 1, 16), (1, 2, 16), (17, 1, 18), (12, 2, 5)])
def test_rejects_invalid_window_before_projection(operator, rows, batch, capacity):
    operator.tokens_capacity = capacity
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(torch, "mm") as mm, pytest.raises(ValueError, match="tokens per request"):
        operator(x, metadata)
    mm.assert_not_called()


def test_rejects_batch_larger_than_record_store(operator):
    x = torch.empty(81, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, 81, dtype=torch.int32, device="meta")
    with patch.object(torch, "mm") as mm, pytest.raises(ValueError, match="records must cover every request"):
        operator(x, metadata)
    mm.assert_not_called()


@pytest.mark.parametrize("invalid", [0.012, float("nan")])
def test_replay_rejects_bad_gated_norm_even_when_final_projection_matches(invalid):
    errors = dict.fromkeys(("in_proj", "gated_norm", "o_proj", "conv", "correction", "kg"), 0.0)
    check_errors(errors)
    errors["gated_norm"] = invalid
    with pytest.raises(AssertionError, match="gated_norm"):
        check_errors(errors)
