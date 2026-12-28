# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU unit tests for opt-in persistent 2D-burst TextGR Triton dispatch."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.ops.triton.qwen4_exp.hc_persistent import (
    can_use_hc_persistent_down_silu,
    can_use_hc_persistent_gate_mix,
    can_use_hc_persistent_norm,
)


def _fake_npu_tensor(shape: tuple[int, ...], *, stride: tuple[int, ...] | None = None, contiguous: bool = True):
    return SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        ndim=len(shape),
        shape=shape,
        stride=lambda axis: (stride[axis] if stride is not None else 1),
        is_contiguous=lambda: contiguous,
        numel=lambda: int(torch.Size(shape).numel()),
    )


def test_persistent_env_defaults_are_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS", raising=False)
    assert envs.VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT is False
    assert envs.VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS is None

    monkeypatch.setenv("VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT", "1")
    monkeypatch.setenv("VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS", "2048")
    assert envs.VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT is True
    assert envs.VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS == 2048


@pytest.mark.parametrize(
    ("rows", "dim", "hc_count", "w_elems", "expected"),
    [
        (1, 8192, 4, 8192, False),
        (15, 8192, 4, 8192, False),
        (16, 8192, 4, 8192, True),
        (4096, 8192, 4, 2048, True),
        (8192, 8192, 4, 8192, True),
        (64, 8192, 2, 8192, False),
        (64, 6144, 4, 6144, False),
        (64, 8192, 4, 4096, False),
    ],
)
def test_can_use_hc_persistent_norm_predicates(rows, dim, hc_count, w_elems, expected):
    x = _fake_npu_tensor((rows, dim))
    w = _fake_npu_tensor((w_elems,))
    inj = _fake_npu_tensor((rows, 4))
    blk = _fake_npu_tensor((rows, dim // hc_count))
    assert can_use_hc_persistent_norm(x, w, hc_count, inj, blk) is expected


def test_can_use_hc_persistent_norm_validates_block_output():
    x = _fake_npu_tensor((64, 8192))
    w = _fake_npu_tensor((8192,))
    inj = _fake_npu_tensor((64, 4))
    assert can_use_hc_persistent_norm(x, w, 4, inj, _fake_npu_tensor((64, 2048))) is True
    assert can_use_hc_persistent_norm(x, w, 4, inj, _fake_npu_tensor((64, 2048), stride=(4096, 2))) is False
    assert can_use_hc_persistent_norm(x, w, 4, inj, _fake_npu_tensor((64, 1024))) is False
    cpu_blk = SimpleNamespace(
        device=SimpleNamespace(type="cpu"), ndim=2, shape=(64, 2048), stride=lambda axis: 1
    )
    assert can_use_hc_persistent_norm(x, w, 4, inj, cpu_blk) is False


def test_can_use_hc_persistent_down_silu_and_gate_mix():
    assert can_use_hc_persistent_down_silu(_fake_npu_tensor((16, 272)), 256, 4) is True
    assert can_use_hc_persistent_down_silu(_fake_npu_tensor((8, 272)), 256, 4) is False
    assert can_use_hc_persistent_down_silu(_fake_npu_tensor((64, 256)), 256, 4) is False
    assert can_use_hc_persistent_down_silu(torch.empty((64, 272)), 256, 4) is False

    x = _fake_npu_tensor((64, 8192))
    g = _fake_npu_tensor((64, 8192))
    assert can_use_hc_persistent_gate_mix(x, g, 4) is True
    assert can_use_hc_persistent_gate_mix(_fake_npu_tensor((8, 8192)), _fake_npu_tensor((8, 8192)), 4) is False
    assert can_use_hc_persistent_gate_mix(x, _fake_npu_tensor((64, 4096)), 4) is False


def test_prefill_min_rows_gating_in_hc_fused(monkeypatch):
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    parsed = ast.parse(path.read_text(encoding="utf-8")).body
    max_rows_assign = next(
        n
        for n in parsed
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_HC_DECOMPOSED_MAX_ROWS" for t in n.targets)
    )
    cls_node = next(n for n in parsed if isinstance(n, ast.ClassDef) and n.name == "AscendTextGatedResidual")
    prefill_min = {"val": 0}
    scope = {
        "GatedResidual": object,
        "torch": torch,
        "_hc_decomposed_scope_active": lambda: False,
        "_hc_prefill_min_rows": lambda: prefill_min["val"],
    }
    exec(compile(ast.Module(body=[max_rows_assign, cls_node], type_ignores=[]), str(path), "exec"), scope)
    cls = scope["AscendTextGatedResidual"]
    mod = SimpleNamespace(
        _textgr_gamma=torch.ones((128,), dtype=torch.float32),
        _textgr_nz_down=torch.ones((16, 128), dtype=torch.bfloat16),
        _textgr_nz_up=torch.ones((128, 16), dtype=torch.bfloat16),
        hyper_hidden_size=128,
    )
    assert cls._can_mix_textgr_nz(mod, torch.ones((4096, 128), dtype=torch.bfloat16)) is False
    prefill_min["val"] = 2048
    assert cls._can_mix_textgr_nz(mod, torch.ones((1024, 128), dtype=torch.bfloat16)) is False
    assert cls._can_mix_textgr_nz(mod, torch.ones((2048, 128), dtype=torch.bfloat16)) is True
    assert cls._can_mix_textgr_nz(mod, torch.ones((8192, 128), dtype=torch.bfloat16)) is True
    non_contig = torch.ones((2048, 256), dtype=torch.bfloat16)[:, ::2]
    assert cls._can_mix_textgr_nz(mod, non_contig) is False


def test_hc_prefill_min_rows_resolves_from_hardware_profile(monkeypatch):
    import ast
    from pathlib import Path

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    parsed = ast.parse(path.read_text(encoding="utf-8")).body
    fn_nodes = [
        n
        for n in parsed
        if isinstance(n, ast.FunctionDef) and n.name in {"_hc_persistent_enabled", "_hc_prefill_min_rows"}
    ]
    current_profile = {"val": get_hardware_profile(AscendDeviceType.A5)}
    scope = {
        "envs": envs,
        "HardwareCapability": HardwareCapability,
        "get_current_hardware_profile": lambda: current_profile["val"],
    }
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), str(path), "exec"), scope)
    resolve = scope["_hc_prefill_min_rows"]

    monkeypatch.delenv("VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS", raising=False)
    assert resolve() == 0

    monkeypatch.setenv("VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT", "1")
    assert resolve() == 2048

    current_profile["val"] = get_hardware_profile(AscendDeviceType.A3)
    assert resolve() == 2048

    current_profile["val"] = get_hardware_profile(AscendDeviceType.A2)
    assert resolve() == 0

    monkeypatch.setenv("VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS", "4096")
    assert resolve() == 4096

    monkeypatch.setenv("VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS", "0")
    assert resolve() == 0
