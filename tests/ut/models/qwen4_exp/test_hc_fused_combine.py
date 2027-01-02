# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit coverage for fused HC combine dispatch in AscendTextGatedResidual."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend.models.qwen4_exp import hc_fused
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual


class _NpuTensorView:
    """Expose a CPU tensor as an NPU tensor for dispatch-only unit tests."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self.device = SimpleNamespace(type="npu")
        self.dtype = tensor.dtype
        self.shape = tensor.shape

    def dim(self) -> int:
        return self._tensor.dim()

    def is_contiguous(self) -> bool:
        return self._tensor.is_contiguous()

    def unsqueeze(self, dim: int) -> torch.Tensor:
        return self._tensor.unsqueeze(dim)

    def squeeze(self, dim: int) -> torch.Tensor:
        return self._tensor.squeeze(dim)

    def __getattr__(self, name: str):
        return getattr(self._tensor, name)


def _make_module(dim: int, hidden: int, lowrank: int, *, fused: bool = True):
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=lowrank, hc_per_branch_norm=True)
    module.hc_count = 4
    module.hidden_size = hidden
    module.use_combine = True
    module._textgr_enabled = True
    module._textgr_fused_combine = fused
    module._textgr_tilelang_combine = hc_fused._hc_tilelang_geometry(dim, lowrank)
    module._textgr_gamma = torch.ones(dim, dtype=torch.float32)
    module.input_mix_weight_down_block_inject = SimpleNamespace(
        weight=torch.empty((lowrank + 4, dim), dtype=torch.bfloat16)
    )
    module._textgr_up = torch.empty((dim, lowrank), dtype=torch.bfloat16)
    module.input_mix_weight_up = SimpleNamespace(weight=torch.empty((dim, lowrank), dtype=torch.bfloat16))
    module._textgr_nz_down = None
    module._textgr_nz_up = None
    return module


@pytest.mark.parametrize(
    ("dim", "hidden", "lowrank", "rows"),
    [
        (10240, 2560, 320, 1),
        (10240, 2560, 320, 4),
        (10240, 2560, 320, 256),
        (8192, 2048, 256, 1),
        (8192, 2048, 256, 4),
        (8192, 2048, 256, 256),
    ],
)
def test_fused_combine_dispatches_expected_arguments(monkeypatch, dim, hidden, lowrank, rows):
    module = _make_module(dim, hidden, lowrank)
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", "all")
    calls = []

    def fake_op(x, w_down, w_up, w_gate, gamma, block, inj, channels, eps):
        calls.append((x.shape, block.shape, inj.shape, channels, eps))
        return (
            torch.zeros((1, rows, hidden), dtype=torch.bfloat16),
            torch.zeros((1, rows, 4), dtype=torch.bfloat16),
            torch.zeros((1, rows, dim), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(hc_fused, "_get_hc_fused_combine_op", lambda: fake_op)
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda *args: pytest.fail("fused path must not call combine_final"),
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda *args, **kwargs: pytest.fail("fused path must not call vendor mix"),
    )

    x = _NpuTensorView(torch.zeros((rows, dim), dtype=torch.bfloat16))
    block = _NpuTensorView(torch.zeros((rows, hidden), dtype=torch.bfloat16))
    inj = _NpuTensorView(torch.zeros((rows, 4), dtype=torch.bfloat16))

    combined, mixed, injection = module.combine_and_mix(x, block, inj)

    assert combined.shape == (rows, dim)
    assert mixed.shape == (rows, hidden)
    assert injection.shape == (rows, 4)
    assert calls == [((1, rows, dim), (1, rows, hidden), (1, rows, 4), 4, 1e-6)]


@pytest.mark.parametrize(
    ("rows", "dim", "hidden", "lowrank"),
    [
        (257, 10240, 2560, 320),
        (1, 7168, 2048, 256),
    ],
)
def test_fused_combine_falls_back_for_unsupported_inputs(monkeypatch, rows, dim, hidden, lowrank):
    module = _make_module(dim, hidden, lowrank, fused=True)
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", "all")

    monkeypatch.setattr(
        hc_fused,
        "_get_hc_fused_combine_op",
        lambda: pytest.fail("unsupported inputs must not query fused op"),
    )
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda x, block, inj, hc_count: "combined_after_combine",
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda combined, *args, **kwargs: ("mixed", "injection"),
    )

    x = _NpuTensorView(torch.zeros((rows, dim), dtype=torch.bfloat16))
    block = _NpuTensorView(torch.zeros((rows, hidden), dtype=torch.bfloat16))
    inj = _NpuTensorView(torch.zeros((rows, 4), dtype=torch.bfloat16))

    assert module.combine_and_mix(x, block, inj) == (
        "combined_after_combine",
        "mixed",
        "injection",
    )


@pytest.mark.parametrize(
    ("block_none", "inj_none"),
    [(True, False), (False, True), (True, True)],
)
def test_fused_combine_skips_missing_pending_tensors(monkeypatch, block_none, inj_none):
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", "all")
    monkeypatch.setattr(
        hc_fused,
        "_get_hc_fused_combine_op",
        lambda: pytest.fail("missing pending tensors must not use fused combine"),
    )
    combined = torch.zeros((4, 10240), dtype=torch.bfloat16)
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda x, block, inj, hc_count: combined,
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda *args, **kwargs: ("mixed", "injection"),
    )

    x = _NpuTensorView(torch.zeros((4, 10240), dtype=torch.bfloat16))
    block = None if block_none else _NpuTensorView(torch.zeros((4, 2560), dtype=torch.bfloat16))
    inj = None if inj_none else _NpuTensorView(torch.zeros((4, 4), dtype=torch.bfloat16))
    w_down = torch.empty((320, 10240), dtype=torch.bfloat16)
    w_up = torch.empty((10240, 320), dtype=torch.bfloat16)
    w_gate = torch.empty((4, 10240), dtype=torch.bfloat16)
    gamma = torch.ones(10240, dtype=torch.float32)

    assert hc_fused._hc_combine_and_mix_impl(x, block, inj, w_down, w_up, w_gate, gamma, 1e-6, 4) == (
        combined,
        "mixed",
        "injection",
    )


def test_fused_combine_disabled_uses_legacy_path(monkeypatch):
    module = _make_module(10240, 2560, 320, fused=False)

    monkeypatch.setattr(
        AscendTextGatedResidual,
        "combine",
        lambda self, x, block, inj: "combined_after_combine",
    )
    monkeypatch.setattr(
        AscendTextGatedResidual,
        "mix",
        lambda self, combined: (combined, "mixed", "injection"),
    )

    x = _NpuTensorView(torch.zeros((1, 10240), dtype=torch.bfloat16))
    block = _NpuTensorView(torch.zeros((1, 2560), dtype=torch.bfloat16))
    inj = _NpuTensorView(torch.zeros((1, 4), dtype=torch.bfloat16))

    assert module.combine_and_mix(x, block, inj) == (
        "combined_after_combine",
        "mixed",
        "injection",
    )


def test_combine_and_mix_defers_row_limit_to_runtime_op(monkeypatch):
    """torch.compile drops shape guards; >256 rows must reach the opaque op."""
    module = _make_module(10240, 2560, 320, fused=True)
    calls = []

    def fake_dispatch(*args):
        calls.append(args)
        return "combined", "mixed", "injection"

    monkeypatch.setattr(hc_fused, "_hc_combine_and_mix_op", fake_dispatch)

    x = _NpuTensorView(torch.zeros((257, 10240), dtype=torch.bfloat16))
    block = _NpuTensorView(torch.zeros((257, 2560), dtype=torch.bfloat16))
    inj = _NpuTensorView(torch.zeros((257, 4), dtype=torch.bfloat16))

    assert module.combine_and_mix(x, block, inj) == (
        "combined",
        "mixed",
        "injection",
    )
    assert len(calls) == 1
    assert calls[0][0] is x
    assert calls[0][1] is block
    assert calls[0][2] is inj


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("off", "off"),
        ("0", "off"),
        ("prefill", "prefill"),
        ("eager", "prefill"),
        ("all", "all"),
        ("1", "all"),
    ],
)
def test_fused_combine_mode_parsing(monkeypatch, raw, expected):
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", None)
    monkeypatch.setenv("VLLM_ASCEND_HC_FUSED_COMBINE", raw)
    assert hc_fused._hc_fused_combine_mode() == expected


def test_prefill_mode_skips_fused_during_graph_capture(monkeypatch):
    module = _make_module(10240, 2560, 320, fused=True)
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", "prefill")
    fused_rows = []

    def fake_op(x, *args):
        fused_rows.append(int(x.shape[1]))
        rows = int(x.shape[1])
        return (
            torch.zeros((1, rows, 2560), dtype=torch.bfloat16),
            torch.zeros((1, rows, 4), dtype=torch.bfloat16),
            torch.zeros((1, rows, 10240), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(hc_fused, "_get_hc_fused_combine_op", lambda: fake_op)
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda x, block, inj, hc_count: torch.zeros((x.shape[0], x.shape[1]), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda combined, *args, **kwargs: (
            torch.zeros((combined.shape[0], 2560), dtype=torch.bfloat16),
            torch.zeros((combined.shape[0], 4), dtype=torch.bfloat16),
        ),
    )

    def call(rows):
        x = _NpuTensorView(torch.zeros((rows, 10240), dtype=torch.bfloat16))
        block = _NpuTensorView(torch.zeros((rows, 2560), dtype=torch.bfloat16))
        inj = _NpuTensorView(torch.zeros((rows, 4), dtype=torch.bfloat16))
        return module.combine_and_mix(x, block, inj)

    monkeypatch.setattr(hc_fused, "_in_aclgraph_capture_or_warmup", lambda: True)
    call(4)
    assert fused_rows == []

    monkeypatch.setattr(hc_fused, "_in_aclgraph_capture_or_warmup", lambda: False)
    call(4)
    assert fused_rows == [4]


class _FakeTileLangOps:
    HAS_TILELANG = True

    def __init__(self, result=("tl_combined", "tl_mixed", "tl_injection")):
        self.result = result
        self.calls = []

    def can_run(self, *args, **kwargs):
        return True

    def hc_combine_and_mix(self, residual, *args, **kwargs):
        self.calls.append((tuple(residual.shape), residual.device.type))
        return self.result


def _qwen4_inputs(rows):
    return (
        _NpuTensorView(torch.zeros((rows, 8192), dtype=torch.bfloat16)),
        _NpuTensorView(torch.zeros((rows, 2048), dtype=torch.bfloat16)),
        _NpuTensorView(torch.zeros((rows, 4), dtype=torch.bfloat16)),
    )


def test_tilelang_dispatch_runs_for_qwen4_before_r9_fused(monkeypatch):
    module = _make_module(8192, 2048, 256, fused=False)
    fake_ops = _FakeTileLangOps()
    monkeypatch.setattr(hc_fused._STATE, "tilelang_ops", fake_ops)
    monkeypatch.setattr(hc_fused._STATE, "tilelang_failed", False)
    monkeypatch.setattr(hc_fused._STATE, "tilelang_import_failed", False)
    monkeypatch.delenv("VLLM_ASCEND_HC_TILELANG", raising=False)
    monkeypatch.setattr(
        hc_fused,
        "_get_hc_fused_combine_op",
        lambda: pytest.fail("TileLang path must win over r9 fused path"),
    )
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda *args: pytest.fail("TileLang path must not call combine_final"),
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda *args, **kwargs: pytest.fail("TileLang path must not call vendor mix"),
    )

    x, block, inj = _qwen4_inputs(4)
    result = module.combine_and_mix(x, block, inj)

    assert result == ("tl_combined", "tl_mixed", "tl_injection")
    assert fake_ops.calls == [((4, 8192), "npu")]


def test_tilelang_disabled_qwen4_falls_back_two_stage(monkeypatch):
    module = _make_module(8192, 2048, 256, fused=False)
    monkeypatch.setenv("VLLM_ASCEND_HC_TILELANG", "0")
    monkeypatch.setattr(hc_fused._STATE, "tilelang_failed", False)
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", "off")
    monkeypatch.setattr(
        hc_fused,
        "_get_hc_tilelang_ops",
        lambda: pytest.fail("disabled TileLang must not be queried"),
    )
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda x, block, inj, hc_count: "combined_after_combine",
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda combined, *args, **kwargs: ("mixed", "injection"),
    )

    x, block, inj = _qwen4_inputs(4)
    assert module.combine_and_mix(x, block, inj) == (
        "combined_after_combine",
        "mixed",
        "injection",
    )


def test_tilelang_skips_large_rows_for_qwen4(monkeypatch):
    module = _make_module(8192, 2048, 256, fused=False)
    fake_ops = _FakeTileLangOps()
    monkeypatch.setattr(fake_ops, "can_run", lambda *args, **kwargs: pytest.fail("rows > 64 must skip TileLang"))
    monkeypatch.setattr(hc_fused._STATE, "tilelang_ops", fake_ops)
    monkeypatch.setattr(hc_fused._STATE, "tilelang_failed", False)
    monkeypatch.setattr(hc_fused._STATE, "tilelang_import_failed", False)
    monkeypatch.delenv("VLLM_ASCEND_HC_TILELANG", raising=False)
    monkeypatch.setattr(hc_fused._STATE, "fused_combine_mode", "off")
    monkeypatch.setattr(
        hc_fused,
        "combine_final",
        lambda x, block, inj, hc_count: "combined_after_combine",
    )
    monkeypatch.setattr(
        hc_fused,
        "_vendor_text_gated_residual",
        lambda combined, *args, **kwargs: ("mixed", "injection"),
    )

    x, block, inj = _qwen4_inputs(128)
    assert module.combine_and_mix(x, block, inj) == (
        "combined_after_combine",
        "mixed",
        "injection",
    )


def test_tilelang_geometry_restricted_to_qwen4(monkeypatch):
    assert hc_fused._hc_tilelang_geometry(8192, 256)
    assert not hc_fused._hc_tilelang_geometry(10240, 320)
    assert not hc_fused._hc_tilelang_geometry(8192, 320)


def test_prepare_hc_tilelang_precompiles_and_prepares_workspaces(monkeypatch):
    calls: list[tuple] = []

    class FakeOps:
        HAS_TILELANG = True

        def precompile(self, geometries, buckets, quiet):
            calls.append(("precompile", tuple(geometries), tuple(buckets), quiet))

        def prepare_workspaces(self, device, geometries, buckets):
            calls.append(("workspaces", str(device), tuple(geometries), tuple(buckets)))

    class FakeDevice:
        def __str__(self):
            return "npu:0"

    monkeypatch.setattr(hc_fused._STATE, "tilelang_ops", FakeOps())
    monkeypatch.setattr(hc_fused._STATE, "tilelang_prepared", set())
    monkeypatch.setattr(hc_fused._STATE, "tilelang_failed", False)
    monkeypatch.delenv("VLLM_ASCEND_HC_TILELANG", raising=False)

    hc_fused._prepare_hc_tilelang(FakeDevice())
    hc_fused._prepare_hc_tilelang(FakeDevice())

    assert calls == [
        ("precompile", ("qwen4",), (16, 32, 64), True),
        ("workspaces", "npu:0", ("qwen4",), (16, 32, 64)),
    ]
