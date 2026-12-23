# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fused decode shared-expert gate projection + sigmoid + mul (+ add)."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ops.fused_moe import shared_experts as shared_experts_module
from vllm_ascend.ops.triton import fused_shared_expert_gate


@pytest.mark.parametrize(
    "rows,width,expected",
    [
        (1, 2048, True),
        (64, 2048, True),
        (128, 8192, True),
        (16, 3072, True),
        (0, 2048, False),
        (129, 2048, False),
        (512, 2048, False),
        (4, 0, False),
        (4, 8193, False),
    ],
)
def test_can_fuse_shared_gate_proj_bounds(rows, width, expected):
    hidden = torch.empty((rows, width), dtype=torch.bfloat16)
    weight = torch.empty((1, width), dtype=torch.bfloat16)
    shared = torch.empty((rows, width), dtype=torch.bfloat16)
    assert fused_shared_expert_gate._can_fuse_shared_gate_proj(hidden, weight, shared) is expected


def test_can_fuse_shared_gate_proj_rejects_bad_layout_and_dtype():
    hidden = torch.empty((4, 64), dtype=torch.bfloat16)
    weight = torch.empty((1, 64), dtype=torch.bfloat16)
    shared = torch.empty((4, 64), dtype=torch.bfloat16)
    assert not fused_shared_expert_gate._can_fuse_shared_gate_proj(hidden, weight.to(torch.float16), shared)
    assert not fused_shared_expert_gate._can_fuse_shared_gate_proj(
        hidden, torch.empty((2, 64), dtype=torch.bfloat16), shared
    )
    strided = torch.empty((4, 128), dtype=torch.bfloat16)[:, ::2]
    assert not fused_shared_expert_gate._can_fuse_shared_gate_proj(strided, weight, shared)


def test_fused_gate_mul_and_add_launch_triton_for_decode(monkeypatch):
    launches: list[Any] = []

    class _Recorder:
        def __init__(self, sink):
            self._sink = sink

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._sink.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(fused_shared_expert_gate, "_fused_shared_gate_kernel", _Recorder(launches))

    hidden = torch.randn((16, 2048), dtype=torch.bfloat16)
    weight = torch.randn((1, 2048), dtype=torch.bfloat16)
    shared = torch.randn((16, 2048), dtype=torch.bfloat16)
    routed = torch.randn((32, 2048), dtype=torch.bfloat16)

    out_mul = fused_shared_expert_gate.fused_shared_expert_gate_mul(hidden, weight, shared)
    assert out_mul.shape == shared.shape and out_mul.dtype == shared.dtype
    assert len(launches) == 1
    assert launches[0][0] == (16,)
    assert launches[0][2]["WIDTH"] == 2048
    assert launches[0][2]["BLOCK_N"] == 2048
    assert launches[0][2]["HAS_ROUTED"] is False
    assert launches[0][2]["enable_fp_fusion"] is False

    out_add = fused_shared_expert_gate.fused_shared_expert_gate_mul_add(hidden, weight, shared, routed, 16)
    assert out_add.shape == shared.shape and out_add.dtype == shared.dtype
    assert len(launches) == 2
    assert launches[1][0] == (16,)
    assert launches[1][1][9:11] == (32, 16)
    assert launches[1][2]["HAS_ROUTED"] is True
    assert launches[1][2]["enable_fp_fusion"] is False


def test_fused_gate_mul_prefill_fallback_matches_reference(monkeypatch):
    called: list[int] = []
    monkeypatch.setattr(
        fused_shared_expert_gate,
        "_fused_shared_gate_kernel",
        MagicMock(side_effect=lambda *a, **kw: called.append(1)),
    )
    hidden = torch.randn((160, 64), dtype=torch.float32)
    weight = torch.randn((1, 64), dtype=torch.float32)
    shared = torch.randn((160, 64), dtype=torch.float32)
    got = fused_shared_expert_gate.fused_shared_expert_gate_mul(hidden, weight, shared)
    ref = F.sigmoid(F.linear(hidden, weight)) * shared
    assert not called
    torch.testing.assert_close(got, ref)


def test_fused_gate_mul_add_prefill_fallback_matches_reference(monkeypatch):
    called: list[int] = []
    monkeypatch.setattr(
        fused_shared_expert_gate,
        "_fused_shared_gate_kernel",
        MagicMock(side_effect=lambda *a, **kw: called.append(1)),
    )
    hidden = torch.randn((160, 64), dtype=torch.float32)
    weight = torch.randn((1, 64), dtype=torch.float32)
    shared = torch.randn((160, 64), dtype=torch.float32)
    routed_full = torch.randn((160, 64), dtype=torch.float32)
    ref_gated = F.sigmoid(F.linear(hidden, weight)) * shared

    got_full = fused_shared_expert_gate.fused_shared_expert_gate_mul_add(hidden, weight, shared, routed_full, None)
    torch.testing.assert_close(got_full, ref_gated + routed_full)

    routed_short = torch.randn((200, 64), dtype=torch.float32)
    got_padded = fused_shared_expert_gate.fused_shared_expert_gate_mul_add(hidden, weight, shared, routed_short, 100)
    expected_padded = ref_gated.clone()
    expected_padded[:100] += routed_short[100:200]
    torch.testing.assert_close(got_padded, expected_padded)
    assert not called


def test_fused_gate_fake_impl_contract():
    with FakeTensorMode():
        hidden = torch.empty((8, 2048), dtype=torch.bfloat16)
        weight = torch.empty((1, 2048), dtype=torch.bfloat16)
        shared = torch.empty((8, 2048), dtype=torch.bfloat16)
        routed = torch.empty((8, 2048), dtype=torch.bfloat16)
        out_mul = fused_shared_expert_gate._fused_shared_expert_gate_mul_fake(hidden, weight, shared)
        out_add = fused_shared_expert_gate._fused_shared_expert_gate_mul_add_fake(hidden, weight, shared, routed, None)
        assert out_mul.shape == shared.shape and out_mul.dtype == shared.dtype
        assert out_add.shape == shared.shape and out_add.dtype == shared.dtype


def test_apply_output_gate_dispatches_fused_custom_ops(monkeypatch):
    hidden = torch.randn((4, 64), dtype=torch.bfloat16)
    shared = torch.randn((4, 64), dtype=torch.bfloat16)
    routed = torch.randn((8, 64), dtype=torch.bfloat16)
    weight = torch.randn((1, 64), dtype=torch.bfloat16)
    expected_mul = torch.randn_like(shared)
    expected_add = torch.randn_like(shared)

    mul_mock = MagicMock(return_value=expected_mul)
    add_mock = MagicMock(return_value=expected_add)
    monkeypatch.setattr(torch.ops.vllm, "fused_shared_expert_gate_mul", mul_mock)
    monkeypatch.setattr(torch.ops.vllm, "fused_shared_expert_gate_mul_add", add_mock)

    expert_gate = SimpleNamespace(
        weight=weight,
        bias=None,
        tp_size=1,
        quant_method=UnquantizedLinearMethod(),
    )
    expert = shared_experts_module.AscendSharedExperts.__new__(shared_experts_module.AscendSharedExperts)
    expert.layer = SimpleNamespace(expert_gate=expert_gate)
    expert.moe_config = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=2, rank_in_group=1),
        is_sequence_parallel=False,
    )
    expert.weights_replicated = True
    expert.finegrained_tp_group = None

    assert expert._apply_output_gate(hidden, shared) is expected_mul
    mul_mock.assert_called_once_with(hidden, weight, shared)

    events: list[object] = []
    ready = object()
    stream = SimpleNamespace(wait_event=lambda ev: events.append(ev))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    assert expert._apply_output_gate(hidden, shared, (routed, ready)) is expected_add
    assert events == [ready]
    add_mock.assert_called_once_with(hidden, weight, shared, routed, 4)


def test_apply_output_gate_falls_back_when_gate_has_bias_or_tp():
    hidden = torch.randn((4, 64), dtype=torch.float32)
    shared = torch.randn((4, 64), dtype=torch.float32)
    gate_out = torch.randn((4, 1), dtype=torch.float32)
    expected = F.sigmoid(gate_out) * shared

    for extra in (
        {"bias": torch.empty((1,)), "tp_size": 1, "quant_method": UnquantizedLinearMethod()},
        {"bias": None, "tp_size": 2, "quant_method": UnquantizedLinearMethod()},
        {"bias": None, "tp_size": 1, "quant_method": object()},
    ):
        gate_mock = MagicMock(return_value=(gate_out, None))
        gate_mock.weight = torch.empty((1, 64), dtype=torch.float32)
        for k, v in extra.items():
            setattr(gate_mock, k, v)
        expert = shared_experts_module.AscendSharedExperts.__new__(shared_experts_module.AscendSharedExperts)
        expert.layer = SimpleNamespace(expert_gate=gate_mock)
        got = expert._apply_output_gate(hidden, shared)
        gate_mock.assert_called_once_with(hidden)
        torch.testing.assert_close(got, expected)


def test_apply_output_gate_keeps_prefill_on_shared_expert_gate_add(monkeypatch):
    rows = fused_shared_expert_gate.FUSED_GATE_MAX_ROWS + 1
    hidden = torch.randn((rows, 64), dtype=torch.bfloat16)
    shared = torch.randn((rows, 64), dtype=torch.bfloat16)
    routed = torch.randn((rows, 64), dtype=torch.bfloat16)
    gate_out = torch.randn((rows, 1), dtype=torch.bfloat16)
    expected = torch.randn_like(shared)

    add_mock = MagicMock()
    monkeypatch.setattr(torch.ops.vllm, "fused_shared_expert_gate_mul_add", add_mock)
    prefill_gate_add = MagicMock(return_value=expected)
    monkeypatch.setattr(
        "vllm_ascend.ops.triton.qwen4_exp.moe_gate_add.shared_expert_gate_add",
        prefill_gate_add,
    )

    gate_mock = MagicMock(return_value=(gate_out, None))
    gate_mock.weight = torch.randn((1, 64), dtype=torch.bfloat16)
    gate_mock.bias = None
    gate_mock.tp_size = 1
    gate_mock.quant_method = UnquantizedLinearMethod()

    expert = shared_experts_module.AscendSharedExperts.__new__(shared_experts_module.AscendSharedExperts)
    expert.layer = SimpleNamespace(expert_gate=gate_mock)
    expert.moe_config = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=1, rank_in_group=0),
        is_sequence_parallel=False,
    )
    expert.weights_replicated = False
    expert.finegrained_tp_group = None

    events: list[object] = []
    ready = object()
    stream = SimpleNamespace(wait_event=lambda ev: events.append(ev))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)

    got = expert._apply_output_gate(hidden, shared, (routed, ready))
    assert got is expected
    assert events == [ready]
    add_mock.assert_not_called()
    gate_mock.assert_called_once_with(hidden)
    prefill_gate_add.assert_called_once_with(shared, gate_out, routed)


def test_validate_consistency_uses_dtype_aware_tolerances(monkeypatch):
    def _fake_rand(*shape, device=None, dtype=torch.float32):
        del device
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(torch, "rand", _fake_rand)

    def _run_validate(dtype: torch.dtype, delta: float) -> None:
        base = torch.ones((10, 64), dtype=dtype)
        split = (base.float() + delta).to(dtype)
        expert = shared_experts_module.AscendSharedExperts.__new__(shared_experts_module.AscendSharedExperts)
        expert.shared_expert_input_size = 64
        expert.in_dtype = dtype
        expert.layer = MagicMock(return_value=base)
        expert.part1 = MagicMock(return_value=base)
        expert._select_mlp_path = MagicMock(return_value=None)
        expert.apply_activation = MagicMock(return_value=base)
        expert.part2 = MagicMock(return_value=split)
        expert.validate_consistency()

    # 1-ULP BF16 rounding between Cube F.linear and fused Triton gate must pass.
    _run_validate(torch.bfloat16, 2**-7)
    _run_validate(torch.float16, 5e-4)

    # Genuine numerical divergence must still fail validation.
    with pytest.raises(ValueError, match="does not match"):
        _run_validate(torch.bfloat16, 0.25)
    with pytest.raises(ValueError, match="does not match"):
        _run_validate(torch.float32, 1e-2)
