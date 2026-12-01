# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-FFN dispatch/lifetime regressions with CPU transport doubles, not NPU proof."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.support.vq2a8_runtime_doubles import CpuActivation, CpuNative, CpuRouter, NoHostCounts
from vllm_ascend.ops.fused_moe.vq2a8_gs32 import GS32ExpertWeights


class ActivationCounter(CpuActivation):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def prepare_unchecked(self, *args, **kwargs):
        self.calls += 1
        return super().prepare_unchecked(*args, **kwargs)


class FullRouter(CpuRouter):
    def prepare_metadata(self, *args, **kwargs):
        pytest.fail("A complete FFN must use identity metadata without row vectors.")

    def restore(self, *args, **kwargs):
        pytest.fail("A complete FFN must return its native output without an extra restore.")


class FullNative(CpuNative):
    def __init__(self):
        super().__init__()
        self.nonfinite_output = False
        self.outputs = []

    def full_ffn(self, data, scales, counts, bank):
        routes = counts.as_subclass(torch.Tensor).tolist()
        self.route_calls.append(routes)
        output = torch.empty((data.shape[0], 64), dtype=torch.bfloat16)
        assert all(count >= 0 for count in routes) and sum(routes) == data.shape[0]
        # An intentionally simple output labels each active physical expert.
        # This tests routing/order/padding independently of kernel arithmetic.
        output.zero_()
        start = 0
        for slot, count in enumerate(routes):
            output[start : start + count].fill_(slot + 1)
            start += count
        if self.nonfinite_output:
            output[0, 0] = float("nan")
        self.launches += 1
        self.outputs.append(output)
        return output


def make_bank(monkeypatch, execution="full_graph", experts=(0, 1, 2), capacity=384, enable_quantization_checks=True):
    fields = {
        name: torch.empty(0)
        for name in ("gate_weight", "gate_table", "gate_row_scale", "down_weight", "down_table", "down_row_scale")
    }
    layer = SimpleNamespace(
        vq2a8_num_experts=3,
        vq2a8_ep_size=4,
        vq2a8_anchor=torch.empty(0),
        vq2a8_full_ffn_bank={
            "expert_ids": experts,
            "fields": fields,
            "swiglu_limit": 10.0,
            "swiglu_variant": 1,
            "gate_w4": torch.tensor(
                [sum(int(expert == 2) << slot for slot, expert in enumerate(experts))] if experts else [],
                dtype=torch.uint32,
            ),
            "down_w4": torch.tensor(
                [sum(int(expert != 0) << slot for slot, expert in enumerate(experts))] if experts else [],
                dtype=torch.uint32,
            ),
        },
    )
    spec = SimpleNamespace(
        expert_ids=experts,
        specs={
            "gate_up": SimpleNamespace(columns=64, rows=128),
            "down": SimpleNamespace(columns=64, rows=64),
        },
    )
    native, activation = FullNative(), ActivationCounter()
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: native.capturing), raising=False
    )
    bank = GS32ExpertWeights(
        layer,
        spec,
        graph_enabled=execution == "full_graph",
        enable_quantization_checks=enable_quantization_checks,
        graph_row_capacity=capacity,
        _test_ops=native,
        _test_activation=activation,
    )
    bank.device_router = FullRouter()
    return bank, native, activation


@pytest.mark.parametrize("execution", ["fused", "full_graph"])
def test_production_ffn_skips_diagnostics_and_preserves_padding(monkeypatch, execution):
    bank, native, activation = make_bank(monkeypatch, execution, capacity=8, enable_quantization_checks=False)
    native.capturing = execution == "full_graph"
    native.invalid_scale = True  # Diagnostic-only failure does not trigger the checks-disabled path.
    monkeypatch.setattr(activation, "finish_full_ffn", Mock(wraps=activation.finish_full_ffn))
    output, _ = bank.apply(torch.ones(8, 64, dtype=torch.bfloat16), torch.tensor([1, 0, 2]), 1, 10.0)
    assert output is native.outputs[-1]
    assert not output[3:].count_nonzero()
    activation.finish_full_ffn.assert_called_once()
    assert activation.finish_full_ffn.call_args.kwargs == {"enable_quantization_checks": False}
    from vllm_ascend.ops.fused_moe.vq2a8_gs32 import initialize_quantization_validity

    runner = SimpleNamespace(
        model_config=SimpleNamespace(quantization="vq2a8"),
        vllm_config=SimpleNamespace(quant_config=SimpleNamespace(is_gs32=True), additional_config={}),
    )
    initialize_quantization_validity(runner)
    assert runner._quantization_validity is None


@pytest.mark.parametrize("execution", ["fused", "full_graph"])
def test_full_ffn_uses_one_quantization_and_grouped_submission_for_changing_routes(monkeypatch, execution):
    bank, native, activation = make_bank(monkeypatch, execution)
    bank.defer_validity = True
    # Includes empty -> active experts and 128 -> 129 native tile boundary.
    for counts in ([0, 0, 0], [128, 129, 127], [0, 1, 2], [384, 0, 0]):
        groups = torch.tensor(counts).as_subclass(NoHostCounts)
        result, event = bank.apply(torch.ones(384, 64, dtype=torch.bfloat16), groups, 1, 10.0)
        expected = torch.cat([torch.full((n, 64), slot + 1) for slot, n in enumerate(counts)])
        torch.testing.assert_close(result[: sum(counts)], expected.bfloat16())
        assert not result[sum(counts) :].count_nonzero()
        assert event is None and bank.validity_buffer
        assert result is native.outputs[-1]
        launch_counts = list(counts)
        launch_counts[-1] += result.shape[0] - sum(counts)
        assert native.route_calls[-1] == launch_counts
    assert activation.calls == native.launches == bank.full_ffn_submissions == 4
    assert not bank.capture_owners


def test_mc2_prequantized_input_reuses_the_grouped_ffn_without_requantizing(monkeypatch):
    bank, native, activation = make_bank(monkeypatch, capacity=3)
    bank.defer_validity = True
    native.capturing = True
    hidden = torch.ones((3, 64), dtype=torch.float8_e4m3fn)
    scales = torch.full((3, 2), 127, dtype=torch.uint8)
    data = hidden.view(torch.uint8)
    flags = torch.ones(3, dtype=torch.int32)
    monkeypatch.setattr(activation, "prepare_quantized", Mock(return_value=(data, scales, flags)), raising=False)
    launch = Mock(wraps=native.full_ffn)
    monkeypatch.setattr(native, "full_ffn", launch)

    result, event = bank.apply(hidden, torch.tensor([1, 0, 1]), 1, 10.0, dynamic_scale=scales)

    assert activation.calls == 0
    assert activation.prepare_quantized.call_args.args[0] is hidden
    assert activation.prepare_quantized.call_args.args[1] is scales
    assert launch.call_args.args[0] is data
    assert launch.call_args.args[1] is scales
    assert native.launches == 1
    assert any(owner is scales for owner in bank.capture_owners[0])
    torch.testing.assert_close(result[:, 0], torch.tensor([1, 3, 0], dtype=torch.bfloat16))
    assert event is None and bank.validity_buffer


def test_full_ffn_capture_retains_metadata_and_rejects_over_capacity(monkeypatch):
    bank, native, _ = make_bank(monkeypatch, capacity=8)
    bank.defer_validity = True
    native.capturing = True
    bank.apply(torch.ones(8, 64, dtype=torch.bfloat16), torch.tensor([2, 3, 3]), 1, 10.0)
    assert bank.full_ffn_graph_captures == 1
    # Counts, route flags and summary are returned buffers, not hidden scratch.
    counts, launch_counts, flags, summary = bank.capture_owners[0][3:7]
    assert counts.tolist() == [2, 3, 3]
    assert launch_counts.tolist() == [2, 3, 3]
    assert launch_counts.data_ptr() != counts.data_ptr()
    assert flags.tolist() == [1] and summary.tolist() == [8, 1]
    with pytest.raises(RuntimeError, match="at most 8"):
        bank.apply(torch.ones(9, 64, dtype=torch.bfloat16), torch.tensor([3, 3, 3]), 1, 10.0)
    assert native.launches == 1


@pytest.mark.parametrize("fault", ["nonfinite", "invalid_count", "changed_limit"])
def test_full_ffn_does_not_hide_invalid_input_or_switch_to_staged(monkeypatch, fault):
    bank, native, _ = make_bank(monkeypatch, "fused")
    native.nonfinite_output = fault == "nonfinite"
    groups = torch.tensor([-1, 1, 1] if fault == "invalid_count" else [1, 1, 1])
    with pytest.raises(ValueError, match="validity|loaded bank"):
        bank.apply(torch.ones(3, 64, dtype=torch.bfloat16), groups, 1, 9.0 if fault == "changed_limit" else 10.0)


def test_empty_input_does_not_launch_and_still_validates_routes(monkeypatch):
    bank, native, activation = make_bank(monkeypatch, "fused")
    hidden = torch.empty(0, 64, dtype=torch.bfloat16)
    result, _ = bank.apply(hidden, torch.zeros(3, dtype=torch.int64), 1, 10.0)
    assert result.shape == (0, 64)
    assert native.launches == activation.calls == 0
    with pytest.raises(ValueError, match="validity"):
        bank.apply(hidden, torch.tensor([1, 0, 0]), 1, 10.0)


@pytest.mark.parametrize(
    "experts",
    [(), (0, 2), (1, 2), (2, 0), (0, 0), (-1, 0), (0, 3)],
    ids=["empty", "missing-middle", "missing-first", "reordered", "duplicate", "negative", "out-of-range"],
)
def test_runtime_rejects_incomplete_or_noncanonical_inventory_before_launch(monkeypatch, experts):
    with pytest.raises(ValueError, match="order|every local expert"):
        make_bank(monkeypatch, experts=experts)


@pytest.mark.parametrize("execution", ["fused", "full_graph"])
def test_identity_padding_ignores_nonfinite_input_and_later_calls_preserve_returned_storage(monkeypatch, execution):
    bank, native, _ = make_bank(monkeypatch, execution, capacity=8)
    assert bank.ignores_dispatch_padding is True
    hidden = torch.full((8, 64), float("nan"), dtype=torch.bfloat16)
    hidden[:3] = 1
    first, _ = bank.apply(hidden, torch.tensor([2, 0, 1]), 1, 10.0)
    snapshot = first.clone()
    second, _ = bank.apply(torch.ones_like(hidden), torch.tensor([0, 0, 8]), 1, 10.0)
    assert first is native.outputs[0] and second is native.outputs[1]
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, snapshot)
    assert not first[3:].count_nonzero()
    assert bool((second == 3).all())
    # The same NaN becomes invalid as soon as dynamic counts make it live.
    with pytest.raises(ValueError, match="validity"):
        bank.apply(hidden, torch.tensor([4, 0, 0]), 1, 10.0)
    recovered, _ = bank.apply(hidden, torch.tensor([0, 0, 0]), 1, 10.0)
    assert bank.validity_buffer and not recovered.count_nonzero()


def test_multiple_graph_captures_keep_distinct_workspaces_at_equal_and_different_capacities(monkeypatch):
    bank, native, _ = make_bank(monkeypatch, capacity=8)
    bank.defer_validity = True
    native.capturing = True
    outputs = []
    for rows in (8, 8, 3):
        result, _ = bank.apply(torch.ones(rows, 64, dtype=torch.bfloat16), torch.tensor([rows, 0, 0]), 1, 10.0)
        outputs.append(result)
    assert len({output.data_ptr() for output in outputs}) == 3
    for owners, output in zip(bank.capture_owners, outputs, strict=True):
        assert any(owner is output for owner in owners)
        assert any(owner is bank.validity_buffer for owner in owners)
    assert bank.full_ffn_graph_captures == 3
