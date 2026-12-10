# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-FFN dispatch/lifetime regressions with CPU transport doubles, not NPU proof."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.support.w2a8_runtime_doubles import (
    CpuActivation,
    CpuNative,
    CpuRouter,
    NoHostCounts,
    apply_with_routing_quantization,
)
from vllm_ascend.ops.fused_moe.w2a8 import W2A8ExpertWeights


class ActivationCounter(CpuActivation):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def prepare_quantized(self, *args, **kwargs):
        self.calls += 1
        return super().prepare_quantized(*args, **kwargs)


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
        assert all(count >= 0 for count in routes) and sum(routes) <= data.shape[0]
        # An intentionally simple output labels each active physical expert.
        # This tests routing/order/padding independently of kernel arithmetic.
        # The capacity ABI leaves unused rows untouched. Poison them so finish
        # must define the public output without treating padding as an expert.
        output.fill_(float("nan"))
        start = 0
        for slot, count in enumerate(routes):
            output[start : start + count].fill_(slot + 1)
            start += count
        if self.nonfinite_output:
            output[0, 0] = float("nan")
        self.launches += 1
        self.outputs.append(output)
        return output


def make_bank(monkeypatch, execution="full_graph", experts=(0, 1, 2), capacity=384, ep_size=4, strict_validity=True):
    fields = {
        name: torch.empty(0)
        for name in ("gate_weight", "gate_table", "gate_row_scale", "down_weight", "down_table", "down_row_scale")
    }
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(num_local_experts=3, ep_size=ep_size),
        w2a8_anchor=torch.empty(0),
        w2a8_full_ffn_bank={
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
    bank = W2A8ExpertWeights(
        layer,
        spec,
        graph_enabled=execution == "full_graph",
        graph_row_capacity=capacity,
        strict_validity=strict_validity,
        _test_ops=native,
        _test_activation=activation,
    )
    bank.device_router = FullRouter()
    return bank, native, activation


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
def test_framework_ep_size_controls_dispatch_padding(monkeypatch, ep_size):
    bank, _, _ = make_bank(monkeypatch, "fused", capacity=8, ep_size=ep_size)
    counts = torch.tensor([1, 0, 2])
    output, _ = apply_with_routing_quantization(bank, torch.ones(3, 64, dtype=torch.bfloat16), counts, 1, 10.0)
    assert output.shape == (3, 64)
    padded = torch.ones(8, 64, dtype=torch.bfloat16)
    output, _ = apply_with_routing_quantization(bank, padded, counts, 1, 10.0)
    assert not output[3 if ep_size > 1 else 0 :].count_nonzero()


@pytest.mark.parametrize("execution", ["fused", "full_graph"])
def test_production_ffn_skips_diagnostics_and_preserves_padding(monkeypatch, execution):
    bank, native, activation = make_bank(monkeypatch, execution, capacity=8)
    native.capturing = execution == "full_graph"
    native.nonfinite_output = True
    monkeypatch.setattr(activation, "finish_full_ffn", Mock(), raising=False)
    output, _ = apply_with_routing_quantization(
        bank, torch.ones(8, 64, dtype=torch.bfloat16), torch.tensor([1, 0, 2]), 1, 10.0
    )
    assert output is native.outputs[-1]
    assert not output[3:].count_nonzero()
    assert torch.isnan(output[0, 0])
    activation.finish_full_ffn.assert_not_called()


@pytest.mark.parametrize("execution", ["fused", "full_graph"])
def test_full_ffn_sanitizes_routing_output_once_for_changing_routes(monkeypatch, execution):
    bank, native, activation = make_bank(monkeypatch, execution)
    # Includes empty -> active experts and 128 -> 129 native tile boundary.
    for counts in ([0, 0, 0], [128, 129, 127], [0, 1, 2], [384, 0, 0]):
        groups = torch.tensor(counts).as_subclass(NoHostCounts)
        result, event = apply_with_routing_quantization(
            bank, torch.ones(384, 64, dtype=torch.bfloat16), groups, 1, 10.0
        )
        expected = torch.cat([torch.full((n, 64), slot + 1) for slot, n in enumerate(counts)])
        torch.testing.assert_close(result[: sum(counts)], expected.bfloat16())
        assert not result[sum(counts) :].count_nonzero()
        assert event is None
        assert result is native.outputs[-1]
        assert native.route_calls[-1] == list(counts)
    assert activation.calls == native.launches == bank.full_ffn_submissions == 4
    assert not bank.capture_owners


@pytest.mark.parametrize("group_type", [0, 1])
def test_ep_capacity_does_not_multiply_total_expert_work(monkeypatch, group_type):
    """Four EP ranks share capacity but each computes only its owned routes."""
    capacity = 12
    rank_counts = ([2, 1, 0], [0, 2, 0], [0, 0, 0], [1, 0, 6])
    submitted_rows = 0
    for counts in rank_counts:
        bank, native, _ = make_bank(monkeypatch, capacity=capacity)
        groups = torch.tensor(counts)
        if group_type == 0:
            groups = groups.cumsum(0)
        hidden = torch.full((capacity, 64), float("nan"), dtype=torch.bfloat16)
        hidden[: sum(counts)] = 0.125
        result, _ = apply_with_routing_quantization(bank, hidden, groups.as_subclass(NoHostCounts), group_type, 10.0)
        assert native.route_calls == [list(counts)]
        submitted_rows += sum(native.route_calls[0])
        assert bool(torch.isfinite(result).all())
        assert not result[sum(counts) :].count_nonzero()
    assert submitted_rows == capacity  # Previously four times capacity.


def test_mc2_prequantized_input_reuses_the_grouped_ffn_without_requantizing(monkeypatch):
    bank, native, activation = make_bank(monkeypatch, capacity=3)
    native.capturing = True
    hidden = torch.ones((3, 64), dtype=torch.float8_e4m3fn)
    scales = torch.full((3, 2), 127, dtype=torch.uint8)
    data = hidden.view(torch.uint8)
    flags = torch.ones(3, dtype=torch.int32)
    monkeypatch.setattr(activation, "prepare_quantized", Mock(return_value=(data, scales, flags)), raising=False)
    launch = Mock(wraps=native.full_ffn)
    monkeypatch.setattr(native, "full_ffn", launch)

    result, event = apply_with_routing_quantization(
        bank, hidden, torch.tensor([1, 0, 1]), 1, 10.0, dynamic_scale=scales
    )

    assert activation.calls == 0
    assert activation.prepare_quantized.call_args.args[0] is hidden
    assert activation.prepare_quantized.call_args.args[1] is scales
    assert launch.call_args.args[0] is data
    assert launch.call_args.args[1] is scales
    assert native.launches == 1
    assert any(owner is scales for owner in bank.capture_owners[0])
    torch.testing.assert_close(result[:, 0], torch.tensor([1, 3, 0], dtype=torch.bfloat16))
    assert event is None


def test_ffn_requires_fused_routing_scale_and_rejects_old_bf16_entry(monkeypatch):
    bank, native, activation = make_bank(monkeypatch)
    groups = torch.tensor([1, 0, 1])
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        with pytest.raises(ValueError, match="dispatched E4M3"):
            bank.apply(torch.ones(2, 64).to(dtype), groups, 1, 10.0)
    data = torch.ones(2, 64).to(torch.float8_e4m3fn)
    for invalid_scales in (torch.ones(2, 2, dtype=torch.int8), torch.ones(2, 1, dtype=torch.uint8)):
        with pytest.raises(ValueError, match="E8M0 scale"):
            bank.apply(data, groups, 1, 10.0, dynamic_scale=invalid_scales)
    assert native.launches == activation.calls == 0


def test_full_ffn_capture_retains_metadata_and_rejects_over_capacity(monkeypatch):
    bank, native, _ = make_bank(monkeypatch, capacity=8)
    native.capturing = True
    apply_with_routing_quantization(bank, torch.ones(8, 64, dtype=torch.bfloat16), torch.tensor([2, 3, 3]), 1, 10.0)
    assert bank.full_ffn_graph_captures == 1
    # Counts, route flags and summary are returned buffers, not hidden scratch.
    counts, flags, summary = bank.capture_owners[0][3:6]
    assert counts.tolist() == [2, 3, 3]
    assert flags.tolist() == [1] and summary.tolist() == [8, 1]
    with pytest.raises(RuntimeError, match="at most 8"):
        apply_with_routing_quantization(bank, torch.ones(9, 64, dtype=torch.bfloat16), torch.tensor([3, 3, 3]), 1, 10.0)
    assert native.launches == 1


def test_full_ffn_zeroes_invalid_counts_and_rejects_changed_limit(monkeypatch):
    bank, native, _ = make_bank(monkeypatch, "fused")
    hidden = torch.ones(3, 64, dtype=torch.bfloat16)
    output, _ = apply_with_routing_quantization(bank, hidden, torch.tensor([-1, 1, 1]), 1, 10.0)
    assert not output.count_nonzero()
    with pytest.raises(ValueError, match="loaded bank"):
        apply_with_routing_quantization(bank, hidden, torch.ones(3, dtype=torch.int64), 1, 9.0)
    assert native.launches == 1


def test_empty_input_returns_without_a_launch(monkeypatch):
    bank, native, activation = make_bank(monkeypatch, "fused")
    hidden = torch.empty(0, 64, dtype=torch.bfloat16)
    result, _ = apply_with_routing_quantization(bank, hidden, torch.zeros(3, dtype=torch.int64), 1, 10.0)
    assert result.shape == (0, 64)
    assert native.launches == activation.calls == 0
    result, _ = apply_with_routing_quantization(bank, hidden, torch.tensor([1, 0, 0]), 1, 10.0)
    assert result.shape == (0, 64) and native.launches == 0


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
    hidden = torch.full((8, 64), float("nan"), dtype=torch.bfloat16)
    hidden[:3] = 1
    first, _ = apply_with_routing_quantization(bank, hidden, torch.tensor([2, 0, 1]), 1, 10.0)
    snapshot = first.clone()
    second, _ = apply_with_routing_quantization(bank, torch.ones_like(hidden), torch.tensor([0, 0, 8]), 1, 10.0)
    assert first is native.outputs[0] and second is native.outputs[1]
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, snapshot)
    assert not first[3:].count_nonzero()
    assert bool((second == 3).all())
    live, _ = apply_with_routing_quantization(bank, hidden, torch.tensor([4, 0, 0]), 1, 10.0)
    assert torch.isfinite(live).all()
    recovered, _ = apply_with_routing_quantization(bank, hidden, torch.tensor([0, 0, 0]), 1, 10.0)
    assert not recovered.count_nonzero()


def test_multiple_graph_captures_keep_distinct_workspaces_at_equal_and_different_capacities(monkeypatch):
    bank, native, _ = make_bank(monkeypatch, capacity=8)
    native.capturing = True
    outputs = []
    for rows in (8, 8, 3):
        result, _ = apply_with_routing_quantization(
            bank, torch.ones(rows, 64, dtype=torch.bfloat16), torch.tensor([rows, 0, 0]), 1, 10.0
        )
        outputs.append(result)
    assert len({output.data_ptr() for output in outputs}) == 3
    for owners, output in zip(bank.capture_owners, outputs, strict=True):
        assert any(owner is output for owner in owners)
    assert bank.full_ffn_graph_captures == 3


def test_small_fused_quantized_forward_retains_prepared_graph_buffers(monkeypatch):
    bank, native, activation = make_bank(monkeypatch, capacity=24)
    native.capturing = True
    hidden = torch.ones((24, 64), dtype=torch.float8_e4m3fn)
    scales = torch.full((24, 2), 127, dtype=torch.uint8)
    counts = torch.tensor([1, 0, 1], dtype=torch.int64)
    metadata = torch.tensor([2, 1], dtype=torch.int64)
    prepared = hidden.view(torch.uint8), scales, None, counts, None, metadata
    monkeypatch.setattr(activation, "use_fused_quantized_prepare", lambda received, **options: received is hidden)
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(activation, "prepare_quantized_identity", prepare, raising=False)
    monkeypatch.setattr(
        bank.device_router, "prepare_identity_metadata", lambda *a, **k: pytest.fail("extra route kernel")
    )
    result, event = bank.apply(hidden, counts, 1, 10.0, dynamic_scale=scales)
    assert prepare.call_count == 1 and prepare.call_args.kwargs == {"allow_padding": True, "in_place": True}
    assert native.route_calls == [[1, 0, 1]] and native.launches == 1
    assert event is None
    assert not result[2:].count_nonzero()
    assert bank.full_ffn_graph_captures == 1
    assert all(
        any(owner is value for owner in bank.capture_owners[0])
        for value in (prepared[0], scales, counts, metadata, result)
    )
