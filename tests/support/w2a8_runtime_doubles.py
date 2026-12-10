# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU transport doubles for full FFN routing/lifetimes, never numerical proof."""

from dataclasses import dataclass

import torch

from tests.support.w2a8_oracle import quantize_mxfp8_k32


@dataclass(frozen=True)
class FakeDevice:
    type: str = "npu"
    index: int = 0


class NpuTaggedCpuTensor(torch.Tensor):
    """Metadata double only: storage and arithmetic still live on the CPU."""

    @property
    def device(self):
        return self.fake_device


def tagged(tensor, *, index=0):
    value = tensor.as_subclass(NpuTaggedCpuTensor)
    value.fake_device = FakeDevice(index=index)
    return value


class CpuActivation:
    @staticmethod
    def use_fused_quantized_prepare(hidden, *, output_width=None):
        return False

    @staticmethod
    def clear_output_padding(output, route_metadata):
        output[int(route_metadata[0]) :] = 0

    def prepare_quantized(
        self, hidden, scales, *, route_flags, route_metadata, initialize_padding=True, in_place=False
    ):
        live_rows, valid = route_metadata.tolist()
        valid = valid == 1 and 0 <= live_rows <= hidden.shape[0] and bool((route_flags == 1).all())
        live = (torch.arange(hidden.shape[0]) < live_rows) & valid
        data = hidden.view(torch.uint8)
        scales = scales.view(torch.uint8).reshape(hidden.shape[0], hidden.shape[1] // 32)
        finite = ((data & 127) != 127).all(1) & (scales != 255).all(1)
        output = torch.where(live[:, None] & ((data & 127) != 127), data, 0)
        output_scales = torch.where(live[:, None] & (scales != 255), scales, 127)
        return output, output_scales, None if in_place else ((~live | finite) & valid).int()


class NoHostCounts(torch.Tensor):
    def cpu(self, *args, **kwargs):
        raise AssertionError("Production graph counts must remain on device")

    def tolist(self, *args, **kwargs):
        raise AssertionError("Production routes must not become Python lists")

    def item(self, *args, **kwargs):
        raise AssertionError("Production validity must not become a host scalar")


class CpuNative:
    def __init__(self):
        self.capturing = False
        self.launches = 0
        self.route_calls = []

    def check_eager(self):
        if self.capturing:
            raise RuntimeError("Eager execution cannot run inside a graph capture")


class CpuRouter:
    def __init__(self):
        self.metadata_calls = []
        self.scratch_owners = []

    def prepare_identity_metadata(
        self,
        hidden,
        groups,
        group_type,
        *,
        allow_padding=False,
        allow_quantized=False,
    ):
        # Independent host-integer routing double, never a GPU performance model.
        ids = list(range(groups.numel()))
        values = groups.as_subclass(torch.Tensor).tolist()
        counts = values if group_type == 1 else [end - start for end, start in zip(values, [0, *values[:-1]])]
        capacity = hidden.shape[0]
        valid = all(0 <= value <= capacity for value in values) and all(count >= 0 for count in counts)
        valid &= sum(counts) <= capacity if allow_padding else sum(counts) == capacity
        physical = [counts[expert] for expert in ids] if valid else [0] * len(ids)
        result = (
            torch.tensor(physical, dtype=torch.int64),
            torch.tensor([int(valid)], dtype=torch.int32),
            torch.tensor([sum(physical), int(valid)], dtype=torch.int64),
        )
        self.metadata_calls.append(tuple(ids))
        return result

    def prepare_metadata(
        self, hidden, groups, group_type, experts, logical_slots, *, allow_padding=False, subset=False, retained=None
    ):
        if retained is not None:
            scratch = torch.empty(3)
            self.scratch_owners.append(scratch)
            retained.append(scratch)
        values = groups.as_subclass(torch.Tensor).tolist()
        counts = values if group_type == 1 else [end - start for end, start in zip(values, [0, *values[:-1]])]
        capacity = hidden.shape[0]
        valid = all(0 <= value <= capacity for value in values) and all(count >= 0 for count in counts)
        valid &= sum(counts) <= capacity if allow_padding else sum(counts) == capacity
        if not subset:
            valid &= all(count == 0 or logical_slots[index] >= 0 for index, count in enumerate(counts))
        physical_counts = [counts[int(e)] for e in experts] if valid else [0] * len(experts)
        order = []
        for expert in experts.tolist():
            if valid:
                order.extend(range(sum(counts[:expert]), sum(counts[: expert + 1])))
        gather = torch.full((capacity,), -1, dtype=torch.int64)
        inverse = torch.full_like(gather, -1)
        if order:
            gather[: len(order)] = torch.tensor(order)
            inverse[order] = torch.arange(len(order))
        self.metadata_calls.append(tuple(experts.tolist()))
        return (
            torch.tensor(physical_counts, dtype=torch.int64),
            gather,
            inverse,
            torch.tensor([int(valid)], dtype=torch.int32),
            torch.tensor([sum(physical_counts), int(valid)], dtype=torch.int64),
        )

    def restore(self, output, inverse, counts, flags, result, *, metadata=None):
        assert metadata is not None
        assert metadata.tolist() == [int(counts.sum()), int((flags == 1).all())]
        selected = inverse >= 0
        values = output[inverse[selected]]
        finite = torch.isfinite(values)
        result[selected] = torch.where(finite, values, 0)
        return (finite.all() & (flags == 1).all()).int().reshape(1)


def quantize_with_routing(hidden):
    """Build standalone FFN test inputs using the production routing operator.

    CPU tests use the independent numerical oracle as a transport double;
    NPU tests execute init_routing mode 3, never a private quantization kernel.
    """
    if hidden.shape[0] == 0:
        return (
            hidden.to(torch.float8_e4m3fn),
            torch.empty((0, hidden.shape[1] // 32), dtype=torch.uint8, device=hidden.device),
        )
    if hidden.device.type == "cpu":
        finite = torch.isfinite(hidden).all(1)
        data, scales = quantize_mxfp8_k32(torch.where(finite[:, None], hidden, 0))
        data[~finite] = 127
        return data.view(torch.float8_e4m3fn), scales

    import torch_npu

    # A single identity expert preserves the already-grouped fixture order.
    ids = torch.zeros((hidden.shape[0], 1), dtype=torch.int32, device=hidden.device)
    data, _, _, scales = torch_npu.npu_moe_init_routing_v2(
        hidden,
        ids,
        active_num=hidden.shape[0],
        expert_num=1,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, 1],
        quant_mode=3,
    )
    return data, scales.view(torch.uint8)


def apply_with_routing_quantization(bank, hidden, groups, group_type, limit, *, dynamic_scale=None):
    """Supply routed FP8 inputs for standalone FFN fixtures."""
    if hidden.dtype == torch.bfloat16 and dynamic_scale is None:
        hidden, dynamic_scale = quantize_with_routing(hidden)
    return bank.apply(hidden, groups, group_type, limit, dynamic_scale=dynamic_scale)
