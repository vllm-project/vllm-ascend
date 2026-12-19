# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op


def _reference(values, block_size):
    pairs = [divmod(value, block_size) if value >= 0 else (-1, -1) for value in values.tolist()]
    return torch.tensor(pairs, dtype=torch.int64).reshape(-1, 2).to(torch.int32)


@pytest.fixture
def plan():
    if not get_current_hardware_profile().supports(HardwareCapability.DSA_FUSED_SLOT_FORMAT):
        pytest.skip("DSA fused slot formatting is enabled on Atlas A2")
    assert enable_custom_op()
    return get_dsa_attn_kv_plan(None)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_format_dsa_slot_mapping(plan, dtype):
    limits = torch.iinfo(dtype)
    for block_size in (8, 16, 32, 64, 128, 256):
        endpoints = [0, block_size - 1, block_size, -1, -17, limits.min, limits.max]
        tail = [723_141] * 124
        for values in ([], [block_size], endpoints + tail):
            slots_cpu = torch.tensor(values, dtype=dtype)
            actual = plan.format_dsa_slot_mapping(slots_cpu.npu(), block_size)
            torch.testing.assert_close(actual.cpu(), _reference(slots_cpu, block_size), rtol=0, atol=0)


def test_format_dsa_slot_mapping_fallbacks(plan):
    cpu = torch.arange(-17, 101, dtype=torch.int64)
    slots = cpu.npu()
    for value, kernel_input, block_size, reference_size in (
        (cpu[::2], slots[::2], 128, 128),
        (cpu, slots, 63, 63),
        (cpu, slots, torch.tensor(128, dtype=torch.int64, device="npu"), 128),
    ):
        actual = plan.format_dsa_slot_mapping(kernel_input, block_size)
        torch.testing.assert_close(actual.cpu(), _reference(value, reference_size), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_format_dsa_slot_mapping_contiguous_offset_view(plan, dtype):
    cpu = torch.arange(-17, 115, dtype=dtype)
    slots = cpu.npu()[1:]
    assert slots.is_contiguous()
    actual = plan.format_dsa_slot_mapping(slots, 128)
    torch.testing.assert_close(actual.cpu(), _reference(cpu[1:], 128), rtol=0, atol=0)


def test_format_dsa_slot_mapping_graph_refresh(plan):
    initial = torch.arange(131, dtype=torch.int64) + 125
    updated = initial * 163 - 32_000
    slots = initial.npu()
    output = torch.empty((slots.numel(), 2), dtype=torch.int32, device=slots.device)
    plan.format_dsa_slot_mapping(slots, 128)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        output.copy_(plan.format_dsa_slot_mapping(slots, 128))

    for values in (initial, updated):
        slots.copy_(values)
        graph.replay()
        torch.testing.assert_close(output.cpu(), _reference(values, 128), rtol=0, atol=0)
