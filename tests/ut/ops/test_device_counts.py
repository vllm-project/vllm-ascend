# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.lora.moe_dp import lora_ids_to_slots, lora_slots_to_ids
from vllm_ascend.ops.fused_moe.device_counts import counts_and_offsets, expert_permutation, receive_capacity


@pytest.mark.parametrize("ep_size", [2, 4])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("local_experts", [1, 4])
@pytest.mark.parametrize("token_counts", [[5, 2, 0, 3], [0, 0, 0, 0]])
def test_routing_changes_match_row_reference(ep_size, top_k, local_experts, token_counts):
    """The same capacity must survive balanced -> concentrated -> zero -> balanced."""
    num_experts = ep_size * local_experts
    capacity = receive_capacity(max(token_counts[:ep_size]), ep_size, top_k, local_experts)
    for phase in (0, 1, 2, 0):
        histograms = torch.zeros((ep_size, num_experts), dtype=torch.int64)
        source_rows = [[] for _ in range(ep_size)]
        for source in range(ep_size):
            for token in range(token_counts[source]):
                for choice in range(top_k):
                    if phase == 1:
                        expert = (num_experts - local_experts + choice) % num_experts
                        if top_k > local_experts:
                            expert = (num_experts - top_k + choice) % num_experts
                    else:
                        expert = (token * top_k + source + choice) % num_experts
                    histograms[source, expert] += 1
                    source_rows[source].append((source, token, expert))
        if phase == 2:
            histograms.zero_()
            source_rows = [[] for _ in range(ep_size)]
        for receiver in range(ep_size):
            counts, local_counts = counts_and_offsets(histograms, receiver, local_experts)
            incoming = []
            for source in range(ep_size):
                outgoing = sorted(source_rows[source], key=lambda row: row[2])
                selected = [row for row in outgoing if row[2] // local_experts == receiver]
                assert int(counts[2, source]) == len(selected)
                assert int(counts[3, source]) == len(incoming)
                incoming.extend(selected)
                sent_to_peers = [
                    sum(row[2] // local_experts == peer for row in source_rows[receiver]) for peer in range(ep_size)
                ]
                assert counts[0].tolist() == sent_to_peers
                assert counts[1].tolist() == [sum(sent_to_peers[:peer]) for peer in range(ep_size)]
            assert len(incoming) <= capacity
            order, valid = expert_permutation(local_counts, capacity)
            assert valid.tolist() == [True] * len(incoming) + [False] * (capacity - len(incoming))
            reserved = incoming + [(-1, -1, -1)] * (capacity - len(incoming))
            sorted_rows = [reserved[i] for i in order.tolist()]
            expected = sorted(incoming, key=lambda row: row[2])
            assert sorted_rows[: len(incoming)] == expected
            assert sorted_rows[len(incoming) :] == [(-1, -1, -1)] * (capacity - len(incoming))
            assert local_counts.sum(dim=0).tolist() == [
                sum(row[2] % local_experts == e for row in incoming) for e in range(local_experts)
            ]


def test_global_adapter_identity_survives_different_and_reloaded_slots():
    for source_ids, receiver_ids in [([101, 202], [202, 101]), ([303, 101], [101, 303])]:
        source_slots = torch.tensor([0, 1, -1, 0, -1])
        wire = lora_slots_to_ids(source_slots, torch.tensor(source_ids))
        received = lora_ids_to_slots(wire, torch.tensor(receiver_ids))
        expected = [receiver_ids.index(source_ids[s]) if s >= 0 else -1 for s in source_slots.tolist()]
        assert received.tolist() == expected
        assert lora_slots_to_ids(received, torch.tensor(receiver_ids)).tolist() == wire.tolist()
    assert lora_ids_to_slots(torch.tensor([999, -1]), torch.tensor([101, 202])).tolist() == [-1, -1]


def test_capacity_includes_larger_peers_and_empty_bucket():
    assert receive_capacity(5, 4, 2, 4) == 40
    assert receive_capacity(5, 4, 2, 1) == 20
    assert receive_capacity(0, 4, 2, 4) == 1


def test_device_count_path_has_no_routing_host_reads_or_host_transport():
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithDeviceCounts

    tree = ast.parse(textwrap.dedent(inspect.getsource(TokenDispatcherWithDeviceCounts)))
    prohibited = {"item", "cpu", "numpy", "tolist", "synchronize", "async_all_to_all", "repeat_interleave"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
            assert name not in prohibited, f"Routing host dependency reintroduced: {name}"


@pytest.mark.parametrize("counts", [[0, 2, 0], [0, 0, 0]])
def test_capacity_lora_rows_cannot_activate_stale_adapters(counts):
    from vllm_ascend.lora.fused_moe import _recover_moe_lora_routing_all2all

    context = SimpleNamespace(
        local_num_experts=3, capacity_lora_indices=True, exchanged_lora_indices=torch.tensor([1, 0, 1, 1, 0, 0])
    )
    expert_ids, slots = _recover_moe_lora_routing_all2all(context, torch.tensor(counts))
    assert slots.tolist() == [1, 0][: sum(counts)] + [-1] * (6 - sum(counts))
    if sum(counts):
        assert expert_ids[:2].tolist() == [1, 1]


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("supported_hardware", [False, True])
def test_native_selection_uses_shared_configuration(full, lora, supported_hardware):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.ops.fused_moe.moe_comm_method import AlltoAllCommImpl

    config = SimpleNamespace(
        lora_config=object() if lora else None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if full else CUDAGraphMode.NONE
        ),
    )
    instance = AlltoAllCommImpl.__new__(AlltoAllCommImpl)
    instance.moe_config = SimpleNamespace(experts_per_token=2, num_experts=8, num_local_experts=4)
    profile = get_hardware_profile(AscendDeviceType.A3 if supported_hardware else AscendDeviceType.A2)
    module = "vllm_ascend.ops.fused_moe.moe_comm_method"
    with (
        patch(f"{module}.get_current_vllm_config_or_none", return_value=config),
        patch(f"{module}.get_current_hardware_profile", return_value=profile),
        patch(f"{module}.TokenDispatcherWithDeviceCounts") as native,
        patch(f"{module}.TokenDispatcherWithAll2AllV") as eager,
    ):
        instance._get_token_dispatcher()
        assert native.called == (full and lora and supported_hardware)
        assert eager.called != native.called
