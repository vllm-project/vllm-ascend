# SPDX-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.distributed.eplb.tensor_ops import (
    EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS,
    build_expert_replica_routing_table,
)
from vllm_ascend.ops.fused_moe.eplb import (
    map_to_physical,
    map_to_physical_for_ascend,
    record_expert_tokens,
)
from vllm_ascend.ops.triton.eplb import (
    batched_record_and_clear_triton,
    fused_eplb_load_stats_and_zero_triton,
)


def _eplb_inputs():
    logical_to_physical_map = torch.tensor(
        [[0, 4, -1], [1, 5, -1], [2, -1, -1]],
        dtype=torch.int64,
    )
    logical_replica_count = torch.tensor([2, 2, 1], dtype=torch.int64)
    return logical_to_physical_map, logical_replica_count


def test_build_expert_replica_routing_table_applies_rank_and_expert_offsets():
    logical_map, replica_count = _eplb_inputs()

    rank0_routing_table = build_expert_replica_routing_table(
        logical_map,
        replica_count,
        ep_rank=0,
    )
    rank1_routing_table = build_expert_replica_routing_table(
        logical_map,
        replica_count,
        ep_rank=1,
    )

    assert rank0_routing_table.shape == (EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS, 3)
    assert rank0_routing_table.dtype == torch.int32
    torch.testing.assert_close(
        rank0_routing_table[0],
        torch.tensor([0, 5, 2], dtype=torch.int32),
    )
    torch.testing.assert_close(
        rank1_routing_table[0],
        torch.tensor([4, 1, 2], dtype=torch.int32),
    )
    torch.testing.assert_close(rank0_routing_table[1], rank1_routing_table[0])


def test_map_to_physical_uses_periodic_rows():
    logical_map, replica_count = _eplb_inputs()
    routing_table = build_expert_replica_routing_table(
        logical_map,
        replica_count,
        ep_rank=0,
    )
    topk_ids = torch.zeros(
        (EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS + 1, 2),
        dtype=torch.int64,
    )
    topk_ids[:, 1] = 1

    physical_ids = map_to_physical(topk_ids, routing_table)

    assert physical_ids[0, 0] == 0
    assert physical_ids[EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS - 1, 0] == 4
    assert physical_ids[EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS, 0] == physical_ids[0, 0]
    assert physical_ids[EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS, 1] == physical_ids[0, 1]


def test_map_and_record_operator_counts():
    routing_table = torch.tensor(
        [[0, 3], [2, 1], [0, 3], [2, 1]],
        dtype=torch.int32,
    )
    topk_ids = torch.tensor(
        [[0, 1], [0, 1], [0, 1], [0, 1]],
        dtype=torch.int32,
    )
    expert_load = torch.zeros(4, dtype=torch.int32)

    physical_ids = map_to_physical_for_ascend(topk_ids, routing_table)

    torch.testing.assert_close(
        physical_ids,
        torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32),
    )
    counts = torch.tensor([2, 1, 1, 2], dtype=torch.int32)
    record_expert_tokens(counts, expert_load, torch.tensor(True), 1, 0)
    torch.testing.assert_close(expert_load, counts)
    record_expert_tokens(counts.cumsum(0), expert_load, torch.tensor(True), 0, 0)
    torch.testing.assert_close(expert_load, counts * 2)
    record_expert_tokens(counts, expert_load, torch.tensor(False), 1, 0)
    torch.testing.assert_close(expert_load, counts * 2)


def test_batched_record_and_clear_triton_accumulates_and_clears():
    slab = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    load_2d = torch.zeros((2, 4), dtype=torch.int64)

    batched_record_and_clear_triton(slab, load_2d, torch.tensor(True), local_expert_start=2)
    torch.testing.assert_close(load_2d, torch.tensor([[0, 0, 1, 2], [0, 0, 3, 4]], dtype=torch.int64))
    assert int(slab.sum().item()) == 0

    # Disabled flag still clears the slab without modifying expert_load_pass.
    slab.copy_(torch.tensor([[5, 6], [7, 8]], dtype=torch.int32))
    batched_record_and_clear_triton(slab, load_2d, torch.tensor(False), local_expert_start=2)
    torch.testing.assert_close(load_2d, torch.tensor([[0, 0, 1, 2], [0, 0, 3, 4]], dtype=torch.int64))
    assert int(slab.sum().item()) == 0

    # 1D target sums across layers.
    slab.copy_(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32))
    load_1d = torch.zeros((4,), dtype=torch.int32)
    batched_record_and_clear_triton(slab, load_1d, True, local_expert_start=1)
    torch.testing.assert_close(load_1d, torch.tensor([0, 4, 6, 0], dtype=torch.int32))

    with pytest.raises(ValueError, match="exceed expert_load_pass"):
        batched_record_and_clear_triton(slab, load_1d, True, local_expert_start=3)


def test_fused_eplb_load_stats_and_zero_triton_matches_reference():
    load = torch.tensor(
        [
            [10, 20, 30, 40],
            [5, 15, 25, 35],
        ],
        dtype=torch.int32,
    )
    ep_size = 2
    per_rank = load.reshape(2, ep_size, -1).sum(dim=-1).float()
    expected = torch.stack([per_rank.mean(dim=1).sum(), per_rank.max(dim=1).values.sum()])

    actual = fused_eplb_load_stats_and_zero_triton(load, ep_size, zero_after=False)
    torch.testing.assert_close(actual, expected)
    assert int(load.sum().item()) > 0

    actual_zero = fused_eplb_load_stats_and_zero_triton(load, ep_size, zero_after=True)
    torch.testing.assert_close(actual_zero, expected)
    assert int(load.sum().item()) == 0

    with pytest.raises(ValueError, match="divisible by ep_size"):
        fused_eplb_load_stats_and_zero_triton(load, ep_size=3)
