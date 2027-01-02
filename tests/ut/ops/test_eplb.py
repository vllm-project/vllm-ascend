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
from vllm_ascend.ops.triton.eplb import refresh_replica_routing_table_triton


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


def test_refresh_replica_routing_table_triton_full_and_incremental():
    logical_map, replica_count = _eplb_inputs()
    expected = build_expert_replica_routing_table(logical_map, replica_count, ep_rank=1)
    table = torch.full_like(expected, -1)

    refresh_replica_routing_table_triton(table, logical_map, replica_count, ep_rank=1)
    torch.testing.assert_close(table, expected)

    # Mutate logical expert 1 and refresh only column 1; other columns remain untouched.
    updated_map = logical_map.clone()
    updated_map[1, 0] = 6
    updated_map[1, 1] = 7
    sentinel_col0 = table[:, 0].clone()
    refresh_replica_routing_table_triton(
        table,
        updated_map,
        replica_count,
        ep_rank=1,
        changed_experts=torch.tensor([1], dtype=torch.int32),
    )
    expected_updated = build_expert_replica_routing_table(updated_map, replica_count, ep_rank=1)
    torch.testing.assert_close(table[:, 1], expected_updated[:, 1])
    torch.testing.assert_close(table[:, 0], sentinel_col0)

    # Empty changed_experts is a no-op; invalid ranks raise ValueError.
    before = table.clone()
    refresh_replica_routing_table_triton(
        table,
        updated_map,
        replica_count,
        ep_rank=1,
        changed_experts=torch.empty((0,), dtype=torch.int32),
    )
    torch.testing.assert_close(table, before)

    with pytest.raises(ValueError, match="invalid rank"):
        refresh_replica_routing_table_triton(table[0], updated_map, replica_count)
