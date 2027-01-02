from __future__ import annotations

import pytest
import torch

from vllm_ascend.distributed.eplb.zero_copy_planner import (
    ZeroCopyInfeasibleError,
    plan_multilayer_zero_copy,
    plan_zero_copy_migration,
    verify_zero_copy_plan,
)
from vllm_ascend.ops.triton.eplb import (
    batched_record_and_clear_triton,
    refresh_replica_routing_table_triton,
)


def test_zero_copy_ep4_plan_keeps_all_experts_live() -> None:
    current = ((0, 1), (2, 3), (0, 1), (2, 3))
    target = ((0, 2), (1, 3), (0, 1), (2, 3))
    plan = plan_zero_copy_migration(current, target, 4, allow_rank_slot_relabel=True)
    report = verify_zero_copy_plan(plan, current, target, 4)
    assert report.ok
    assert report.zero_staging_buffer
    assert plan.num_redundant_experts == 4


def test_zero_copy_rejects_k0_changes() -> None:
    current = ((0, 1),)
    target = ((1, 0),)
    with pytest.raises(ZeroCopyInfeasibleError):
        plan_zero_copy_migration(current, target, 2)


def test_multilayer_schedule_is_parameterized() -> None:
    current = [((0, 1), (2, 3), (0, 1), (2, 3))] * 3
    target = [((0, 2), (1, 3), (0, 1), (2, 3))] * 3
    schedule, plans = plan_multilayer_zero_copy(current, target, 4, rank_node_ids=(0, 0, 0, 0))
    assert len(plans) == 3
    assert sum(len(wave) for wave in schedule) == 6


def test_batched_stats_and_compact_refresh_cpu_reference() -> None:
    slab = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    load = torch.zeros(4, dtype=torch.int32)
    result = batched_record_and_clear_triton(slab, load, True, local_expert_start=1)
    assert result.launches == 1
    assert load.tolist() == [0, 4, 6, 0]
    assert torch.count_nonzero(slab) == 0

    mapping = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    counts = torch.tensor([2, 1], dtype=torch.int32)
    table = torch.empty((4, 2), dtype=torch.int32)
    refresh_replica_routing_table_triton(table, mapping, replica_counts=counts, ep_rank=0)
    assert table[:, 0].tolist() == [10, 11, 10, 11]
    assert table[:, 1].tolist() == [20, 20, 20, 20]
