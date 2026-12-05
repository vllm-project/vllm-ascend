# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm_ascend.core.cache_pool_planning import rewrite_fixed_pool_planning

PLANNER_SOURCE = """\
def plan(builder, vllm_config, available_memory, projected_groups_per_worker):
    override = vllm_config.override
    if override is not None:
        adjusted_memory = []
        for groups, avail_mem in zip(projected_groups_per_worker, available_memory):
            bytes_per_block = groups
            adjusted_memory.append(override * bytes_per_block)
        available_memory = adjusted_memory
    # Reserve the null block BlockPool permanently holds back,
    check_memory = [memory - group for memory, group in zip(available_memory, projected_groups_per_worker)]
    return available_memory, check_memory
"""


@pytest.mark.parametrize("override", [None, 4, 128])
@pytest.mark.parametrize("fixed", [(0, 0), (20, 35), (100, 5)])
def test_independent_budget_reserves_fixed_bytes_without_consuming_primary_ids(override, fixed):
    source = rewrite_fixed_pool_planning(PLANNER_SOURCE)
    reserved = dict(zip((10, 5), fixed))
    scope = {"_ascend_fixed_pool_bytes": lambda builder, config, group: reserved[group]}
    exec(compile(source, "<fixed-pool-planner>", "exec"), scope)
    available, usable = scope["plan"](None, SimpleNamespace(override=override), [180, 120], [10, 5])
    if override is None:
        assert available == [180 - fixed[0], 120 - fixed[1]]
        assert usable == [170 - fixed[0], 115 - fixed[1]]
    else:
        # An explicit override still means exactly that many primary IDs.
        assert available == [override * 10, override * 5]
        assert usable == [(override - 1) * 10, (override - 1) * 5]


def test_planning_bridge_is_idempotent():
    source = rewrite_fixed_pool_planning(PLANNER_SOURCE)
    assert rewrite_fixed_pool_planning(source) == source


@pytest.mark.parametrize(
    "source",
    [
        PLANNER_SOURCE.replace("adjusted_memory.append(override * bytes_per_block)", "pass"),
        PLANNER_SOURCE.replace("# Reserve the null block BlockPool permanently holds back,", "# changed"),
        PLANNER_SOURCE + "\n# adjusted_memory.append(override * bytes_per_block)\n",
    ],
)
def test_changed_or_ambiguous_upstream_contract_is_rejected(source):
    with pytest.raises(RuntimeError, match="vLLM KV planner changed"):
        rewrite_fixed_pool_planning(source)
