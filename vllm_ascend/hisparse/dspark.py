# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan device-resident DSpark groups in the v0.34 HiSparse pool."""

from collections import defaultdict

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _max_memory_usage_bytes_from_groups,
    _pool_bytes_per_block,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)


def plan_hisparse_draft_groups(
    config: VllmConfig,
    target: list[KVCacheGroupSpec],
    draft_specs: dict[str, KVCacheSpec],
    *,
    optimize: bool = True,
) -> list[KVCacheGroupSpec]:
    """Keep draft block tables separate and select a grouping by device cost."""
    if not draft_specs:
        return target
    buckets: dict[KVCacheSpec, list[str]] = defaultdict(list)
    for name, spec in draft_specs.items():
        if type(spec) not in (FullAttentionSpec, SlidingWindowSpec) or spec.dtype != torch.bfloat16:
            raise ValueError(f"HiSparse DSpark requires a BF16 dense draft cache for {name}.")
        buckets[spec].append(name)

    def make_grouping(names: list[str], width: int) -> list[KVCacheGroupSpec]:
        count = cdiv(len(names), width)
        groups = []
        for i in range(count):
            group_names = names[i::count]
            spec = UniformTypeKVCacheSpecs.from_specs({name: draft_specs[name] for name in group_names})
            assert spec is not None
            groups.append(KVCacheGroupSpec(group_names, spec))
        return groups

    layer_buckets = list(buckets.values())
    selected = [make_grouping(names, len(names)) for names in layer_buckets]
    # Runner V2 enumerates attention groups before recurrent groups.
    recurrent = [group for group in target if isinstance(group.kv_cache_spec, MambaSpec)]
    attention = [group for group in target if not isinstance(group.kv_cache_spec, MambaSpec)]

    def place(groups: list[list[KVCacheGroupSpec]]) -> list[KVCacheGroupSpec]:
        return [*attention, *(group for bucket in groups for group in bucket), *recurrent]

    if not optimize:
        return place(selected)
    builder = DefaultKVCacheConfigBuilder()

    def cost(candidate: list[list[KVCacheGroupSpec]]) -> tuple[int, int]:
        groups = place(candidate)
        return (
            _max_memory_usage_bytes_from_groups(builder, config, groups),
            _pool_bytes_per_block(config, [group for group in groups if not group.host_resident]),
        )

    for i, names in enumerate(layer_buckets):
        best_cost = cost(selected)
        baseline_bytes = best_cost[0]
        best = selected[i]
        for width in range(1, len(names)):
            grouping = make_grouping(names, width)
            candidate_cost = cost([*selected[:i], grouping, *selected[i + 1 :]])
            if candidate_cost[0] < baseline_bytes and candidate_cost < best_cost:
                best_cost, best = candidate_cost, grouping
        selected[i] = best
    return place(selected)
