# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-contract bridge for fixed device-pool budgets in vLLM 0.34."""


def rewrite_fixed_pool_planning(source: str) -> str:
    """Extend the released planner once, rejecting an unknown source contract."""
    if "_ascend_fixed_pool_bytes" in source:
        return source
    replacements = (
        (
            "adjusted_memory.append(override * bytes_per_block)",
            "adjusted_memory.append(override * bytes_per_block + "
            "_ascend_fixed_pool_bytes(builder, vllm_config, groups))",
        ),
        (
            "    # Reserve the null block BlockPool permanently holds back,",
            "    available_memory = [\n"
            "        memory - _ascend_fixed_pool_bytes(builder, vllm_config, groups)\n"
            "        for groups, memory in zip(projected_groups_per_worker, available_memory)\n"
            "    ]\n\n"
            "    # Reserve the null block BlockPool permanently holds back,",
        ),
    )
    for anchor, replacement in replacements:
        if source.count(anchor) != 1:
            raise RuntimeError(
                "The vLLM KV planner changed; review the Ascend fixed-pool "
                f"budget bridge before enabling independent pools: {anchor!r}"
            )
        source = source.replace(anchor, replacement)
    return source
