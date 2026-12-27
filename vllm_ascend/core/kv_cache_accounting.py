# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend exceptions to Core device pool accounting.

Core handles ordinary single-backing pools and computes HiSparse device
capacity independently of the host pool. A one-block probe is valid for
linear placement, or as a conservative bound when alignment adds padding:
device_bytes(n) <= n * device_bytes(1). Never sum alias descriptors.
Policies that cannot meet this bound must supply a safe per-block budget.
"""

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheGroup

from vllm_ascend.core.kv_cache_protocols import PoolAccounting
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def device_pool_bytes_per_block(vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]) -> int | None:
    """Prefer private hardware pools, then one spec owner. None delegates to Core."""
    # The 310P runner allocates private buffers unless it can share uniform
    # Mamba slots. Standard MRv2 runners materialize Core's shared backing.
    if len(kv_cache_groups) > 1 and not get_current_hardware_profile().supports(
        HardwareCapability.STANDARD_WORKER_PATCHES
    ):
        from vllm_ascend._310p.kv_cache_sharing import get_310p_private_pool_bytes_per_block

        private_bytes = get_310p_private_pool_bytes_per_block(vllm_config, kv_cache_groups)
        if private_bytes is not None:
            return private_bytes
    # An adapter can account for allocations outside Core's shared pool.
    hooks: set[PoolAccounting] = {
        hook
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
        if (hook := getattr(type(spec), "get_ascend_pool_bytes_per_block", None)) is not None
    }
    if len(hooks) > 1:
        raise ValueError("Conflicting KV cache pool accounting hooks.")
    if hooks:
        (account,) = hooks
        return account(vllm_config, kv_cache_groups)
    # Core probes one block for ordinary single-backing placements.
    return None
