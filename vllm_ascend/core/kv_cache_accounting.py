# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend exceptions to Core device pool accounting.

Core handles ordinary single-backing pools and computes HiSparse device
capacity independently of the host pool. A one-block probe is valid for
linear placement, or as a conservative bound when alignment adds padding:
device_bytes(n) <= n * device_bytes(1). Never sum alias descriptors.
Policies that cannot meet this bound must supply a safe per-block budget.
"""

from dataclasses import replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_config_builder import KVCacheConfigBuilder
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

from vllm_ascend.core.kv_cache_protocols import PoolAccounting
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_cache_reuse_policy,
    get_layerwise_offload_config,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)


def device_pool_bytes_per_block(
    builder: KVCacheConfigBuilder, vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> int | None:
    """Prefer layerwise reuse, then private hardware pools, then one spec owner.

    None delegates to Core. Probe the final projected groups through placement
    only, without recursively asking Core for capacity.
    """
    extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
    if extra_config is not None and kv_cache_groups and get_cache_reuse_policy(vllm_config) is not None:
        probe = builder.get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks=1)
        backing_bytes = get_layerwise_reuse_backing_bytes(probe)
        if backing_bytes is not None:
            return backing_bytes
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


def apply_layerwise_budget(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    """Publish actual backing bytes for this placement without changing runtime config."""
    kv_transfer_config = kv_cache_config.kv_transfer_config
    reuse_layout = plan_layerwise_cache_reuse(kv_cache_config, vllm_config)
    if reuse_layout is not None:
        assert kv_transfer_config is not None
        # Core budgets these bytes and the scheduler uses the value to detect reuse.
        kv_cache_config.kv_transfer_config = replace(
            kv_transfer_config,
            kv_connector_extra_config={
                **kv_transfer_config.kv_connector_extra_config,
                LAYERWISE_REUSE_BACKING_BYTES: reuse_layout.kv_cache_tensors[0].size,
            },
        )
    return kv_cache_config
