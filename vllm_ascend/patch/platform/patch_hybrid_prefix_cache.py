# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable
from vllm_ascend.utils import vllm_version_is

_original_connector_lookup = KVCacheManager.get_computed_blocks_for_connector


def get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
    result = _original_connector_lookup(self, request, max_cache_hit_length)
    blocks, num_local, _, hit_diverged = result
    if hit_diverged:
        for manager, group_blocks in zip(self.coordinator.single_type_managers, blocks.blocks, strict=True):
            if (
                isinstance(manager, SlidingWindowManager)
                and is_prefix_cacheable(manager.kv_cache_spec)
                and len(group_blocks) * manager.block_size < num_local
            ):
                # A suffix transfer cannot restore window history before its start.
                return *self.get_computed_blocks(request, max_cache_hit_length), False
    return result


if vllm_version_is("0.34.0"):
    KVCacheManager.get_computed_blocks_for_connector = get_computed_blocks_for_connector
