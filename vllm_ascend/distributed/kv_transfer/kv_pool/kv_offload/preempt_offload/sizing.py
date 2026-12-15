# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU block count of Ascend PreemptOffloadConnector, shared by its scheduler and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_ascend.core.kv_cache_compat import KV_CACHE_PLANNED_ACROSS_STAGES, get_max_stage_bytes_per_block
from vllm_ascend.utils import get_kv_cache_tensor_layers

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def num_cpu_blocks(
    kv_cache_config: KVCacheConfig,
    cpu_capacity_bytes: int | None,
    offload_host_memory_ratio: float = 1,
) -> int:
    """The CPU blocks held for the GPU KV cache blocks that ``kv_cache_config`` describes.

    Without a capacity, the GPU block count scaled by ``offload_host_memory_ratio``.
    With one, as many blocks as it holds, sized for the pipeline stage with the
    largest blocks so that the scheduler and every worker derive the same count.
    """
    num_gpu_blocks = kv_cache_config.num_blocks
    if cpu_capacity_bytes is None:
        return max(1, int(offload_host_memory_ratio * num_gpu_blocks))
    largest_stage_bytes = get_max_stage_bytes_per_block(kv_cache_config)
    if KV_CACHE_PLANNED_ACROSS_STAGES and largest_stage_bytes is not None:
        # The scheduler's config places no tensor. Planning reports the bytes of
        # every stage's blocks instead.
        return max(1, cpu_capacity_bytes // largest_stage_bytes)
    gpu_total_bytes = sum(t.size for t in kv_cache_config.kv_cache_tensors if get_kv_cache_tensor_layers(t))
    return max(1, num_gpu_blocks * cpu_capacity_bytes // gpu_total_bytes)
