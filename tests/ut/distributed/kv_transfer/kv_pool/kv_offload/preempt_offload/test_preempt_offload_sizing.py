# SPDX-License-Identifier: Apache-2.0
"""CPU block sizing of Ascend PreemptOffloadConnector before and since vLLM #71176."""

import torch
from vllm.v1.kv_cache_interface import KVCacheConfig

from tests.ut.kv_cache_config_utils import pipeline_stage
from tests.ut.kvpp_utils import make_cache_config
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload import manager, sizing
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.sizing import num_cpu_blocks

GPU_BLOCKS = 8


def _tensor_config() -> KVCacheConfig:
    """A config as built before vLLM #71176, placing the layers' tensors."""
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
    return make_cache_config({"layer": spec}, num_blocks=GPU_BLOCKS)


def _planned_config(*stage_bytes_per_block: int) -> KVCacheConfig:
    """A config as vLLM #71176 planning describes it: no tensor, a geometry per stage."""
    config = KVCacheConfig(num_blocks=GPU_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[])
    config.pipeline_stages = tuple(pipeline_stage(bytes_per_block) for bytes_per_block in stage_bytes_per_block)
    return config


def _plan_by_tensors(monkeypatch):
    monkeypatch.setattr(sizing, "KV_CACHE_PLANNED_ACROSS_STAGES", False)


def _plan_by_stages(monkeypatch):
    monkeypatch.setattr(sizing, "KV_CACHE_PLANNED_ACROSS_STAGES", True)


def test_cpu_blocks_scale_with_the_placed_tensors(monkeypatch):
    _plan_by_tensors(monkeypatch)
    config = _tensor_config()
    gpu_bytes = sum(t.size for t in config.kv_cache_tensors)

    assert num_cpu_blocks(config, cpu_capacity_bytes=gpu_bytes // 2) == GPU_BLOCKS // 2
    assert num_cpu_blocks(config, cpu_capacity_bytes=None, offload_host_memory_ratio=1.5) == 12


def test_cpu_blocks_scale_with_the_gpu_blocks_without_a_capacity(monkeypatch):
    _plan_by_stages(monkeypatch)
    config = _planned_config(1024)

    assert num_cpu_blocks(config, cpu_capacity_bytes=None, offload_host_memory_ratio=1.5) == 12


def test_scheduler_and_every_stage_size_the_cpu_pool_alike(monkeypatch):
    """The scheduler holds no tensor and a worker only its stage's, so all follow the largest stage."""
    _plan_by_stages(monkeypatch)
    small_stage = _tensor_config().kv_cache_tensors[0].size // GPU_BLOCKS
    large_stage = 2 * small_stage
    scheduler_config = _planned_config(small_stage, large_stage)
    worker_of_small_stage = _planned_config(small_stage, large_stage)
    worker_of_small_stage.kv_cache_tensors = _tensor_config().kv_cache_tensors
    capacity = GPU_BLOCKS * large_stage

    counts = {
        num_cpu_blocks(config, cpu_capacity_bytes=capacity) for config in (scheduler_config, worker_of_small_stage)
    }

    assert counts == {GPU_BLOCKS}
    # Sized by its own tensors alone, the small stage would hold twice the blocks.
    _plan_by_tensors(monkeypatch)
    assert num_cpu_blocks(worker_of_small_stage, cpu_capacity_bytes=capacity) == 2 * GPU_BLOCKS


def test_cpu_config_of_a_planned_scheduler_needs_no_tensor(monkeypatch):
    _plan_by_stages(monkeypatch)
    monkeypatch.setattr(manager, "KV_CACHE_PLANNED_ACROSS_STAGES", True)
    gpu_config = _planned_config(64, 96)

    cpu_config = manager.PreemptOffloadScheduler._derive_cpu_config(gpu_config, cpu_capacity_bytes=GPU_BLOCKS * 64)

    assert cpu_config.num_blocks == GPU_BLOCKS * 64 // 96
    assert cpu_config.kv_cache_tensors == []
    assert cpu_config.pipeline_stages == gpu_config.pipeline_stages
