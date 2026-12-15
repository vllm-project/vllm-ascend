# SPDX-License-Identifier: Apache-2.0
"""Build connector test inputs with Core-resolved cache metadata."""

from copy import copy
from types import SimpleNamespace

import torch
from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup


def make_resolved_cache_config(config, cache=None):
    cache = copy(cache)
    if cache is None:
        num_layers = config.model_config.get_num_layers(config.parallel_config)
        spec = AttentionSpec(
            block_size=config.cache_config.block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        )
        cache = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroup(
                    kv_cache_specs={f"model.layers.{index}.attn": spec for index in range(num_layers)},
                    manager_config=FullAttentionManager.config(),
                    block_size=spec.block_size,
                    dcp_sharded=spec.dcp_sharded,
                )
            ],
            num_blocks=4,
            hash_block_size=None,
            cache_hit_alignment_tokens=None,
            prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
        )
    if isinstance(getattr(cache, "hash_block_size", None), int) and isinstance(
        getattr(cache, "cache_hit_alignment_tokens", None), int
    ):
        return cache
    # EngineCore resolves the scheduler representation, then publishes the same
    # metadata to worker plans (whose UniformType containers remain intact).
    scheduler_cache = copy(cache)
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(scheduler_cache, config)
    if not isinstance(getattr(cache, "hash_block_size", None), int):
        cache.hash_block_size = hash_block_size
    if not isinstance(getattr(cache, "cache_hit_alignment_tokens", None), int):
        cache.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
            scheduler_cache, config, scheduler_block_size, cache.hash_block_size
        )
    if "prefix_cache_retention_interval" not in vars(cache):
        cache.prefix_cache_retention_interval = config.cache_config.prefix_cache_retention_interval
    return cache
