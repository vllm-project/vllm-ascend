# SPDX-License-Identifier: Apache-2.0
"""Build connector test inputs with Core-resolved cache metadata."""

from copy import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import torch
from transformers import PretrainedConfig
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, VllmConfig
from vllm.config.model_arch import ModelArchitectureConfig
from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

from vllm_ascend.utils import vllm_version_is


def make_save_manager(*pool_ids: int):
    """Expose the ID calls directly and model v0.36.0 pool calls with integer stand-ins."""
    manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(block_pool_ids=pool_ids),
        get_block_ids=Mock(),
        get_num_free_blocks=Mock(),
        touch_block_ids=Mock(),
        free_block_ids=Mock(),
    )
    if vllm_version_is("0.36.0"):
        manager.block_pool = SimpleNamespace(
            blocks=range(1024),
            touch=manager.touch_block_ids,
            free_blocks=manager.free_block_ids,
            get_num_free_blocks=manager.get_num_free_blocks,
        )
    return manager


def make_vllm_config(
    *,
    pp_size: int = 1,
    tp_size: int = 2,
    pcp_size: int = 1,
    dcp_size: int = 1,
    rank: int = 0,
    interleave: int = 1,
    use_mla: bool = False,
    num_kv_heads: int = 1,
    prefix_match_unit: int | None = None,
    additional_config: dict[str, Any] | None = None,
) -> VllmConfig:
    """Build a lightweight real VllmConfig without loading weights or NPU state."""
    model = ModelConfig.__new__(ModelConfig)
    model.model = "org/model"
    model.enforce_eager = False
    model.multimodal_config = None
    model.hf_text_config = PretrainedConfig()
    model.model_arch_config = ModelArchitectureConfig(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        text_model_type=None,
        hidden_size=128,
        total_num_hidden_layers=7,
        total_num_attention_heads=max(1, num_kv_heads),
        head_size=16,
        vocab_size=1024,
        total_num_kv_heads=num_kv_heads,
        num_experts=0,
        num_experts_per_token=0,
        quantization_config=None,
        is_deepseek_mla=use_mla,
        is_mm_prefix_lm=False,
        rswa_window=None,
        derived_max_model_len_and_key=(1024, None),
    )
    config = VllmConfig(
        parallel_config=ParallelConfig(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=interleave,
            rank=rank,
        ),
        cache_config=CacheConfig(block_size=16, cache_dtype="auto", prefix_match_unit=prefix_match_unit),
        device_config=DeviceConfig("cpu"),
        additional_config=dict(additional_config) if additional_config is not None else {},
    )
    config.model_config = model
    return config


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
        layer_cfg = FullAttentionManager.layer_config(spec)
        cache = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroup.from_layers({f"model.layers.{index}.attn": layer_cfg for index in range(num_layers)})
            ],
            num_blocks=4,
            hash_block_size=None,
            cache_hit_alignment_tokens=None,
            prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
        )
    if "pipeline_stages" not in vars(cache):
        cache.pipeline_stages = ()
    if isinstance(getattr(cache, "hash_block_size", None), int) and isinstance(
        getattr(cache, "cache_hit_alignment_tokens", None), int
    ):
        return cache
    # EngineCore resolves the scheduler representation, then publishes the same
    # metadata to worker plans (whose UniformType containers remain intact).
    scheduler_cache = copy(cache)
    # These test configs have no per-group DCP overrides.
    if isinstance(config.parallel_config, Mock):
        config.parallel_config.max_dcp_size = config.parallel_config.decode_context_parallel_size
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
