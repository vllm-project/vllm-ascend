# SPDX-License-Identifier: Apache-2.0
"""DSv4 shared-tuple admission must reuse the planner tuple height."""

from types import SimpleNamespace

import torch
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

import vllm_ascend.patch.platform.patch_kv_cache_utils as kv_cache_utils_patch

TARGET_LAYERS = 41
MTP_LAYERS = 3


def _mla(page_size_padded: int) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        tokens_per_state=4,
        model_version="deepseek_v4",
        page_size_padded=page_size_padded,
    )


def _groups(mtp_layers: int) -> list[KVCacheGroupSpec]:
    target, mtp, indexer = _mla(65536), _mla(40960), _mla(49152)
    main = {f"model.layers.{i}.self_attn": target for i in range(TARGET_LAYERS)}
    main.update({f"mtp.{i}.self_attn": mtp for i in range(mtp_layers)})
    index = {f"model.layers.{TARGET_LAYERS}.indexer": indexer}
    return [
        KVCacheGroupSpec(layer_names=list(main), kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(main)),
        KVCacheGroupSpec(layer_names=list(index), kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(index)),
    ]


def _vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
        model_config=SimpleNamespace(max_model_len=4096),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=1,
    )


def _assert_admission_matches_planner(mtp_layers: int) -> None:
    groups = _groups(mtp_layers)
    config = _vllm_config()
    pool = kv_cache_utils_patch._ascend_pool_bytes_per_block(config, groups)
    blocks = sum(group.kv_cache_spec.max_memory_usage_pages(config) for group in groups)
    needed = kv_cache_utils_patch._ascend_max_memory_usage_bytes_from_groups(config, groups)
    assert needed == blocks * pool


def test_admission_matches_planner_divisor_with_mtp_slots() -> None:
    _assert_admission_matches_planner(MTP_LAYERS)


def test_admission_matches_planner_divisor_without_mtp_slots() -> None:
    _assert_admission_matches_planner(0)
