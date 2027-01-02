# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified GLM cache spec eligibility for layerwise buffer reuse."""

from types import MappingProxyType

from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    get_kv_cache_compression_ratio,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import CacheReusePolicy


def _is_reusable_glm_mla_spec(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and get_kv_cache_compression_ratio(spec) == 1


GLM_CACHE_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=MappingProxyType(
        {
            AscendMLAAttentionSpec: _is_reusable_glm_mla_spec,
            MLAAttentionSpec: _is_reusable_glm_mla_spec,
            AscendSFAIndexerCacheSpec: True,
            MambaSpec: True,
            CircularBufferSpec: False,
        }
    ),
    supported_backends=("memcache", "mooncake"),
)
