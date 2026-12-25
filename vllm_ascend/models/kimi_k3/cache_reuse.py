# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 layerwise buffer reuse policy."""

from types import MappingProxyType

from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import CacheReusePolicy

# The planner excludes draft/independent layers and validates KDA state semantics.
KIMI_K3_CACHE_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=MappingProxyType(
        {
            AscendMLAAttentionSpec: True,
            MLAAttentionSpec: True,
            MambaSpec: True,
        }
    ),
    supported_backends=("memcache",),
)
