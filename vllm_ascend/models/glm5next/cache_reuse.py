# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM cache spec eligibility for layerwise buffer reuse."""

from types import MappingProxyType

from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import CacheReusePolicy
from vllm_ascend.models.glm5next.cache_config import _is_glm5_next_main_spec

GLM5_NEXT_CACHE_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=MappingProxyType(
        {
            AscendMLAAttentionSpec: _is_glm5_next_main_spec,
            MLAAttentionSpec: _is_glm5_next_main_spec,
            MambaSpec: True,
            AscendIndexerKPoolTailSpec: False,
        }
    ),
    supported_backends=("memcache", "mooncake"),
)


GLM_DSA_CACHE_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=MappingProxyType(
        {
            AscendMLAAttentionSpec: True,
            AscendSFAIndexerCacheSpec: True,
        }
    ),
    supported_backends=("memcache", "mooncake"),
)

GLM_DSA_MOONCAKE_CACHE_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=MappingProxyType({AscendMLAAttentionSpec: True}),
    supported_backends=("mooncake",),
)
