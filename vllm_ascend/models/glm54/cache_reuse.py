# SPDX-License-Identifier: Apache-2.0
from types import MappingProxyType

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    CacheReusePolicy,
    SpecReuseRules,
)
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec

GLM54_SPEC_REUSE_RULES: SpecReuseRules = MappingProxyType(
    {
        AscendMLAAttentionSpec: True,
        AscendSFAIndexerCacheSpec: True,
        Glm54WindowCacheSpec: True,
    }
)


GLM54_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=GLM54_SPEC_REUSE_RULES,
    supported_backends=("memcache",),
    preserve_native_cache_entry_bindings=True,
)
