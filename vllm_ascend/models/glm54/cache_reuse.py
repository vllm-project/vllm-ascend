# SPDX-License-Identifier: Apache-2.0
from collections.abc import Mapping
from types import MappingProxyType

from vllm.v1.kv_cache_interface import KVCacheSpec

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


def _resolve_source_kv_entry_dependencies(
    specs_by_entry: Mapping[str, KVCacheSpec],
    layer_id_by_entry: Mapping[str, int],
) -> dict[str, tuple[str, ...]]:
    mla_by_layer = {
        layer_id_by_entry[name]: name
        for name, spec in specs_by_entry.items()
        if isinstance(spec, AscendMLAAttentionSpec) and not getattr(spec, "is_draft", False)
    }
    return {
        name: (mla_by_layer[spec.source_layer_index],)
        for name, spec in specs_by_entry.items()
        if isinstance(spec, Glm54WindowCacheSpec) and spec.source_layer_index is not None
    }


GLM54_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=GLM54_SPEC_REUSE_RULES,
    supported_backends=("memcache",),
    preserve_native_cache_entry_bindings=True,
    resolve_source_kv_entry_dependencies=_resolve_source_kv_entry_dependencies,
)
