# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import MappingProxyType

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import SpecReuseRules


def _packed_main_can_rotate(spec: AscendMLAAttentionSpec) -> bool:
    return spec.cache_sparse_sfa_c8 and not spec.cache_sparse_sfa_turboquant


# Keep KDA/ReplaySSM and draft state resident. The planner leaves unlisted
# specs and all draft layers in dedicated slots.
KIMI_K31_SPEC_REUSE_RULES: SpecReuseRules = MappingProxyType(
    {
        AscendMLAAttentionSpec: _packed_main_can_rotate,
        AscendSFAIndexerCacheSpec: True,
    }
)
