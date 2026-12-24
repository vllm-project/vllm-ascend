# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill shared-buffer eligibility for dense Qwen3.5-family text models."""

from types import MappingProxyType

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import CacheReusePolicy


def _is_gdn_state(spec: KVCacheSpec) -> bool:
    return (
        isinstance(spec, MambaSpec) and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN and len(spec.shapes) == 2
    )


QWEN3_5_CACHE_REUSE_POLICY = CacheReusePolicy(
    spec_reuse_rules=MappingProxyType({AttentionSpec: True, FullAttentionSpec: True, MambaSpec: _is_gdn_state}),
    supported_backends=("memcache",),
)
