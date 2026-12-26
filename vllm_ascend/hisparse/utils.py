# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse feature gating and spec predicates."""

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheSpec, SparseCacheRole

from vllm_ascend.attention.kv_cache_interface import AscendIndexerKPoolSpec, get_kv_cache_compression_ratio

CANN_KPOOL_MAX_POOLED_ROWS = 2048


def is_hisparse_enabled(vllm_config: VllmConfig | None) -> bool:
    """Whether Core HiSparse is configured on ``vllm_config``."""
    return getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None


def is_pooled_hisparse_indexer(spec: KVCacheSpec) -> bool:
    """Identify the device-only compressed KPool key cache."""
    return (
        isinstance(spec, AscendIndexerKPoolSpec)
        and spec.cache_role is SparseCacheRole.INDEXER
        and get_kv_cache_compression_ratio(spec) > 1
    )
