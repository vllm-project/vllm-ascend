# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse feature gating and spec predicates."""

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheSpec, SparseCacheRole

from vllm_ascend.attention.kv_cache_interface import AscendIndexerKPoolSpec, get_kv_cache_compression_ratio

CANN_KPOOL_MAX_POOLED_ROWS = 2048
URMA_PREFETCH_KEY = "enable_hisparse_urma_prefetch"


def is_hisparse_enabled(vllm_config: VllmConfig | None) -> bool:
    """Whether Core HiSparse is configured on ``vllm_config``."""
    return getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None


def is_urma_prefetch_enabled(config: VllmConfig) -> bool:
    """Read the local URMA opt-in from a standalone or nested HiSparseConnector."""
    transfer = getattr(config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None)
    if transfer is None or not extra:
        return False
    if transfer.kv_connector == "HiSparseConnector":
        return extra.get(URMA_PREFETCH_KEY) is True
    if transfer.kv_connector != "MultiConnector":
        return False

    # Preserve the last explicit setting when multiple children specify it.
    for child in reversed(extra.get("connectors", [])):
        if child.get("kv_connector") != "HiSparseConnector":
            continue
        options = child.get("kv_connector_extra_config") or {}
        if URMA_PREFETCH_KEY in options:
            return options[URMA_PREFETCH_KEY] is True
    return False


def is_pooled_hisparse_indexer(spec: KVCacheSpec) -> bool:
    """Identify the device-only compressed KPool key cache."""
    return (
        isinstance(spec, AscendIndexerKPoolSpec)
        and spec.cache_role is SparseCacheRole.INDEXER
        and get_kv_cache_compression_ratio(spec) > 1
    )
