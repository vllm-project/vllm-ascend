# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Model discovery shared by Ascend KV cache planning and HiSparse."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig

if TYPE_CHECKING:
    from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping

    from vllm_ascend.core.kv_cache_protocols import CacheReuseProvider
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
        CacheReusePolicy,
    )


def resolve_cache_model_cls(vllm_config: VllmConfig) -> type[SupportsKVCacheGrouping] | None:
    """Resolve the target model only when Core advertises SupportsKVCacheGrouping.

    A model providing get_ascend_kv_cache_config or place_ascend_hisparse_cache
    must also implement get_kv_cache_groups. For default grouping, delegate to
    vllm.v1.core.kv_cache_planning.get_kv_cache_groups directly to avoid
    re-entering model dispatch. Placement receives the current PP stage's
    groups and returns None to fall back to the standard planner.

    Models that let HiSparse own grouping must explicitly declare
    supports_ascend_hisparse_grouping. Ordinary models stay lazily loaded.
    """
    model = getattr(vllm_config, "model_config", None)
    if model is None or getattr(model, "supports_kv_cache_grouping", False) is not True:
        return None
    model_cls, _ = model.registry.resolve_model_cls(model.architectures, model)
    return model_cls


def supports_bounded_replay(model_config: Any) -> bool:
    from vllm_ascend.models.deepseek_v41 import BOUNDED_REPLAY_ARCHITECTURES

    architectures = getattr(model_config, "architectures", None) or ()
    return any(name in BOUNDED_REPLAY_ARCHITECTURES for name in architectures)


def get_cache_reuse_policy(vllm_config: VllmConfig) -> CacheReusePolicy | None:
    """Resolve reuse independently of grouping, only for shared-buffer planning.

    Use the same registry and target architectures as Core, including model
    overrides. A text model type alone cannot identify the selected wrapper.
    """
    model = getattr(vllm_config, "model_config", None)
    architectures = getattr(model, "architectures", None)
    if not architectures:
        return None
    model_cls, _ = model.registry.resolve_model_cls(architectures, model)
    provider: CacheReuseProvider | None = getattr(model_cls, "get_ascend_cache_reuse_policy", None)
    return provider() if provider is not None else None
