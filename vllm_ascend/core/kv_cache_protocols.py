# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Optional KV cache callbacks, typed as seen by the caller after method binding.

Model discovery and grouping use Core's SupportsKVCacheGrouping. Backends
keep Core's customize_spec. Implement only the additional callbacks needed,
without inheriting a common base or registering another policy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheSpec

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
        CacheReusePolicy,
    )


class CacheReuseProvider(Protocol):
    """Model.get_ascend_cache_reuse_policy is independent of SupportsKVCacheGrouping."""

    def __call__(self) -> CacheReusePolicy | None: ...


class ModelPlacement(Protocol):
    """Model.get_ascend_kv_cache_config for ordinary projected groups."""

    def __call__(self, config: VllmConfig, groups: list[KVCacheGroup], num_blocks: int, /) -> KVCacheConfig | None: ...


class HiSparsePlacement(Protocol):
    """Model.place_ascend_hisparse_cache. Declining keeps HiSparse active."""

    def __call__(
        self,
        config: VllmConfig,
        groups: list[KVCacheGroup],
        num_blocks: int,
        default_placement: Callable[[VllmConfig, list[KVCacheGroup], int], KVCacheConfig],
        /,
    ) -> KVCacheConfig | None: ...


class SharedBackingGroups(Protocol):
    """Spec.get_shared_backing_groups may supply DSpark groups and draft-to-owner aliases before grouping."""

    def __call__(
        self, config: VllmConfig, layers: dict[str, KVCacheLayerConfig], /
    ) -> tuple[list[KVCacheGroup], dict[str, str]] | None: ...


class PoolAccounting(Protocol):
    """Spec.get_ascend_pool_bytes_per_block accounts for the whole device pool, never just one layer."""

    def __call__(self, config: VllmConfig, groups: list[KVCacheGroup], /) -> int | None: ...


class BackendLayout(Protocol):
    """Backend.resolve_kv_cache_spec returns the original or a replacement spec before grouping."""

    def __call__(self, layer: Any, config: VllmConfig, spec: KVCacheSpec, /) -> KVCacheSpec: ...


class ComponentPreference(Protocol):
    """Backend.uses_contiguous_cache_components can also be a bool. Physical constraints take precedence."""

    def __call__(self, spec: KVCacheSpec, /) -> bool: ...


class BackendBinding(Protocol):
    """Backend.bind_kv_cache binds views of Core storage. Absent hooks keep Core's binding."""

    def __call__(self, layer: Any, page: torch.Tensor, spec: KVCacheSpec, config: KVCacheConfig, /) -> None: ...
