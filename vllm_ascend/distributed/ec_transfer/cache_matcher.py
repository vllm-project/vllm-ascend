# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Cache matcher interface for the encoder cache.

Implementations register a factory under ``similarity_cache.matcher``; the
default ``phash_ssim`` implementation lives in the ``similarity`` subpackage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from vllm_ascend.distributed.ec_transfer.similarity.similarity_cache_config import (
    SimilarityCacheConfig,
)
from vllm_ascend.distributed.ec_transfer.similarity.similarity_index import (
    SimilarityIndex,
)
from vllm_ascend.distributed.ec_transfer.similarity.similarity_layout import (
    SimilarityLayout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    MemcacheBackend,
)


class CacheMatcher(ABC):
    """Match a multimodal item against cached encoder entries."""

    @abstractmethod
    def get_cached_match(self, mm_hash: str) -> str | None:
        """Return a previously computed match for ``mm_hash``, if any."""

    @abstractmethod
    def find_match(self, mm_hash: str, feature: Any) -> str | None:
        """Find a cached entry that matches ``feature``, or ``None``.

        The implementation chooses the algorithm and may persist whatever it
        needs for future lookups. Miss reasons are implementation-defined and
        logged by the implementation.
        """

    @abstractmethod
    def ensure_available(self, mm_hashes: list[str], features: list[Any]) -> None:
        """Prewarm the matcher for a batch of cache misses."""

    @abstractmethod
    def persist_miss(self, mm_hash: str, feature: Any) -> None:
        """Persist data for a missed item so future requests can match it."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources."""


# Registered before the engine starts and read-only afterwards. External
# implementations call register_cache_matcher() at import time.
_CACHE_MATCHER_FACTORIES: dict[str, Callable[..., CacheMatcher]] = {}


def register_cache_matcher(name: str, factory: Callable[..., CacheMatcher]) -> None:
    """Register a matcher factory for ``similarity_cache.matcher``."""
    _CACHE_MATCHER_FACTORIES[name] = factory


def build_cache_matcher(
    backend: MemcacheBackend,
    config: SimilarityCacheConfig,
    *,
    layout: SimilarityLayout,
    model_id: str,
    index: SimilarityIndex | None = None,
) -> CacheMatcher:
    """Build the matcher registered for ``config.matcher``."""
    factory = _CACHE_MATCHER_FACTORIES.get(config.matcher)
    if factory is None:
        raise ValueError(f"unknown cache matcher: {config.matcher!r}; registered: {sorted(_CACHE_MATCHER_FACTORIES)}")
    return factory(backend, config, layout=layout, model_id=model_id, index=index)


def _build_phash_ssim(
    backend: MemcacheBackend,
    config: SimilarityCacheConfig,
    *,
    layout: SimilarityLayout,
    model_id: str,
    index: SimilarityIndex | None = None,
) -> CacheMatcher:
    """Default implementation; imported lazily to avoid an import cycle."""
    from vllm_ascend.distributed.ec_transfer.similarity.memcache_resized_tensor_store import (
        MemcacheResizedTensorStore,
    )
    from vllm_ascend.distributed.ec_transfer.similarity.phash_ssim_matcher import (
        PhashSSIMCacheMatcher,
    )

    store = MemcacheResizedTensorStore(
        backend,
        layout,
        model_id,
        config.resized_image_recv_buffer_size,
        data_range=config.ssim_data_range,
    )
    return PhashSSIMCacheMatcher(
        backend,
        config,
        store=store,
        layout=layout,
        index=index,
    )


register_cache_matcher("phash_ssim", _build_phash_ssim)
