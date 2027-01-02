# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Configuration and limits for perceptual similarity caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .phash_index import PHASH_NUM_BANDS

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Default matcher implementation; alternatives register themselves with
# ``register_cache_matcher`` and select it via ``similarity_cache.matcher``.
DEFAULT_MATCHER = "phash_ssim"
PARALLEL_SIMILARITY_COMPUTE_THRESHOLD = 3
MAX_SIMILARITY_COMPUTE_WORKERS = 8
# Configured persistent host-buffer bounds, in bytes.
MIN_RESIZED_IMAGE_RECV_BUFFER_SIZE = 4 * 1024
MAX_RESIZED_IMAGE_RECV_BUFFER_SIZE = 512 * 1024 * 1024
DEFAULT_RESIZED_IMAGE_RECV_BUFFER_SIZE = MAX_RESIZED_IMAGE_RECV_BUFFER_SIZE
# A single resized tensor above this size is not loaded for optional matching.
MAX_RESIZED_IMAGE_TRANSFER_SIZE = 1024 * 1024 * 1024
# Default capacity bounds for the matcher-lifetime similarity metadata. When
# the cache reaches ``max_capacity * eviction_threshold`` entries, randomly
# evicted entries shrink it back to ``max_capacity * lower_watermark``.
DEFAULT_SIMILARITY_CACHE_MAX_CAPACITY = 1_000_000
DEFAULT_SIMILARITY_EVICTION_THRESHOLD = 0.95
DEFAULT_SIMILARITY_LOWER_WATERMARK = 0.90
# Normalized CLIP pixel range (1/std); shared with the SSIM implementation.
DEFAULT_DATA_RANGE = 3.7
DEFAULT_SHARED_INDEX_TIMEOUT_MS = 1000


@dataclass(frozen=True)
class SimilarityCacheConfig:
    """Validated ``ec_connector_extra_config.similarity_cache`` settings."""

    enabled: bool = False
    matcher: str = DEFAULT_MATCHER
    max_hamming: int = PHASH_NUM_BANDS - 1
    ssim_threshold: float = 0.99
    # None takes the model layout's data range; a number overrides it.
    ssim_data_range: float | None = None
    resized_image_recv_buffer_size: int = DEFAULT_RESIZED_IMAGE_RECV_BUFFER_SIZE
    max_capacity: int = DEFAULT_SIMILARITY_CACHE_MAX_CAPACITY
    eviction_threshold: float = DEFAULT_SIMILARITY_EVICTION_THRESHOLD
    lower_watermark: float = DEFAULT_SIMILARITY_LOWER_WATERMARK
    # None keeps the index local. All DPs sharing metadata use one endpoint
    # and deployment namespace; neither contains a DP rank.
    shared_index_endpoint: str | None = None
    shared_index_namespace: str = "default"
    shared_index_timeout_ms: int = DEFAULT_SHARED_INDEX_TIMEOUT_MS
    # Embedded mode starts the metadata server in serving DP index zero.
    # External mode connects to a separately managed service instead.
    shared_index_mode: str = "embedded"

    def __post_init__(self) -> None:
        if self.shared_index_mode not in ("embedded", "external"):
            raise ValueError("similarity_cache.shared_index_mode must be embedded or external")
        endpoint = self.shared_index_endpoint
        if endpoint is not None and (
            not isinstance(endpoint, str)
            or not endpoint.startswith(("tcp://", "ipc://"))
            or not endpoint.split("://", 1)[1]
        ):
            raise ValueError("similarity_cache.shared_index_endpoint must be a tcp:// or ipc:// address")
        if not isinstance(self.shared_index_namespace, str) or not self.shared_index_namespace.strip():
            raise ValueError("similarity_cache.shared_index_namespace must be a nonempty string")
        if (
            isinstance(self.shared_index_timeout_ms, bool)
            or not isinstance(self.shared_index_timeout_ms, int)
            or not 0 < self.shared_index_timeout_ms <= 2**31 - 1
        ):
            raise ValueError("similarity_cache.shared_index_timeout_ms must be a positive 32-bit integer")
        if isinstance(self.max_hamming, bool) or not isinstance(self.max_hamming, int):
            raise ValueError("similarity_cache.max_hamming must be an integer")
        if not 0 <= self.max_hamming < PHASH_NUM_BANDS:
            raise ValueError(f"similarity_cache.max_hamming must be between 0 and {PHASH_NUM_BANDS - 1}")
        if isinstance(self.max_capacity, bool) or not isinstance(self.max_capacity, int):
            raise ValueError("similarity_cache.max_capacity must be an integer")
        if self.max_capacity <= 0:
            raise ValueError("similarity_cache.max_capacity must be a positive integer")
        if isinstance(self.eviction_threshold, bool) or not isinstance(self.eviction_threshold, (int, float)):
            raise ValueError("similarity_cache.eviction_threshold must be a number")
        if not 0.0 < self.eviction_threshold <= 1.0:
            raise ValueError("similarity_cache.eviction_threshold must be greater than 0 and at most 1")
        if isinstance(self.lower_watermark, bool) or not isinstance(self.lower_watermark, (int, float)):
            raise ValueError("similarity_cache.lower_watermark must be a number")
        if not 0.0 < self.lower_watermark < self.eviction_threshold:
            raise ValueError("similarity_cache.lower_watermark must be greater than 0 and less than eviction_threshold")

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> SimilarityCacheConfig:
        ec_config = vllm_config.ec_transfer_config
        if ec_config is None:
            raise ValueError("ECMemcacheConnector requires ec_transfer_config")
        raw = ec_config.get_from_extra_config("similarity_cache", {})
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("ec_connector_extra_config.similarity_cache must be a mapping")

        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("similarity_cache.enabled must be a boolean")

        matcher = raw.get("matcher", DEFAULT_MATCHER)
        if not isinstance(matcher, str) or not matcher:
            raise ValueError(f"similarity_cache.matcher must be a non-empty string, got {matcher!r}")

        max_hamming = raw.get("max_hamming", PHASH_NUM_BANDS - 1)

        ssim_threshold = raw.get("ssim_threshold", 0.99)
        if isinstance(ssim_threshold, bool) or not isinstance(ssim_threshold, (int, float)):
            raise ValueError("similarity_cache.ssim_threshold must be a number")
        ssim_threshold = float(ssim_threshold)
        if not 0.0 <= ssim_threshold <= 1.0:
            raise ValueError("similarity_cache.ssim_threshold must be between 0 and 1")

        ssim_data_range = raw.get("ssim_data_range")
        if ssim_data_range is not None:
            if isinstance(ssim_data_range, bool) or not isinstance(ssim_data_range, (int, float)):
                raise ValueError("similarity_cache.ssim_data_range must be a number or null")
            ssim_data_range = float(ssim_data_range)
            if ssim_data_range <= 0:
                raise ValueError("similarity_cache.ssim_data_range must be greater than 0")

        resized_image_recv_buffer_size = raw.get(
            "resized_image_recv_buffer_size",
            DEFAULT_RESIZED_IMAGE_RECV_BUFFER_SIZE,
        )
        if isinstance(resized_image_recv_buffer_size, bool) or not isinstance(resized_image_recv_buffer_size, int):
            raise ValueError("similarity_cache.resized_image_recv_buffer_size must be an integer")
        if not (
            MIN_RESIZED_IMAGE_RECV_BUFFER_SIZE <= resized_image_recv_buffer_size <= MAX_RESIZED_IMAGE_RECV_BUFFER_SIZE
        ):
            raise ValueError(
                "similarity_cache.resized_image_recv_buffer_size must be between "
                f"{MIN_RESIZED_IMAGE_RECV_BUFFER_SIZE} and "
                f"{MAX_RESIZED_IMAGE_RECV_BUFFER_SIZE} bytes, got "
                f"{resized_image_recv_buffer_size}"
            )

        max_capacity = raw.get("max_capacity", DEFAULT_SIMILARITY_CACHE_MAX_CAPACITY)
        if isinstance(max_capacity, bool) or not isinstance(max_capacity, int):
            raise ValueError("similarity_cache.max_capacity must be an integer")
        if max_capacity <= 0:
            raise ValueError("similarity_cache.max_capacity must be a positive integer")

        eviction_threshold = raw.get(
            "eviction_threshold",
            DEFAULT_SIMILARITY_EVICTION_THRESHOLD,
        )
        if isinstance(eviction_threshold, bool) or not isinstance(eviction_threshold, (int, float)):
            raise ValueError("similarity_cache.eviction_threshold must be a number")
        eviction_threshold = float(eviction_threshold)
        if not 0.0 < eviction_threshold <= 1.0:
            raise ValueError("similarity_cache.eviction_threshold must be greater than 0 and at most 1")

        lower_watermark = raw.get("lower_watermark", DEFAULT_SIMILARITY_LOWER_WATERMARK)
        if isinstance(lower_watermark, bool) or not isinstance(lower_watermark, (int, float)):
            raise ValueError("similarity_cache.lower_watermark must be a number")
        lower_watermark = float(lower_watermark)
        if not 0.0 < lower_watermark < eviction_threshold:
            raise ValueError("similarity_cache.lower_watermark must be greater than 0 and less than eviction_threshold")

        return cls(
            enabled=enabled,
            matcher=matcher,
            max_hamming=max_hamming,
            ssim_threshold=ssim_threshold,
            ssim_data_range=ssim_data_range,
            resized_image_recv_buffer_size=resized_image_recv_buffer_size,
            max_capacity=max_capacity,
            eviction_threshold=eviction_threshold,
            lower_watermark=lower_watermark,
            shared_index_endpoint=raw.get("shared_index_endpoint"),
            shared_index_namespace=raw.get("shared_index_namespace", "default"),
            shared_index_timeout_ms=raw.get("shared_index_timeout_ms", DEFAULT_SHARED_INDEX_TIMEOUT_MS),
            shared_index_mode=raw.get("shared_index_mode", "embedded"),
        )
