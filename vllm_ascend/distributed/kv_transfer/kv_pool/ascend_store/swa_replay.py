# SPDX-License-Identifier: Apache-2.0
"""Detect effective replay without imposing CANN protocol layout restrictions."""

from typing import Any


def has_swa_replay(vllm_config: Any, kv_cache_config: Any) -> bool:
    if not getattr(vllm_config.cache_config, "swa_bounded_replay", False) or kv_cache_config is None:
        return False
    windows = [
        getattr(getattr(group, "kv_cache_spec", group), "prefix_replay_tokens", 0)
        for group in kv_cache_config.kv_cache_groups
    ]
    return any(isinstance(window, int) and window > 0 for window in windows)


def store_replay_enabled(vllm_config: Any, kv_cache_config: Any, *, use_layerwise: bool) -> bool:
    # This flag controls request-level receive safety, not model admission.
    # Native Store owns PCP/DCP key partitioning. Model/runner validation owns
    # replay layout support; the legacy CANN protocol must not override either.
    # Layerwise Store has its own load lifecycle and must not be forced through
    # request-level async receive or request-level load-spec rewrites.
    return not use_layerwise and has_swa_replay(vllm_config, kv_cache_config)
