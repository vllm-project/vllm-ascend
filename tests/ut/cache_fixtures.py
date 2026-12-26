# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Construct upstream cache groups for tests that start from physical layouts."""

from dataclasses import dataclass

from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core.single_type_kv_cache_manager import MambaManager


@dataclass(frozen=True, kw_only=True)
class MambaLayout(kvi.MambaSpec):
    params: MambaManager.Params = MambaManager.Params()


def fixture_policy(spec: kvi.KVCacheSpec) -> kvi.ManagerConfig:
    """Supply a manager for layout-only test data."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )

    from vllm_ascend.attention.kv_cache_interface import (
        AscendCircularBufferSpec,
        AscendIndexerKPoolTailSpec,
        AscendSlidingWindowMLASpec,
        CircularBufferSpec,
    )

    if isinstance(spec, AscendIndexerKPoolTailSpec):
        from vllm_ascend.models.glm5next.kv_cache import KpoolTailManager

        return KpoolTailManager.config()
    if isinstance(spec, AscendCircularBufferSpec):
        from vllm_ascend.models.deepseek_v41.cache_config import AscendCircularBufferManager

        return AscendCircularBufferManager.config()
    if isinstance(spec, CircularBufferSpec):
        return CircularBufferManager.config()
    if isinstance(spec, AscendSlidingWindowMLASpec) or (
        isinstance(spec, kvi.MLAAttentionSpec) and getattr(spec, "sliding_window", None) is not None
    ):
        return SlidingWindowManager.config(
            sliding_window=spec.sliding_window,
            extra_retained_tokens=spec.extra_retained_tokens,
            bounded_replay=spec.bounded_replay,
        )
    if isinstance(spec, MambaLayout):
        return kvi.ManagerConfig(MambaManager, spec.params)
    if isinstance(spec, kvi.MambaSpec):
        return MambaManager.config()
    if isinstance(spec, kvi.AttentionSpec):
        return FullAttentionManager.config()
    raise TypeError(f"Unsupported KV cache fixture: {type(spec).__name__}")


def make_cache_group(layer_names, kv_cache_spec, **kwargs) -> kvi.KVCacheGroup:
    layouts = kv_cache_spec if isinstance(kv_cache_spec, dict) else dict.fromkeys(layer_names, kv_cache_spec)
    layers = {name: kvi.KVCacheLayerConfig(fixture_policy(layouts[name]), layouts[name]) for name in layer_names}
    if not layers:
        spec = next(iter(layouts.values())) if isinstance(kv_cache_spec, dict) else kv_cache_spec
        return kvi.KVCacheGroup({}, fixture_policy(spec), spec.block_size, spec.dcp_sharded, **kwargs)
    return kvi.KVCacheGroup.from_layers(layers, **kwargs)


def first_layout(group):
    return next(iter(group.kv_cache_specs.values()))
