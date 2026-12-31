# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MiniMax M3 DSpark cache placement policy."""

from dataclasses import dataclass, replace
from typing import cast

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, KVCacheSpec

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.attention.kv_cache_interface import (
    AscendPackedAttentionSpec,
    AscendSFAIndexerCacheSpec,
    KVCacheBackingLayout,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.utils import is_hisparse_enabled


@dataclass(frozen=True, kw_only=True)
class AscendMiniMaxM3Int8CacheSpec(AscendPackedAttentionSpec):
    """INT8 K/V with one FP32 GBSA K scale per token and head."""

    @staticmethod
    def get_shared_backing_groups(
        config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
    ) -> tuple[list[KVCacheGroup], dict[str, str]] | None:
        return get_shared_backing_groups(config, layer_configs)

    @property
    def state_content_size_bytes(self) -> int:
        return super().state_content_size_bytes + get_dtype_size(torch.float32)

    def get_packed_cache_layout(
        self, kernel_block_size: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        kv_shape = (kernel_block_size, self.num_kv_heads, self.head_size)
        # The singleton scale lane gives Mooncake the usual HND block axes.
        scale_shape = (self.num_kv_heads, kernel_block_size, 1)
        return (kv_shape, kv_shape, scale_shape), (self.dtype, self.dtype, torch.float32)


def get_dspark_backing_layout(layer_configs: dict[str, KVCacheLayerConfig]) -> KVCacheBackingLayout | None:
    """Pair draft windows with unquantized target layers in model order."""
    specs = {name: cfg.spec for name, cfg in layer_configs.items()}
    managers = {cfg.manager_cls for cfg in layer_configs.values()}
    spec_types = {type(s) for s in specs.values()}
    if not {AscendMiniMaxM3Int8CacheSpec, AscendSFAIndexerCacheSpec}.issubset(spec_types):
        return None
    if not {FullAttentionManager, SlidingWindowManager}.issubset(managers):
        return None

    indexers = [s for s in specs.values() if isinstance(s, AscendSFAIndexerCacheSpec)]
    span = indexers[0].block_size
    if any(s.indexer_cp_size <= 1 or s.block_size != span for s in indexers):
        return None

    # C8 layers also use FullAttentionManager but cannot back BF16 windows.
    owners = {
        name: s
        for name, s in specs.items()
        if layer_configs[name].manager_cls is FullAttentionManager
        and not isinstance(s, (AscendMiniMaxM3Int8CacheSpec, AscendSFAIndexerCacheSpec))
    }
    windows = [name for name, cfg in layer_configs.items() if cfg.manager_cls is SlidingWindowManager]
    if len(owners) < len(windows) or any(
        s.dtype != torch.bfloat16 or layer_configs[name].is_draft for name, s in owners.items()
    ):
        return None
    return KVCacheBackingLayout(block_size=span, backing_layers=dict(zip(windows, owners)))


def get_shared_backing_groups(
    config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> tuple[list[KVCacheGroup], dict[str, str]] | None:
    """Plan MiniMax BF16 window aliases before Core promotes sliding layers."""
    layout = get_dspark_backing_layout(layer_configs)
    if layout is None:
        return None
    specs = {name: layer.spec for name, layer in layer_configs.items()}
    transfer = config.kv_transfer_config
    if transfer:
        if (
            transfer.kv_connector != "MooncakeConnectorV2"
            or transfer.kv_role != "kv_consumer"
            or not transfer.get_from_extra_config("use_ascend_direct", False)
            or transfer.get_from_extra_config("use_layerwise", False)
        ):
            return None
    elif config.scheduler_config.disable_hybrid_kv_cache_manager:
        return None

    # Direct pull resolves the producer and consumer group IDs per layer.
    # Preserve the draft window here, before generic grouping promotes it
    # to full attention. The producer keeps its unified block table.
    if (
        is_hisparse_enabled(config)
        or config.parallel_config.pipeline_parallel_size != 1
        or KVPPConfig.from_vllm_config(config).size != 1
        or not get_current_hardware_profile().supports(HardwareCapability.NATIVE_INT8_SPARSE)
    ):
        return None

    span = layout.block_size
    if any(span % s.block_size for s in specs.values()):
        return None

    # The indexer spans one logical block across ranks but stores only its local rows.
    aligned = {
        name: replace(cast(KVCacheSpec, s), tokens_per_state=s.indexer_cp_size)
        if isinstance(s, AscendSFAIndexerCacheSpec)
        else replace(s, block_size=span, page_size_padded=None)
        for name, s in specs.items()
    }
    backing = layout.backing_layers
    windows = {name: s for name, s in aligned.items() if layer_configs[name].manager_cls is SlidingWindowManager}
    if not windows or windows.keys() != backing.keys():
        return None

    owners = {}
    for name in backing.values():
        owner = aligned.get(name)
        if (
            owner is None
            or layer_configs[name].manager_cls is not FullAttentionManager
            or layer_configs[name].is_draft
            or name in owners
        ):
            return None
        owners[name] = owner
    full, draft = next(iter(owners.values())), next(iter(windows.values()))
    if (
        any(s != full for s in owners.values())
        or any(s != draft or not layer_configs[name].is_draft for name, s in windows.items())
        or full.dtype != draft.dtype
        or full.num_kv_heads != draft.num_kv_heads
        or not (full.head_size == full.head_size_v == draft.head_size == draft.head_size_v)
        or full.page_size_bytes != draft.page_size_bytes
    ):
        return None

    # Place owners first so the shared tensor descriptor follows the declared mapping.
    target = owners | {name: s for name, s in aligned.items() if name not in windows}
    # Preserve the native manager policy, including the draft's sliding window.
    target_layers = {name: replace(layer_configs[name], spec=spec) for name, spec in target.items()}
    draft_layers = {name: replace(layer_configs[name], spec=windows[name]) for name in backing}
    if not can_share_block_table(target_layers) or not can_share_block_table(draft_layers):
        return None
    groups = [KVCacheGroup.from_layers(target_layers), KVCacheGroup.from_layers(draft_layers)]
    logger.info_once(
        "DSpark shares %d draft layers with target pages (window=%d, block=%d).",
        len(windows),
        groups[1].manager_config.params.sliding_window,
        span,
    )
    return groups, backing
