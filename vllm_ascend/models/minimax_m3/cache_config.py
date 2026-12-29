# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MiniMax M3 DSpark cache placement."""

from dataclasses import replace
from typing import cast

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block, can_share_block_table, get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, KVCacheSpec

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder, _DSparkKVCacheGroup
from vllm_ascend.core.kv_cache_interface import (
    AscendMiniMaxM3Int8CacheSpec,
    AscendSFAIndexerCacheSpec,
    get_shared_backing_layers,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


class MiniMaxM3KVCacheConfigBuilder(AscendKVCacheConfigBuilder):
    """Share target pages with DSpark windows while keeping independent block tables."""

    def _get_model_kv_cache_groups(
        self, vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
    ) -> list[KVCacheGroup] | None:
        speculative = vllm_config.speculative_config
        if speculative is None or speculative.method != "dspark":
            return None
        specs = {name: layer.spec for name, layer in layer_configs.items()}
        if {type(s) for s in specs.values()} != {
            FullAttentionSpec,
            AscendMiniMaxM3Int8CacheSpec,
            AscendSFAIndexerCacheSpec,
            SlidingWindowSpec,
        }:
            return None

        # Only direct pull resolves producer and consumer group IDs per layer.
        # The producer keeps its unified block table.
        transfer = vllm_config.kv_transfer_config
        if transfer:
            if (
                transfer.kv_connector != "MooncakeConnectorV2"
                or transfer.kv_role != "kv_consumer"
                or not transfer.get_from_extra_config("use_ascend_direct", False)
                or transfer.get_from_extra_config("use_layerwise", False)
            ):
                return None
        elif vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            return None

        # Aliased C8 layouts require local owners and native sparse support.
        if (
            vllm_config.parallel_config.pipeline_parallel_size != 1
            or KVPPConfig.from_vllm_config(vllm_config).size != 1
            or not get_current_hardware_profile().supports(HardwareCapability.NATIVE_INT8_SPARSE)
        ):
            return None

        indexers = [s for s in specs.values() if isinstance(s, AscendSFAIndexerCacheSpec)]
        span = indexers[0].block_size
        if any(s.indexer_cp_size <= 1 or s.block_size != span for s in indexers):
            return None
        if any(span % s.block_size for s in specs.values()):
            return None

        # The indexer spans one logical block across ranks but stores only its local rows.
        aligned = {
            name: replace(cast(KVCacheSpec, s), tokens_per_state=s.indexer_cp_size)
            if isinstance(s, AscendSFAIndexerCacheSpec)
            else replace(s, block_size=span, page_size_padded=None)
            for name, s in specs.items()
        }
        # Pair in model order. C8 layers also inherit FullAttentionSpec but
        # cannot back BF16 windows.
        owners = {name: s for name, s in aligned.items() if type(s) is FullAttentionSpec}
        windows = {name: s for name, s in aligned.items() if isinstance(s, SlidingWindowSpec)}
        if len(owners) < len(windows) or any(s.dtype != torch.bfloat16 or s.is_draft for s in owners.values()):
            return None
        backing = dict(zip(windows, owners))
        full, draft = next(iter(owners.values())), next(iter(windows.values()))
        # Each alias must refer to the same byte range of the first target descriptor.
        if (
            any(owners[name] != full or layer_configs[name].is_draft for name in backing.values())
            or any(s != draft or not layer_configs[name].is_draft for name, s in windows.items())
            or full.dtype != draft.dtype
            or full.num_kv_heads != draft.num_kv_heads
            or not (full.head_size == full.head_size_v == draft.head_size == draft.head_size_v)
            or full.page_size_bytes != draft.page_size_bytes
        ):
            return None

        # Place the selected owners first and retain the draft's sliding window.
        target = {name: owners[name] for name in backing.values()} | {
            name: s for name, s in aligned.items() if name not in windows
        }
        target_layers = {name: replace(layer_configs[name], spec=spec) for name, spec in target.items()}
        draft_layers = {name: replace(layer_configs[name], spec=spec) for name, spec in windows.items()}
        if not can_share_block_table(target_layers) or not can_share_block_table(draft_layers):
            return None
        logger.info_once(
            "DSpark shares %d draft layers with target pages (window=%d, block=%d).",
            len(windows),
            draft.sliding_window,
            span,
        )
        return [
            KVCacheGroup.from_layers(target_layers),
            _DSparkKVCacheGroup.from_layers(draft_layers, backing_layers=backing),
        ]

    def _build_model_kv_cache_config(self, vllm_config, kv_cache_groups, num_blocks):
        if not get_shared_backing_layers(kv_cache_groups):
            return None
        target, draft = kv_cache_groups
        config = get_kv_cache_config_from_groups(vllm_config, [target], num_blocks)
        config.kv_cache_tensors.append(replace(config.kv_cache_tensors[0], layers=draft.layer_names))
        return config

    def _get_model_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        if not get_shared_backing_layers(kv_cache_groups):
            return None
        return _pool_bytes_per_block(vllm_config, kv_cache_groups[:1])
