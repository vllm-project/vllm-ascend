# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared full-history and recurrent grouping for Kimi K3 and K3.1."""

from collections.abc import Mapping

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

_KIMI_K3_TARGET_LAYER_PREFIX = "language_model.model.layers."
_KIMI_K3_DRAFT_LAYER_PREFIX = "model.layers."


def make_kimi_cache_groups(
    full_history_configs: Mapping[str, KVCacheLayerConfig],
    recurrent_configs: Mapping[str, KVCacheLayerConfig],
    *,
    recurrent_group_size: int,
) -> list[KVCacheGroup] | None:
    """Share full-history ownership and balance recurrent groups by slot budget.

    Callers validate roles and geometry, and supply layer configs in layer
    order with target attention first. The recurrent slot budget is explicit:
    K3 uses target plus draft pages, whereas K3.1 overlays only target MLA
    pages, excluding both indexer and draft storage.
    """
    if not full_history_configs or not can_share_block_table(dict(full_history_configs)):
        return None
    groups = [KVCacheGroup.from_layers(full_history_configs)]
    names = list(recurrent_configs)
    count = cdiv(len(names), recurrent_group_size)
    for i in range(count):
        layer_configs = {name: recurrent_configs[name] for name in names[i::count]}
        if not can_share_block_table(layer_configs):
            return None
        groups.append(KVCacheGroup.from_layers(layer_configs))
    return groups


def _get_kimi_k3_dspark_mixed_kv_cache_groups(
    layer_configs: Mapping[str, KVCacheLayerConfig],
) -> list[KVCacheGroup] | None:
    """Build topology-independent Kimi K3 DSpark scheduler groups.

    Target and causal draft attention layers require the same full-sequence
    block ownership. Putting them in one KVCacheGroup lets them share one
    scheduler block table while preserving a separate physical page per layer.
    Recurrent layers are split into the fewest balanced groups whose size does
    not exceed the attention group. This minimizes scheduler groups while
    keeping the recurrent groups balanced.

    Block and page sizes are resolved by the runtime and intentionally not
    fixed here: TP8 and TP16 produce different sizes but the same ownership
    relation. An unrecognized or incompatible signature falls back to vLLM's
    generic hybrid grouping.
    """
    target_attention = {
        name: lc
        for name, lc in layer_configs.items()
        if name.startswith(_KIMI_K3_TARGET_LAYER_PREFIX) and lc.manager_cls is FullAttentionManager
    }
    draft_attention = {
        name: lc
        for name, lc in layer_configs.items()
        if name.startswith(_KIMI_K3_DRAFT_LAYER_PREFIX) and lc.manager_cls is FullAttentionManager
    }
    mamba = {
        name: lc
        for name, lc in layer_configs.items()
        if name.startswith(_KIMI_K3_TARGET_LAYER_PREFIX) and isinstance(lc.spec, MambaSpec)
    }

    matched_layer_count = len(target_attention) + len(draft_attention) + len(mamba)
    if not target_attention or not draft_attention or not mamba or matched_layer_count != len(layer_configs):
        return None

    attention_specs = [lc.spec for lc in (*target_attention.values(), *draft_attention.values())]
    all_specs = [*attention_specs, *(lc.spec for lc in mamba.values())]
    # Only attention layers share a scheduler block table. Mamba keeps its
    # own groups and may use max_model_len as block_size when cache_mode=none.
    if (
        len({spec.block_size for spec in attention_specs}) != 1
        or len({spec.dcp_sharded for spec in attention_specs}) != 1
        or len({spec.page_size_bytes for spec in all_specs}) != 1
    ):
        return None

    first_mamba = next(iter(mamba.values()))
    if any(lc != first_mamba for lc in mamba.values()):
        return None

    # Insert target attention first so scheduler/worker metadata follows target order.
    mixed_attention = {**target_attention, **draft_attention}
    groups = make_kimi_cache_groups(
        mixed_attention,
        mamba,
        recurrent_group_size=len(mixed_attention),
    )
    if groups is None:
        return None

    logger.info(
        "Using Kimi K3 DSpark mixed KV grouping: %d target + %d draft attention layers, followed by Mamba groups %s",
        len(target_attention),
        len(draft_attention),
        [len(group.layer_names) for group in groups[1:]],
    )
    return groups


class KimiK3KVCacheConfigBuilder(AscendKVCacheConfigBuilder):
    """Share a full-history block table with compatible DSpark drafts."""

    def _get_model_kv_cache_groups(self, vllm_config, layer_configs):
        speculative = vllm_config.speculative_config
        if speculative is None or speculative.method != "dspark":
            return None
        return _get_kimi_k3_dspark_mixed_kv_cache_groups(layer_configs)
