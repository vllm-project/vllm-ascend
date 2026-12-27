# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared full-history and recurrent grouping for Kimi K3 and K3.1."""

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_groups_uniform_page_size,
    can_share_block_table,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, MambaSpec

from vllm_ascend.models.kimi_k3 import get_cache_reuse_policy

_KIMI_K3_TARGET_LAYER_PREFIX = "language_model.model.layers."
_KIMI_K3_DRAFT_LAYER_PREFIX = "model.layers."


def make_kimi_cache_groups(
    full: dict[str, KVCacheLayerConfig],
    recurrent: dict[str, KVCacheLayerConfig],
    recurrent_group_size: int,
) -> list[KVCacheGroup]:
    """K3 shares all attention slots. K3.1 can only overlay target MLA slots."""
    groups = [KVCacheGroup.from_layers(full)]
    names = list(recurrent)
    count = cdiv(len(names), recurrent_group_size)
    for i in range(count):
        groups.append(KVCacheGroup.from_layers({name: recurrent[name] for name in names[i::count]}))
    return groups


def group_kimi_layers(vllm_config, layer_configs):
    """Model hook: delegate ordinary layers to Core without re-entering the builder."""
    if vllm_config.model_config.hf_config.model_type == "kimi_k31":
        from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_groups

        return paired_sfa_cache_groups(vllm_config, layer_configs)
    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(layer_configs)
    if groups is not None:
        return groups
    return get_kv_cache_groups(vllm_config, layer_configs)


def _get_kimi_k3_dspark_mixed_kv_cache_groups(
    layers: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup] | None:
    """Keep target and causal draft on one block table, with balanced KDA groups."""
    target, draft, recurrent = {}, {}, {}
    for name, layer in layers.items():
        if name.startswith(_KIMI_K3_TARGET_LAYER_PREFIX):
            if isinstance(layer.spec, MambaSpec):
                recurrent[name] = layer
            elif layer.manager_cls is FullAttentionManager:
                target[name] = layer
            else:
                return None
        elif name.startswith(_KIMI_K3_DRAFT_LAYER_PREFIX) and layer.manager_cls is FullAttentionManager:
            draft[name] = layer
        else:
            return None
    if not target or not draft or not recurrent:
        return None
    full = {**target, **draft}
    if not can_share_block_table(full) or not can_share_block_table(recurrent):
        return None
    if len({layer.spec.page_size_bytes for layer in layers.values()}) != 1:
        return None
    first = next(iter(recurrent.values())).spec
    if any(layer.spec != first for layer in recurrent.values()):
        return None
    # Core interleaves uniform buckets for PP. Its group-size heuristic may
    # split full attention or make KDA wider than the target + draft region.
    # Normalize the input order and keep Core's result whenever it fits.
    groups = _get_kv_cache_groups_uniform_page_size(full | recurrent)
    if list(groups[0].layer_names) != list(full) or len(groups) != 1 + cdiv(len(recurrent), len(full)):
        groups = make_kimi_cache_groups(full, recurrent, len(full))
    logger.info(
        "Using Kimi K3 DSpark mixed KV grouping: %d target + %d draft attention layers, followed by Mamba groups %s",
        len(target),
        len(draft),
        [len(group.layer_names) for group in groups[1:]],
    )
    return groups


class KimiK3CacheMixin:
    get_ascend_cache_reuse_policy = staticmethod(get_cache_reuse_policy)

    supports_ascend_hisparse_grouping = True

    @classmethod
    def get_kv_cache_groups(cls, vllm_config, layer_configs):
        return group_kimi_layers(vllm_config, layer_configs)

    @staticmethod
    def get_ascend_kv_cache_config(config, groups, num_blocks):
        if config.model_config.hf_config.model_type != "kimi_k31":
            return None
        from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_config

        return paired_sfa_cache_config(config, groups, num_blocks)
