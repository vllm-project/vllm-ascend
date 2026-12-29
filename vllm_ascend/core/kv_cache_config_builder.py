# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). The builder coordinates model and backend
policies with Core grouping, placement and pool accounting.
"""

from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
)

from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.core import kv_cache_accounting
from vllm_ascend.core.kv_cache_protocols import HiSparsePlacement, ModelPlacement
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner
from vllm_ascend.hisparse.layout import apply_hisparse_ascendstore_admission, get_hisparse_layout
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.models.common import draft_cache
from vllm_ascend.models.common.kv_cache import resolve_cache_model_cls


def _select_layout_policy(layers: Iterable[KVCacheLayerConfig]):
    """Select one policy for the whole plan, even if only some layers opt in."""
    policies = {
        policy
        for layer_type in set(map(type, layers))
        if (policy := getattr(layer_type, "ascend_layout_policy", None)) is not None
    }
    if len(policies) > 1:
        raise ValueError("Conflicting Ascend KV cache layout policies")
    return next(iter(policies), None)


def _group_layout_policy(groups: list[KVCacheGroup]):
    # The first group carries the selected policy through rank projection.
    return getattr(type(groups[0]), "ascend_layout_policy", None) if groups else None


class AscendKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Build Ascend cache layouts with vLLM's cross-worker planning flow.

    See resolve_cache_model_cls for the model grouping and placement contract.
    """

    def filter_kv_cache_layouts(self, vllm_config, candidates, layer_configs):
        policy = _select_layout_policy(layer_configs)
        select_layers = getattr(policy, "select_layout_layers", None)
        if select_layers is not None:
            layer_configs = select_layers(vllm_config, layer_configs)
        return super().filter_kv_cache_layouts(vllm_config, candidates, layer_configs)

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        """Group layers, preferring the Ascend layout when one applies.

        Keep the native manager policy through grouping and PP projection.
        """
        shared_groups = draft_cache.get_shared_backing_groups(vllm_config, layer_configs)
        if shared_groups is not None:
            groups = shared_groups
        else:
            groups = self._get_native_groups(vllm_config, layer_configs)
            groups = draft_cache.annotate_draft_groups(vllm_config, groups, layer_configs)

        adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_native_groups(self, vllm_config, configs):
        if is_hisparse_enabled(vllm_config):
            layout = get_hisparse_layout(tuple(config.spec for config in configs.values()), configs)
            hisparse_groups = layout.make_groups(vllm_config, configs, builder=self)
            return apply_hisparse_ascendstore_admission(vllm_config, hisparse_groups)
        policy = _select_layout_policy(configs.values())
        if policy is not None:
            return policy.group_layers(vllm_config, configs)
        # Core dispatches SupportsKVCacheGrouping on the registered target model.
        return super().get_kv_cache_groups(vllm_config, configs)

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks) -> KVCacheConfig:
        """Place only the current PP stage's groups.

        A successful HiSparse hook owns placement. On decline, HiSparse uses
        shared backing or Core under the host pool context, never ordinary
        model placement. Otherwise try shared backing, model placement,
        replicated draft pools, then Core. None means decline at each step.
        """
        host_pool_plan: AbstractContextManager[None] = nullcontext()
        hisparse_enabled = is_hisparse_enabled(vllm_config)
        model_cls = resolve_cache_model_cls(vllm_config)
        if hisparse_enabled:
            sparse_place: HiSparsePlacement | None = getattr(model_cls, "place_ascend_hisparse_cache", None)
            if sparse_place is not None:
                config = sparse_place(vllm_config, kv_cache_groups, num_blocks, super().get_kv_cache_config_from_groups)
                if config is not None:
                    # Model-owned HiSparse placement bypasses host pooling and layerwise reuse.
                    return _attach_transfer_and_speculation_metadata(vllm_config, config)
            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            host_pool_plan = plan_shared_host_pool(vllm_config.kv_transfer_config)
        build_pool = super().get_kv_cache_config_from_groups
        with host_pool_plan:
            policy = _group_layout_policy(kv_cache_groups)
            if policy is not None:
                config = policy.materialize(vllm_config, kv_cache_groups, num_blocks)
                return _finalize_pool_placement(vllm_config, config)
            config = draft_cache.place_shared_backing(vllm_config, kv_cache_groups, num_blocks, build_pool)
            if config is None and not hisparse_enabled:
                # Re-evaluate the projected groups on every PP stage.
                place: ModelPlacement | None = getattr(model_cls, "get_ascend_kv_cache_config", None)
                if place is not None:
                    config = place(vllm_config, kv_cache_groups, num_blocks)
                if config is None:
                    config = draft_cache.place_replicated_draft_pools(
                        vllm_config, kv_cache_groups, num_blocks, build_pool
                    )
            if config is None:
                config = build_pool(vllm_config, kv_cache_groups, num_blocks)
            return _finalize_pool_placement(vllm_config, config)

    def _get_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
    ) -> int | None:
        # Reuse changes the physical backing before hardware or spec accounting.
        reuse_bytes = cache_planner.layerwise_bytes_per_block(
            self.get_kv_cache_config_from_groups, vllm_config, kv_cache_groups
        )
        if reuse_bytes is not None:
            return reuse_bytes
        return kv_cache_accounting.device_pool_bytes_per_block(vllm_config, kv_cache_groups)


def _attach_transfer_and_speculation_metadata(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
) -> KVCacheConfig:
    """Declare scheduler metadata on every placement path.

    Core either copies the worker config or builds a separate scheduler
    config. In the latter case patch_kv_cache_planning forwards the named
    fields after placement, including any layerwise reuse budget.
    """
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    kv_cache_config.kv_transfer_config = kv_transfer_config
    # Declare names so the scheduler reads the final transfer config after reuse planning.
    kv_cache_config.scheduler_metadata_fields = ("kv_transfer_config",)
    draft_cache.attach_draft_metadata(vllm_config, kv_cache_config)
    return kv_cache_config


def _finalize_pool_placement(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    """Account for layerwise reuse only on pool-managed placement paths."""
    _attach_transfer_and_speculation_metadata(vllm_config, kv_cache_config)
    return cache_planner.apply_layerwise_budget(vllm_config, kv_cache_config)
