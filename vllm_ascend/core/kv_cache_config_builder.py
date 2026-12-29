# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). Ascend-specific grouping,
pool accounting, and materialization live here, so the planning module itself
no longer needs a monkey patch for these decisions.
"""

from dataclasses import dataclass, field, fields, replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block as _upstream_pool_bytes_per_block,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    MLAAttentionSpec,
)

from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_cache_reuse_policy,
    get_layerwise_offload_config,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.hisparse.utils import is_hisparse_enabled


@dataclass
class _DSparkKVCacheGroup(KVCacheGroup):
    # Keep global ownership when Core projects the group onto a PP rank.
    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: bool = field(default=False, compare=False)
    backing_layers: dict[str, str] = field(default_factory=dict, compare=False)


# TODO: Remove the per-layer fallback once these workers allocate one
# shared backing across groups (vLLM RFC #42449).
_PER_LAYER_MULTI_GROUP_MODEL_TYPES = (
    "cohere_asr",
    # Exercised by tests/e2e/models/configs/gemma-3-4b-it.yaml.
    "gemma3_text",
    "minimax_m3",
    "minimax_m3_text",
    "minimax_m3_vl_text",
    "muse_glimmer",
    "muse_glimmer_text",
    # Still exercised by PR E2E tests/e2e/pull_request/one_card/test_vlm.py.
    "whisper",
)


class AscendKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Apply Ascend planning invariants around model-specific layout hooks.

    Model builders override the protected hooks below so they inherit the
    platform's grouping patches, metadata forwarding and memory accounting.
    A hook returning None delegates to the default placement or grouping.
    """

    def _select_layout_layers(self, vllm_config, layer_configs):
        return layer_configs

    def _get_model_kv_cache_groups(
        self, vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
    ) -> list[KVCacheGroup] | None:
        return None

    def _build_model_kv_cache_config(
        self, vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup], num_blocks: int
    ) -> KVCacheConfig | None:
        return None

    def _get_model_pool_bytes_per_block(
        self, vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
    ) -> int | None:
        return None

    def _should_attach_hisparse_metadata(self, vllm_config: VllmConfig) -> bool:
        return True

    def filter_kv_cache_layouts(self, vllm_config, candidates, layer_configs):
        layer_configs = self._select_layout_layers(vllm_config, layer_configs)
        return super().filter_kv_cache_layouts(vllm_config, candidates, layer_configs)

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheLayerConfig],
        *,
        resolve_dcp_interleave: bool = True,
    ) -> list[KVCacheGroup]:
        """Let HiSparse own grouping when enabled, then apply platform policies."""
        groups: list[KVCacheGroup] | None
        if is_hisparse_enabled(vllm_config):
            # HiSparse layouts use layer types defined alongside model builders.
            from vllm_ascend.hisparse.layout import get_hisparse_layout

            layout = get_hisparse_layout(tuple(layer.spec for layer in kv_cache_spec.values()), kv_cache_spec)
            groups = layout.make_groups(vllm_config, kv_cache_spec, builder=self)
            groups = _apply_hisparse_ascendstore_admission(vllm_config, groups)
        else:
            groups = self._get_model_kv_cache_groups(vllm_config, kv_cache_spec)
            if groups is None:
                groups = super().get_kv_cache_groups(vllm_config, kv_cache_spec)

        speculative = getattr(vllm_config, "speculative_config", None)
        if speculative is not None and speculative.method == "dspark":
            groups = _annotate_dspark_groups(groups, kv_cache_spec)
        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def get_kv_cache_config_from_groups(
        self, vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup], num_blocks: int
    ) -> KVCacheConfig:
        """Place Core's block count and forward the scheduler's metadata."""
        config: KVCacheConfig | None
        if is_hisparse_enabled(vllm_config):
            if not self._should_attach_hisparse_metadata(vllm_config):
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
                config.scheduler_metadata_fields = ()
                return config

            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            # Core orders Host groups first. Preserve its order for the scheduler.
            with plan_shared_host_pool(vllm_config.kv_transfer_config):
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
                return _attach_transfer_and_speculation_metadata(vllm_config, config)

        config = self._build_model_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
        if config is None:
            pools = _get_native_replicated_draft_pools(kv_cache_groups)
            if pools is not None:
                config = self._place_native_replicated_draft_pools(vllm_config, kv_cache_groups, pools, num_blocks)
            else:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
        config.kv_cache_groups = kv_cache_groups
        return _attach_transfer_and_speculation_metadata(vllm_config, config)

    def _place_native_replicated_draft_pools(self, vllm_config, groups, pools, num_blocks):
        build_pool = super().get_kv_cache_config_from_groups
        configs = [build_pool(vllm_config, pool, num_blocks) for pool in pools]
        assert all(config.num_blocks == num_blocks for config in configs)
        pool_sizes = [max(tensor.size for tensor in config.kv_cache_tensors) for config in configs]
        size = sum(pool_sizes)
        tensors: list[KVCacheTensor] = []
        offset = 0
        for config, pool_size in zip(configs, pool_sizes):
            tensors.extend(
                replace(tensor, size=size, offset=offset + tensor.offset) for tensor in config.kv_cache_tensors
            )
            offset += pool_size
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=groups,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )

    def _get_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
    ) -> int | None:
        """Return the device memory cost per global block ID."""
        extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
        if extra_config is not None and kv_cache_groups and get_cache_reuse_policy(vllm_config) is not None:
            probe = self.get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks=1)
            backing_bytes = get_layerwise_reuse_backing_bytes(probe)
            if backing_bytes is not None:
                return backing_bytes
        if is_hisparse_enabled(vllm_config):
            return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
        model_bytes = self._get_model_pool_bytes_per_block(vllm_config, kv_cache_groups)
        if model_bytes is not None:
            return model_bytes

        if (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
            return sum(_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools)
        device_groups = [group for group in kv_cache_groups if not group.host_resident]
        if len(device_groups) > 1:
            needs_per_layer_sum = False
            if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
                from vllm_ascend._310p.kv_cache_sharing import get_310p_shared_cache_slots

                layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
                needs_per_layer_sum = not get_310p_shared_cache_slots(device_groups, layout)
            else:
                model_type = vllm_config.model_config.hf_text_config.model_type
                if model_type in _PER_LAYER_MULTI_GROUP_MODEL_TYPES:
                    needs_per_layer_sum = True
                elif model_type == "gemma4_text":
                    from vllm_ascend.worker.v2.attn_utils import can_share_full_and_sliding_kv_cache

                    per_layer_specs = [spec for group in device_groups for spec in group.kv_cache_specs.values()]
                    needs_per_layer_sum = not can_share_full_and_sliding_kv_cache(vllm_config, per_layer_specs)
            if needs_per_layer_sum:
                return sum(spec.page_size_bytes for group in device_groups for spec in group.kv_cache_specs.values())
        return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)


def _apply_hisparse_ascendstore_admission(vllm_config, groups):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import uses_hisparse_store_views

    if not uses_hisparse_store_views(vllm_config.kv_transfer_config):
        return groups

    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
        AscendStoreHiSparseResidentSpec,
    )

    for i, group in enumerate(groups):
        if group.manager_cls is HiSparseDeviceManager:
            resident_specs = {
                name: AscendStoreHiSparseResidentSpec(
                    **{field.name: getattr(spec, field.name) for field in fields(spec) if field.init}
                )
                for name, spec in group.kv_cache_specs.items()
            }
            groups[i] = replace(
                group,
                kv_cache_specs=resident_specs,
                manager_config=AscendStoreHiSparseResidentManager.config(),
            )
    return groups


def _annotate_dspark_groups(groups, layer_configs):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import resident_mla_context_group_ids

    resident_groups = set(resident_mla_context_group_ids(groups))
    return [
        _DSparkKVCacheGroup(
            **{f.name: getattr(group, f.name) for f in fields(KVCacheGroup)},
            draft_prefix_only=all(layer_configs[name].is_draft for name in group.layer_names),
            resident_context=i in resident_groups,
            backing_layers=getattr(group, "backing_layers", {}),
        )
        for i, group in enumerate(groups)
    ]


def _get_native_replicated_draft_pools(groups):
    """Reserve a disjoint backing region for each replicated dense draft group."""
    if not any(issubclass(group.manager_cls, MambaManager) for group in groups):
        return None
    target_groups = []
    draft_pools = []
    for group in groups:
        if (
            not group.dcp_sharded
            and issubclass(group.manager_cls, FullAttentionManager)
            and all(not isinstance(spec, MLAAttentionSpec) for spec in group.kv_cache_specs.values())
            and group.layer_names
        ):
            draft_pools.append([group])
        else:
            target_groups.append(group)
    if draft_pools and any(group.layer_names for group in target_groups):
        return [target_groups, *draft_pools]
    return None


def _attach_transfer_and_speculation_metadata(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
) -> KVCacheConfig:
    """Keep transfer and speculation metadata on every materialization path.

    Attach ``kv_transfer_config`` onto the built config: ``KVCacheConfig`` has
    no native field, and the PD prefill-producer role read back by the kv-cache
    coordinator (see ``patch_kv_cache_coordinator.py``) must ride on the config
    object - the coordinator factory receives ``KVCacheConfig`` but not
    ``VllmConfig``. Release copies the worker config. Main builds
    the scheduler config separately, so patch_kv_cache_owner_map forwards
    the declared fields after planning. The hybrid cache coordinator treats a config
    without the role as standalone and would skip the EAGLE replay block drop
    used for external cache loads, so the upstream default materializer's
    result carries it too.
    """
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    kv_cache_config.kv_transfer_config = kv_transfer_config
    # Declare names so the scheduler reads the final transfer config after reuse planning.
    kv_cache_config.scheduler_metadata_fields = ("kv_transfer_config",)
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None and speculative_config.method == "dspark":
        groups = kv_cache_config.kv_cache_groups
        kv_cache_config.dspark_context_group_ids = tuple(i for i, group in enumerate(groups) if group.resident_context)
        kv_cache_config.dspark_draft_only_group_ids = tuple(
            i for i, group in enumerate(groups) if group.draft_prefix_only
        )
        kv_cache_config.scheduler_metadata_fields += ("dspark_context_group_ids", "dspark_draft_only_group_ids")
    reuse_layout = plan_layerwise_cache_reuse(kv_cache_config, vllm_config)
    if reuse_layout is not None:
        assert kv_transfer_config is not None
        # Core budgets these bytes and the scheduler uses the value to detect reuse.
        kv_cache_config.kv_transfer_config = replace(
            kv_transfer_config,
            kv_connector_extra_config={
                **kv_transfer_config.kv_connector_extra_config,
                LAYERWISE_REUSE_BACKING_BYTES: reuse_layout.kv_cache_tensors[0].size,
            },
        )
    return kv_cache_config
