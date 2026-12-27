# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). The builder coordinates model and backend
policies with Core grouping, placement and pool accounting.
"""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, fields, replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    MLAAttentionSpec,
)

from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.attention.kv_cache_interface import (
    get_shared_backing_layers,
)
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
from vllm_ascend.hisparse.layout import get_hisparse_layout
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.utils import vllm_version_is


def _cache_model_cls(vllm_config: VllmConfig):
    """Resolve only models that Core already loads for model-owned grouping."""
    model = getattr(vllm_config, "model_config", None)
    if getattr(model, "supports_kv_cache_grouping", False) is not True:
        return None
    model_cls, _ = model.registry.resolve_model_cls(model.architectures, model)
    return model_cls


@dataclass
class _DSparkKVCacheGroup(KVCacheGroup):
    # Keep global ownership when Core projects the group onto a PP rank.
    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: bool = field(default=False, compare=False)
    backing_layers: dict[str, str] = field(default_factory=dict, compare=False)


def _get_shared_backing_groups(
    config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup] | None:
    """Ask the cache adapter for the layout before hybrid grouping unifies the windows."""
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != "dspark":
        return None
    for spec_type in dict.fromkeys(type(layer.spec) for layer in layer_configs.values()):
        plan = getattr(spec_type, "get_shared_backing_groups", None)
        if plan is None or (result := plan(config, layer_configs)) is None:
            continue
        groups, backing = result
        annotated = _annotate_dspark_groups(groups, layer_configs)
        annotated[1].backing_layers = backing
        return annotated
    return None


class AscendKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Build Ascend cache layouts with vLLM's cross-worker planning flow."""

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheLayerConfig],
        *,
        resolve_dcp_interleave: bool = True,
    ) -> list[KVCacheGroup]:
        """Group layers, preferring the Ascend layout when one applies.

        Keep the native manager policy through grouping and PP projection.
        """
        shared_groups = _get_shared_backing_groups(vllm_config, kv_cache_spec)
        if shared_groups is not None:
            groups = shared_groups
        else:
            groups = self._get_native_groups(vllm_config, kv_cache_spec)
            speculative = getattr(vllm_config, "speculative_config", None)
            if speculative is not None and speculative.method == "dspark":
                groups = _annotate_dspark_groups(groups, kv_cache_spec)

        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_native_groups(self, vllm_config, configs):
        if is_hisparse_enabled(vllm_config):
            layout = get_hisparse_layout(tuple(config.spec for config in configs.values()))
            hisparse_groups = layout.make_groups(vllm_config, configs, builder=self)
            return _apply_hisparse_ascendstore_admission(vllm_config, hisparse_groups)
        # Core dispatches SupportsKVCacheGrouping on the registered target model.
        return super().get_kv_cache_groups(vllm_config, configs)

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks) -> KVCacheConfig:
        host_pool_plan: AbstractContextManager[None] = nullcontext()
        hisparse_enabled = is_hisparse_enabled(vllm_config)
        model_cls = _cache_model_cls(vllm_config)
        if hisparse_enabled:
            place = getattr(model_cls, "place_ascend_hisparse_cache", None)
            if place is not None:
                config = place(vllm_config, kv_cache_groups, num_blocks, super().get_kv_cache_config_from_groups)
                if config is not None:
                    return config
            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            host_pool_plan = plan_shared_host_pool(vllm_config.kv_transfer_config)
        with host_pool_plan:
            if get_shared_backing_layers(kv_cache_groups):
                # Only materialize the target. The draft aliases its first BF16 descriptor.
                target, draft = kv_cache_groups
                config = super().get_kv_cache_config_from_groups(vllm_config, [target], num_blocks)
                config.kv_cache_groups = kv_cache_groups
                config.kv_cache_tensors.append(replace(config.kv_cache_tensors[0], layers=draft.layer_names))
                return _attach_transfer_and_speculation_metadata(vllm_config, config)
            if hisparse_enabled:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
                return _attach_transfer_and_speculation_metadata(vllm_config, config)
            # Re-evaluate the projected groups on every PP stage.
            place = getattr(model_cls, "get_ascend_kv_cache_config", None)
            config = place(vllm_config, kv_cache_groups, num_blocks) if place is not None else None
            if config is None and (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
                config = self._place_native_replicated_draft_pools(vllm_config, kv_cache_groups, pools, num_blocks)
            if config is None:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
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
        # The 310P runner allocates private buffers unless it can share uniform
        # Mamba slots. Standard MRv2 runners materialize Core's shared backing.
        if len(kv_cache_groups) > 1 and not get_current_hardware_profile().supports(
            HardwareCapability.STANDARD_WORKER_PATCHES
        ):
            from vllm_ascend._310p.kv_cache_sharing import get_310p_private_pool_bytes_per_block

            private_bytes = get_310p_private_pool_bytes_per_block(vllm_config, kv_cache_groups)
            if private_bytes is not None:
                return private_bytes
        # An adapter can account for allocations outside Core's shared pool.
        hooks = {
            hook
            for group in kv_cache_groups
            for spec in group.kv_cache_specs.values()
            if (hook := getattr(type(spec), "get_ascend_pool_bytes_per_block", None)) is not None
        }
        if len(hooks) > 1:
            raise ValueError("Conflicting KV cache pool accounting hooks.")
        if hooks:
            (account,) = hooks
            return account(vllm_config, kv_cache_groups)
        # Core probes one block for ordinary single-backing placements.
        return None


def _apply_hisparse_ascendstore_admission(vllm_config, groups):
    if vllm_config.attention_config.hisparse_config is None:
        return groups
    transfer_config = vllm_config.kv_transfer_config
    if transfer_config is None or not transfer_config.has_connector("AscendStoreConnector"):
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
            and (not isinstance(group, _DSparkKVCacheGroup) or group.draft_prefix_only)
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
