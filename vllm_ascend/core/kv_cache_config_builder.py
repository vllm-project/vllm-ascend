# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). Ascend-specific grouping,
pool accounting, and materialization live here, so the planning module itself
no longer needs a monkey patch for these decisions.
"""

from contextlib import AbstractContextManager, nullcontext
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

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_cache_reuse_policy,
    get_layerwise_offload_config,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.hisparse.c8 import restore_c8_indexer_pages
from vllm_ascend.hisparse.dspark import select_hisparse_groups_for_dspark
from vllm_ascend.hisparse.layout import get_hybrid_sfa_hisparse_groups
from vllm_ascend.models.deepseek_v4.cache_config import (
    _get_kv_cache_groups_uniform_groups,
    deepseek_v4_pool_bytes_per_block,
    group_and_unify_kv_cache_specs,
    is_deepseek_v4_groups,
    place_deepseek_v4_cache,
)
from vllm_ascend.models.deepseek_v41.cache_config import (
    get_deepseek_v41_pool_bytes_per_block,
    group_layer_configs,
    is_deepseek_v41_cache,
    place_deepseek_v41_cache,
)
from vllm_ascend.models.glm5next.cache_config import (
    _get_glm5_next_cache_layout,
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
    get_glm5_next_pool_bytes_per_block,
)
from vllm_ascend.models.glm5next.kv_cache import is_glm5_next_cache_spec
from vllm_ascend.models.hy_v4_flash.config import get_hy4_kv_cache_bytes_per_block
from vllm_ascend.models.kimi_k3.cache_config import (
    _get_kimi_k3_dspark_mixed_kv_cache_groups,
)
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_pool_bytes,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_kv_cache_groups,
    get_qwen4_exp_pool_bytes_per_block,
    is_qsa_hisparse_enabled,
)
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
    is_step5_groups,
    is_step5_kv_cache_spec,
)
from vllm_ascend.platform import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache
from vllm_ascend.utils import vllm_version_is


@dataclass(slots=True)
class _DSparkKVCacheGroup(KVCacheGroup):
    # Keep global ownership when Core projects the group onto a PP rank.
    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: bool = field(default=False, compare=False)
    draft_layers: frozenset[str] = field(default_factory=frozenset, compare=False)


def _is_hisparse_enabled(vllm_config: VllmConfig) -> bool:
    return vllm_config.attention_config.hisparse_config is not None


class AscendKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Build Ascend cache layouts with vLLM's cross-worker planning flow."""

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
        *,
        resolve_dcp_interleave: bool = True,
    ) -> list[KVCacheGroup]:
        """Group layers, preferring the Ascend layout when one applies.

        Precedence: HiSparse, DSV4.1, Step5, Kimi-K3.1, GLM-Next,
        DSV4 mixed-page-size shared slots, Kimi-K3 DSpark mixed grouping,
        Qwen4-Exp QSA, then vLLM's generic grouping.
        """
        groups = self._get_native_groups(vllm_config, layer_configs)
        speculative = vllm_config.speculative_config
        if speculative is not None and speculative.method == "dspark":
            groups = _annotate_dspark_groups(groups, layer_configs)

        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_native_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        if _is_hisparse_enabled(vllm_config):
            hisparse_groups = get_hybrid_sfa_hisparse_groups(vllm_config, layer_configs)
            if hisparse_groups is None:
                hisparse_groups = restore_c8_indexer_pages(
                    super().get_kv_cache_groups(vllm_config, layer_configs), layer_configs
                )
                speculative = vllm_config.speculative_config
                if speculative is not None and speculative.method == "dspark":
                    hisparse_groups = select_hisparse_groups_for_dspark(
                        vllm_config, layer_configs, hisparse_groups, builder=self
                    )
            return _apply_hisparse_ascendstore_admission(vllm_config, hisparse_groups)
        if is_deepseek_v41_cache(layer_configs):
            return group_layer_configs(layer_configs)
        if is_step5_kv_cache_spec(layer_configs):
            groups = get_step5_kv_cache_groups(vllm_config, layer_configs, super().get_kv_cache_groups)
        elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
            groups = paired_sfa_cache_groups(vllm_config, layer_configs)
        elif any(is_glm5_next_cache_spec(lc.spec) for lc in layer_configs.values()):
            groups = get_glm5_next_kv_cache_groups(vllm_config, layer_configs)
        else:
            mixed_configs = group_and_unify_kv_cache_specs(layer_configs)
            if mixed_configs is not None and len(mixed_configs) >= 2:
                groups = _get_kv_cache_groups_uniform_groups(mixed_configs)
            else:
                groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(layer_configs)
                if groups is None:
                    groups = get_qwen4_exp_kv_cache_groups(vllm_config, layer_configs, super().get_kv_cache_groups)
        if groups is None:
            return super().get_kv_cache_groups(vllm_config, layer_configs)
        return groups

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        if is_qsa_hisparse_enabled(vllm_config):
            # Core places the Host, device and dense MTP groups together.
            return super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
        host_pool_plan: AbstractContextManager[None] = nullcontext()
        hisparse_enabled = _is_hisparse_enabled(vllm_config)
        if hisparse_enabled:
            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            host_pool_plan = plan_shared_host_pool(vllm_config.kv_transfer_config)
        with host_pool_plan:
            if hisparse_enabled:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
                return _attach_transfer_and_speculation_metadata(vllm_config, config)
            config: KVCacheConfig | None = None
            if not kv_cache_groups:
                config = None
            elif is_deepseek_v41_cache(kv_cache_groups):
                config = place_deepseek_v41_cache(vllm_config, kv_cache_groups, num_blocks)
            elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
                config = paired_sfa_cache_config(vllm_config, kv_cache_groups, num_blocks)
            elif _get_glm5_next_cache_layout(kv_cache_groups) is not None:
                config = get_glm5_next_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
            elif is_step5_groups(kv_cache_groups):
                config = get_step5_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            elif (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
                config = self._place_native_replicated_draft_pools(vllm_config, kv_cache_groups, pools, num_blocks)
            elif tq_cache.uses_turboquant_groups(kv_cache_groups) or is_deepseek_v4_groups(kv_cache_groups):
                config = place_deepseek_v4_cache(vllm_config, kv_cache_groups, num_blocks)
            else:
                config = get_qwen4_exp_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
            if config is None:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            config.kv_cache_groups = kv_cache_groups
            return _attach_transfer_and_speculation_metadata(vllm_config, config)

    def _place_native_replicated_draft_pools(
        self,
        vllm_config: VllmConfig,
        groups: list[KVCacheGroup],
        pools: list[list[KVCacheGroup]],
        num_blocks: int,
    ) -> KVCacheConfig:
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
        extra_config = get_layerwise_offload_config(vllm_config.kv_transfer_config)
        if extra_config is not None and kv_cache_groups and get_cache_reuse_policy(vllm_config) is not None:
            probe = self.get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks=1)
            backing_bytes = get_layerwise_reuse_backing_bytes(probe)
            if backing_bytes is not None:
                return backing_bytes
        return self._get_native_pool_bytes_per_block(vllm_config, kv_cache_groups)

    def _get_native_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
    ) -> int | None:
        """Return the pool cost used to build the native descriptors."""
        if not kv_cache_groups:
            return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
        if vllm_config.model_config.hf_config.model_type == "kimi_k31":
            return paired_sfa_pool_bytes(kv_cache_groups)
        if is_step5_groups(kv_cache_groups):
            return get_step5_pool_bytes_per_block(kv_cache_groups)
        if (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
            return sum(_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools)
        if is_deepseek_v41_cache(kv_cache_groups):
            return get_deepseek_v41_pool_bytes_per_block(kv_cache_groups)
        if _get_glm5_next_cache_layout(kv_cache_groups) is not None:
            return get_glm5_next_pool_bytes_per_block(kv_cache_groups)
        qwen_bytes = get_qwen4_exp_pool_bytes_per_block(kv_cache_groups)
        if qwen_bytes is not None:
            return qwen_bytes
        if tq_cache.uses_turboquant_groups(kv_cache_groups):
            return tq_cache.pool_bytes_per_block(kv_cache_groups)
        if is_deepseek_v4_groups(kv_cache_groups):
            return deepseek_v4_pool_bytes_per_block(kv_cache_groups)
        hy4_bytes = get_hy4_kv_cache_bytes_per_block(vllm_config, kv_cache_groups)
        if hy4_bytes is not None:
            return hy4_bytes
        return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)


def _apply_hisparse_ascendstore_admission(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
) -> list[KVCacheGroup]:
    if not _is_hisparse_enabled(vllm_config):
        return groups
    transfer_config = vllm_config.kv_transfer_config
    if transfer_config is None or not transfer_config.has_connector("AscendStoreConnector"):
        return groups

    if vllm_version_is("0.35.0"):
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
    else:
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


def _annotate_dspark_groups(
    groups: list[KVCacheGroup],
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import resident_mla_context_group_ids

    resident_groups = set(resident_mla_context_group_ids(groups))
    annotated: list[KVCacheGroup] = []
    for i, group in enumerate(groups):
        draft_layers = frozenset(name for name in group.layer_names if layer_configs[name].is_draft)
        annotated.append(
            _DSparkKVCacheGroup(
                **{f.name: getattr(group, f.name) for f in fields(KVCacheGroup)},
                draft_prefix_only=bool(group.layer_names) and len(draft_layers) == len(group.layer_names),
                resident_context=i in resident_groups,
                draft_layers=draft_layers,
            )
        )
    return annotated


def _get_native_replicated_draft_pools(groups: list[KVCacheGroup]) -> list[list[KVCacheGroup]] | None:
    """Reserve a disjoint backing region for each replicated dense draft group."""
    if not any(issubclass(group.manager_cls, MambaManager) for group in groups):
        return None
    target_groups = []
    draft_pools = []
    for group in groups:
        if (
            not group.dcp_sharded
            and issubclass(group.manager_cls, FullAttentionManager)
            and all(not isinstance(spec, MLAAttentionSpec) for spec in group.distinct_specs)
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
    """Attach transfer, DSpark, and layerwise-reuse metadata onto ``KVCacheConfig``.

    ``KVCacheConfig`` has no native fields for transfer configuration,
    DSpark group ownership, or layerwise-reuse backing bytes. Scheduler and
    worker hooks read these attributes back from the materialized config
    object (they survive ``copy.deepcopy`` during scheduler config generation).
    """
    kv_transfer_config = vllm_config.kv_transfer_config
    kv_cache_config.kv_transfer_config = kv_transfer_config
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and speculative_config.method == "dspark":
        groups = kv_cache_config.kv_cache_groups
        kv_cache_config.dspark_context_group_ids = tuple(i for i, group in enumerate(groups) if group.resident_context)
        kv_cache_config.dspark_draft_only_group_ids = tuple(
            i for i, group in enumerate(groups) if group.draft_prefix_only
        )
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
