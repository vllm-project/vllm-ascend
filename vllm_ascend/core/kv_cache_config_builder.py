# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). Ascend-specific grouping,
pool accounting, and materialization live here, so the planning module itself
no longer needs a monkey patch for these decisions.
"""

from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, fields, replace
from typing import cast

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, can_share_block_table
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block as _upstream_pool_bytes_per_block,
)
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups as _upstream_get_kv_cache_config_from_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    legacy_group_view,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendSFAIndexerCacheSpec,
    KVCacheBackingLayout,
    get_shared_backing_layers,
    may_override_num_blocks,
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
from vllm_ascend.models.deepseek_v4.cache_config import (
    _get_kv_cache_groups_uniform_groups,
    get_deepseek_v4_cache_layout,
    materialize_deepseek_v4_tensors,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    group_and_unify_kv_cache_specs as group_and_unify_kv_cache_specs,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    is_deepseek_v4_groups as _is_deepseek_v4_groups,
)
from vllm_ascend.models.deepseek_v41.cache_config import (
    get_deepseek_v41_kv_cache_config,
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
    is_qwen4_exp_kv_cache_groups,
)
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
    is_step5_groups,
    is_step5_kv_cache_spec,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache


@dataclass
class _DSparkKVCacheGroup(KVCacheGroup):
    # Keep global ownership when Core projects the group onto a PP rank.
    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: bool = field(default=False, compare=False)
    backing_layers: dict[str, str] = field(default_factory=dict, compare=False)


def _select_layout_policy(configs: dict[str, KVCacheLayerConfig]):
    """Select one policy for the whole plan, even if only some layers opt in."""
    policies = {
        policy
        for layer_type in set(map(type, configs.values()))
        if (policy := getattr(layer_type, "ascend_layout_policy", None)) is not None
    }
    if len(policies) > 1:
        raise ValueError("Conflicting Ascend KV cache layout policies")
    return next(iter(policies), None)


def _group_layout_policy(groups: list[KVCacheGroup]):
    # The first group carries the selected policy through rank projection.
    return getattr(type(groups[0]), "ascend_layout_policy", None) if groups else None


def _get_shared_backing_groups(
    config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup] | None:
    """Ask the cache adapter for the layout before hybrid grouping unifies the windows."""
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != "dspark":
        return None
    specs = {name: layer.spec for name, layer in layer_configs.items()}
    for spec_type in dict.fromkeys(map(type, specs.values())):
        get_layout = getattr(spec_type, "get_backing_layout", None)
        if get_layout is not None and (layout := get_layout(specs)) is not None:
            return _plan_shared_backing(config, layer_configs, specs, layout)
    return None


def _plan_shared_backing(
    config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    specs: dict[str, KVCacheSpec],
    layout: KVCacheBackingLayout,
) -> list[KVCacheGroup] | None:
    """Validate physical compatibility and preserve independent target and draft tables."""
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
    windows = {name: s for name, s in aligned.items() if isinstance(s, SlidingWindowSpec)}
    if not windows or windows.keys() != backing.keys():
        return None

    owners = {}
    for name in backing.values():
        owner = aligned.get(name)
        if not isinstance(owner, FullAttentionSpec) or layer_configs[name].is_draft or name in owners:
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
    logger.info_once(
        "DSpark shares %d draft layers with target pages (window=%d, block=%d).",
        len(windows),
        draft.sliding_window,
        span,
    )
    groups = _annotate_dspark_groups(
        [KVCacheGroup.from_layers(target_layers), KVCacheGroup.from_layers(draft_layers)], layer_configs
    )
    groups[1].backing_layers = backing
    return groups


# Supported multi-group models that still allocate separate per-layer KV buffers
# instead of sharing one backing pool across groups.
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
    """Build Ascend cache layouts with vLLM's cross-worker planning flow."""

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheLayerConfig],
        *,
        resolve_dcp_interleave: bool = True,
    ) -> list[KVCacheGroup]:
        """Group layers, preferring the Ascend layout when one applies.

        Precedence: Kimi-K3.1, GLM-Next, Qwen4-Exp MTP, then DSV4.1 /
        mixed-page-size shared slots, then the Kimi-K3 DSpark mixed grouping,
        then vLLM's generic grouping.
        """
        shared_groups = _get_shared_backing_groups(vllm_config, kv_cache_spec)
        if shared_groups is not None:
            groups = shared_groups
        else:
            groups = self._get_native_groups(vllm_config, kv_cache_spec)
            speculative = getattr(vllm_config, "speculative_config", None)
            if speculative is not None and speculative.method == "dspark":
                groups = _annotate_dspark_groups(groups, kv_cache_spec)

        # An MXFP8 target and a dense DFlash draft can share the same
        # manager and page size but require disjoint native kernel block sizes.
        # Preserve the planned layouts and split only the affected full groups.
        if (
            getattr(vllm_config.speculative_config, "method", None) == "dflash"
            and not any(getattr(group, "split_window", False) for group in groups)
            and vllm_config.cache_config.cache_dtype == "mxfp8"
        ):
            import torch

            separate = []
            for group in groups:
                specs = group.kv_cache_specs
                if issubclass(group.manager_cls, FullAttentionManager):
                    dense = {
                        name: spec
                        for name, spec in specs.items()
                        if kv_cache_spec[name].is_draft and spec.dtype != torch.float8_e4m3fn
                    }
                    rest = {name: spec for name, spec in specs.items() if name not in dense}
                    if dense and any(spec.dtype == torch.float8_e4m3fn for spec in rest.values()):
                        logger.info(
                            "Separating %d dense draft layers from %d MXFP8 group layers", len(dense), len(rest)
                        )
                        separate.extend(replace(group, kv_cache_specs=bucket) for bucket in (rest, dense))
                        continue
                separate.append(group)
            groups = separate

            if _prefer_dflash_full_blocks(vllm_config):
                from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

                # A draft window can have a small kernel block padded to the
                # full target page. Use the wasted bytes for more tokens.
                # Kernel block sizes stay backend-specific.
                # The engine has not resolved cache_config.block_size yet.
                # Use the same planned target layout on engine and workers.
                target_blocks = {
                    g.block_size
                    for g in groups
                    if issubclass(g.manager_cls, FullAttentionManager)
                    and any(not kv_cache_spec[n].is_draft for n in g.layer_names)
                }
                span = next(iter(target_blocks)) if len(target_blocks) == 1 else 0
                for i, group in enumerate(groups):
                    if (
                        group.manager_cls is not DFlashSlidingWindowManager
                        or group.block_size >= span
                        or span % group.block_size
                        or not group.layer_names
                        or not all(kv_cache_spec[n].is_draft for n in group.layer_names)
                    ):
                        continue
                    layouts = {}
                    for name, spec in group.kv_cache_specs.items():
                        wider = replace(spec, block_size=span, page_size_padded=None)
                        if wider.real_page_size_bytes > spec.page_size_bytes:
                            break
                        layouts[name] = replace(wider, page_size_padded=spec.page_size_bytes)
                    else:
                        groups[i] = replace(group, block_size=span, kv_cache_specs=layouts)
                        logger.info("DFlash padded window block %d -> %d, unchanged page bytes", group.block_size, span)

            groups = _compact_dflash_consumer(vllm_config, kv_cache_spec, groups)

        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_native_groups(self, vllm_config, configs):
        if is_hisparse_enabled(vllm_config):
            layout = get_hisparse_layout(tuple(config.spec for config in configs.values()))
            hisparse_groups = layout.make_groups(vllm_config, configs, builder=self)
            return _apply_hisparse_ascendstore_admission(vllm_config, hisparse_groups)

        policy = _select_layout_policy(configs)
        if policy is not None:
            return policy.group_layers(vllm_config, configs)

        specs = {name: config.spec for name, config in configs.items()}
        if is_deepseek_v41_cache(specs):
            return group_layer_configs(configs)

        def default_groups(config, layouts):
            native = super(AscendKVCacheConfigBuilder, self).get_kv_cache_groups(
                config, {name: replace(configs[name], spec=spec) for name, spec in layouts.items()}
            )
            return [legacy_group_view(group) for group in native]

        if is_step5_kv_cache_spec(specs):
            groups = get_step5_kv_cache_groups(vllm_config, specs, default_groups)
        elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
            groups = paired_sfa_cache_groups(vllm_config, specs, layer_configs=configs)
        elif any(is_glm5_next_cache_spec(spec) for spec in specs.values()):
            groups = get_glm5_next_kv_cache_groups(vllm_config, specs)
        else:
            groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, default_groups)
            if groups is None:
                mixed_specs = group_and_unify_kv_cache_specs(specs)
                if mixed_specs is not None and len(mixed_specs) >= 2:
                    groups = _get_kv_cache_groups_uniform_groups(mixed_specs)
                else:
                    groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(specs, layer_configs=configs)
        if groups is None:
            return super().get_kv_cache_groups(vllm_config, configs)
        return [
            KVCacheGroup.from_layers(
                {name: replace(configs[name], spec=layout) for name, layout in get_group_layer_layouts(group).items()},
                host_resident=group.host_resident,
                enable_kv_transfer=group.enable_kv_transfer,
                role=group.role,
            )
            for group in groups
        ]

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks) -> KVCacheConfig:
        if is_qsa_hisparse_enabled(vllm_config):
            # Core places the Host, device and dense MTP groups together.
            config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            config.scheduler_metadata_fields = ()
            return config
        host_pool_plan: AbstractContextManager[None] = nullcontext()
        hisparse_enabled = is_hisparse_enabled(vllm_config)
        if hisparse_enabled:
            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            host_pool_plan = plan_shared_host_pool(vllm_config.kv_transfer_config)
        with host_pool_plan:
            policy = _group_layout_policy(kv_cache_groups)
            if policy is not None:
                config = policy.materialize(vllm_config, kv_cache_groups, num_blocks)
                return _attach_transfer_and_speculation_metadata(vllm_config, config)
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
            legacy_groups = [legacy_group_view(group) for group in kv_cache_groups]
            config = None
            if is_deepseek_v41_cache(kv_cache_groups):
                config = place_deepseek_v41_cache(vllm_config, kv_cache_groups, num_blocks)
            elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
                config = paired_sfa_cache_config(vllm_config, legacy_groups, num_blocks)
            elif _get_glm5_next_cache_layout(legacy_groups) is not None:
                config = get_glm5_next_kv_cache_config(vllm_config, legacy_groups, num_blocks)
            elif is_step5_groups(legacy_groups):
                config = get_step5_kv_cache_config_from_groups(vllm_config, legacy_groups, num_blocks)
            elif is_qwen4_exp_kv_cache_groups(kv_cache_groups):
                config = get_qwen4_exp_kv_cache_config(vllm_config, kv_cache_groups, num_blocks=num_blocks)
            elif (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
                config = self._place_native_replicated_draft_pools(vllm_config, kv_cache_groups, pools, num_blocks)
            elif tq_cache.uses_turboquant_groups(legacy_groups) or _has_deepseek_v4_layout(legacy_groups):
                config = _place_deepseek_v4_cache(vllm_config, kv_cache_groups, legacy_groups, num_blocks)
            if config is None:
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
        kv_cache_groups: list[KVCacheGroupSpec],
    ) -> int | None:
        """Return the device memory cost per global block ID."""
        extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
        if extra_config is not None and kv_cache_groups and get_cache_reuse_policy(vllm_config) is not None:
            probe = self.get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks=1)
            backing_bytes = get_layerwise_reuse_backing_bytes(probe)
            if backing_bytes is not None:
                return backing_bytes
        return self._get_native_pool_bytes_per_block(vllm_config, kv_cache_groups)

    def _get_native_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups,
    ) -> int | None:
        """Return the pool cost used to build the native descriptors."""
        if is_hisparse_enabled(vllm_config):
            return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
        if get_shared_backing_layers(kv_cache_groups):
            return _upstream_pool_bytes_per_block(vllm_config, kv_cache_groups[:1])
        native_groups = kv_cache_groups
        kv_cache_groups = [legacy_group_view(group) for group in kv_cache_groups]
        if vllm_config.model_config.hf_config.model_type == "kimi_k31":
            return paired_sfa_pool_bytes(kv_cache_groups)
        qwen_bytes = get_qwen4_exp_pool_bytes_per_block(native_groups)
        if qwen_bytes is not None:
            return qwen_bytes
        if is_step5_groups(kv_cache_groups):
            return get_step5_pool_bytes_per_block(kv_cache_groups)
        if (pools := _get_native_replicated_draft_pools(native_groups)) is not None:
            return sum(_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools)
        if is_deepseek_v41_cache(kv_cache_groups):
            return get_deepseek_v41_pool_bytes_per_block(kv_cache_groups)
        if _get_glm5_next_cache_layout(kv_cache_groups) is not None:
            return get_glm5_next_pool_bytes_per_block(kv_cache_groups)
        if tq_cache.uses_turboquant_groups(kv_cache_groups):
            return tq_cache.pool_bytes_per_block(kv_cache_groups)
        if _is_deepseek_v4_groups(kv_cache_groups) or _has_deepseek_v4_layout(kv_cache_groups):
            return _deepseek_v4_pool_bytes_per_block(kv_cache_groups)
        hy4_bytes = get_hy4_kv_cache_bytes_per_block(vllm_config, native_groups)
        if hy4_bytes is not None:
            return hy4_bytes
        device_groups = [group for group in native_groups if not getattr(group, "host_resident", False)]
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

                    per_layer_specs = [
                        spec for group in device_groups for spec in get_group_layer_layouts(group).values()
                    ]
                    needs_per_layer_sum = not can_share_full_and_sliding_kv_cache(vllm_config, per_layer_specs)
            if needs_per_layer_sum:
                return sum(
                    spec.page_size_bytes for group in device_groups for spec in get_group_layer_layouts(group).values()
                )
        return super()._get_pool_bytes_per_block(vllm_config, native_groups)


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


def _get_replicated_draft_pools(
    groups: list[KVCacheGroupSpec],
) -> list[list[KVCacheGroupSpec]] | None:
    """Keep contiguous dense draft K/V outside the target/state alias pool."""
    has_mamba = False
    target_groups = []
    draft_pools = []
    for group in groups:
        spec = group.kv_cache_spec
        specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        has_mamba |= any(isinstance(layout, (MambaSpec, LegacyMambaSpec)) for layout in specs)
        if all(
            isinstance(s, FullAttentionSpec) and not isinstance(s, MLAAttentionSpec) and not s.dcp_sharded
            for s in specs
        ):
            draft_pools.append([group])
        else:
            target_groups.append(group)
    if has_mamba and target_groups and draft_pools:
        return [target_groups, *draft_pools]
    return None


def _get_deepseek_v4_cache_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> tuple[list[int], list[dict[int, list[str]]], list[str], int, int]:
    """Return the geometry shared by DSV4 planning and memory accounting.

    Precondition: kv_cache_groups[0] is the full-MLA group; its page sizes
    define the canonical bucket set. Non-full-MLA groups must have been
    page_size-padded upstream so every layer's page_size matches one of the
    full-MLA bucket sizes.

    For each group, bucket its layers by page_size_bytes and place each layer
    at tuple_idx = position-within-bucket.
    """
    page_sizes = sorted({spec.page_size_bytes for spec in get_group_layer_layouts(kv_cache_groups[0]).values()})

    # Pre-bucket each group's layers by page_size (registration order within
    # bucket). bucketed[g_idx][page_size] = [layer_name, ...].
    mtp_layer_names = []
    mtp_page_size = 0
    bucketed: list[dict[int, list[str]]] = []
    for group in kv_cache_groups:
        specs = get_group_layer_layouts(group)
        b: dict[int, list[str]] = defaultdict(list)
        for name in group.layer_names:
            padded = getattr(specs[name], "page_size_padded", None)
            page_size = padded if padded is not None else specs[name].page_size_bytes
            if "mtp" not in name:
                b[page_size].append(name)
            else:
                mtp_layer_names.append(name)
                mtp_page_size = page_size
        bucketed.append(b)

    # num_layer_tuples = longest bucket list across all groups. For the
    # full-MLA group this equals the count of layers in the largest
    # per-page-size bucket (= get_num_layer_tuples()); for SWA sub-groups
    # this equals the sub-group size (each has a single page_size).
    num_layer_tuples = max(len(layers) for b in bucketed for layers in b.values()) + len(mtp_layer_names)

    return page_sizes, bucketed, mtp_layer_names, mtp_page_size, num_layer_tuples


def _deepseek_v4_pool_bytes_per_block(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """Bytes one global block ID consumes across the shared tuple slots.

    vLLM re-plans the ranks with more KV memory against this value. The
    standardized per-group layout has a different divisor from Ascend's
    shared-tuple layout, so deriving it from the tuple geometry keeps every
    rank's ``num_blocks`` consistent.
    """
    page_sizes, _, _, _, num_layer_tuples = _get_deepseek_v4_cache_layout(kv_cache_groups)
    return sum(page_sizes) * num_layer_tuples


def _get_kv_cache_config_deepseek_v4_main(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    tensors: list[KVCacheTensor]
    if tq_cache.uses_turboquant_groups(kv_cache_groups):
        _, tensors = tq_cache.cache_config(kv_cache_groups, num_blocks)
    else:
        layout = get_deepseek_v4_cache_layout(kv_cache_groups)
        tensors = materialize_deepseek_v4_tensors(layout, num_blocks)

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )


def get_ascend_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe Core's block count and preserve scheduler transfer metadata.

    Qwen4 retains its budget-based planner. Independent generic draft pools
    retain their existing override behavior.

    The transfer and speculation metadata is attached by
    ``_attach_transfer_and_speculation_metadata`` before returning; see it for
    why the PD role must ride on the config object.
    """
    pools = _get_replicated_draft_pools(kv_cache_groups)
    if not kv_cache_groups:
        kv_cache_config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
    elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
        kv_cache_config = paired_sfa_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif is_step5_groups(kv_cache_groups):
        kv_cache_config = get_step5_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
    elif is_qwen4_exp_kv_cache_groups(kv_cache_groups):
        kv_cache_config = get_qwen4_exp_kv_cache_config(vllm_config, kv_cache_groups, num_blocks=num_blocks)
        assert kv_cache_config is not None
    elif pools is not None:
        # Preserve #21345's independent-pool override and placement behavior;
        # this path is separate from the model-planner API migration.
        pool_bytes = [_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools]
        num_blocks = may_override_num_blocks(vllm_config, num_blocks)
        total_size = num_blocks * sum(pool_bytes)
        kv_cache_tensors: list[KVCacheTensor] = []
        offset = 0
        for pool, pool_bytes_per_block in zip(pools, pool_bytes):
            pool_size = num_blocks * pool_bytes_per_block
            pool_config = _upstream_get_kv_cache_config_from_groups(vllm_config, pool, pool_size)
            assert pool_config.num_blocks == num_blocks
            kv_cache_tensors.extend(
                replace(tensor, size=total_size, offset=offset + tensor.offset)
                for tensor in pool_config.kv_cache_tensors
            )
            offset += pool_size
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )
    elif is_deepseek_v41_cache(kv_cache_groups):
        kv_cache_config = get_deepseek_v41_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif _get_glm5_next_cache_layout(kv_cache_groups) is not None:
        kv_cache_config = get_glm5_next_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif not _is_deepseek_v4_groups(kv_cache_groups):
        kv_cache_config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
    else:
        kv_cache_config = _get_kv_cache_config_deepseek_v4_main(vllm_config, kv_cache_groups, num_blocks)
    return _attach_transfer_and_speculation_metadata(vllm_config, kv_cache_config)


def _compact_dflash_consumer(config, layers, groups):
    """Use narrower layer groups and compensate for MXFP8 / dense bytes per token."""
    import os

    import torch
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    width = int(os.getenv("VLLM_ASCEND_DFLASH_GROUP_WIDTH", "0"))
    transfer = config.kv_transfer_config
    parallel = config.parallel_config
    if (
        width <= 0
        or not transfer
        or transfer.kv_connector != "MooncakeConnectorV2"
        or not transfer.is_kv_consumer
        or transfer.is_kv_producer
        or config.cache_config.enable_prefix_caching
        or config.cache_config.get_resolved_kv_cache_layout().name != "LBHNC"
        or (
            parallel.pipeline_parallel_size,
            parallel.decode_context_parallel_size,
            parallel.prefill_context_parallel_size,
        )
        != (1, 1, 1)
        or getattr(config.model_config.hf_text_config, "model_type", "") not in ("qwen3_5_moe_text", "qwen3_5_text")
    ):
        return groups
    # Keep kernel blocks and per-token representation unchanged. Choose an
    # equal physical pitch for target, window, full draft and recurrent state.
    layouts = []
    page = 0
    kinds = set()
    for g in groups:
        specs = {}
        for name, spec in g.kv_cache_specs.items():
            if isinstance(spec, MambaSpec):
                span = g.block_size
                kinds.add("state")
            elif (
                layers[name].is_draft
                and spec.dtype == torch.bfloat16
                and (issubclass(g.manager_cls, FullAttentionManager) or g.manager_cls is DFlashSlidingWindowManager)
            ):
                span = 640
                kinds.add("draft")
            elif (
                not layers[name].is_draft
                and issubclass(g.manager_cls, FullAttentionManager)
                and spec.dtype == torch.float8_e4m3fn
            ):
                span = 2560
                kinds.add("target")
            else:
                return groups
            new = replace(spec, block_size=span, page_size_padded=None)
            page = max(page, new.page_size_bytes)
            specs[name] = new
        if len({s.block_size for s in specs.values()}) != 1:
            return groups
        layouts.append((g, specs))
    if len(kinds) != 3 or page % 4096:
        return groups
    result = []
    for g, specs in layouts:
        names = list(specs)
        for start in range(0, len(names), width):
            part = {n: replace(specs[n], page_size_padded=page) for n in names[start : start + width]}
            result.append(replace(g, block_size=next(iter(part.values())).block_size, kv_cache_specs=part))
    if max(g.page_size_bytes for g in result) >= max(g.page_size_bytes for g in groups):
        return groups
    logger.info("DFlash consumer layout: width=%d, page=%d, groups=%d -> %d", width, page, len(groups), len(result))
    return result


def _prefer_dflash_full_blocks(vllm_config: VllmConfig) -> bool:
    """Keep the producer's hybrid prefix lookup aligned to scheduler pages."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    cache = getattr(vllm_config, "cache_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    return (
        getattr(spec, "method", None) == "dflash"
        and getattr(transfer, "kv_connector", None) == "MooncakeConnectorV2"
        and getattr(transfer, "is_kv_producer", False)
        and not getattr(transfer, "is_kv_consumer", False)
        and getattr(vllm_config.model_config, "is_hybrid", False)
        and getattr(spec, "prefill_context_kv_only", False)
        and getattr(cache, "prefix_match_unit", None) is None
        and getattr(cache, "enable_prefix_caching", False)
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
    )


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
    if _prefer_dflash_full_blocks(vllm_config):
        kv_cache_config.dflash_full_block_hits = True
        kv_cache_config.scheduler_metadata_fields += ("dflash_full_block_hits",)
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


def _has_deepseek_v4_layout(groups: list[KVCacheGroupSpec]) -> bool:
    return any(
        isinstance(spec, MLAAttentionSpec) and spec.model_version == "deepseek_v4"
        for group in groups
        for spec in get_group_layer_layouts(group).values()
    )


def _place_deepseek_v4_cache(vllm_config, groups, layouts, num_blocks: int) -> KVCacheConfig:
    if tq_cache.uses_turboquant_groups(layouts):
        _, tensors = tq_cache.cache_config(layouts, num_blocks)
    else:
        sizes, buckets, draft_names, draft_size, slots = _get_deepseek_v4_cache_layout(layouts)
        stride = sum(sizes) * num_blocks
        offsets = {}
        offset = 0
        for size in sizes:
            offsets[size] = offset
            offset += size * num_blocks
        tensors = [
            KVCacheTensor(
                size=stride * slots, layers=list(names), offset=offsets[size], layer_stride=stride, block_stride=size
            )
            for group in buckets
            for size, names in group.items()
        ]
        tensors.extend(
            KVCacheTensor(
                size=stride * slots,
                layers=[name],
                offset=(slots - len(draft_names) + idx) * stride + offsets[draft_size],
                layer_stride=0,
                block_stride=draft_size,
            )
            for idx, name in enumerate(draft_names)
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
