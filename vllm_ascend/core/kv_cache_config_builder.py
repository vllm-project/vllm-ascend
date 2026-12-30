# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). Ascend-specific grouping,
pool accounting, and materialization live here. The planning hook passes
profiled worker memory to the DSpark sizing policy before stage projection.
"""

from collections import defaultdict
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, fields, replace
from typing import cast

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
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

from vllm_ascend.ascend_config import KVPPConfig, use_dspark_independent_block_pool
from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.core.dflash_kv_cache import compact_dflash_pages, get_dflash_pools, resize_dspark_window
from vllm_ascend.core.dspark_block_pool import DSparkWindowManager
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
    paired_targets: tuple[KVCacheGroup, ...] = field(default=(), compare=False, repr=False)

    draft_pool_percent: int = 100

    def draft_blocks(self, target: int) -> int:
        return target * self.draft_pool_percent // 100

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        required = KVCacheGroup.max_allocated_blocks_per_request(self, vllm_config)
        if not self.paired_targets:
            return required
        # Core sums group costs in target units. Only charge any excess
        # after accounting for the draft slots included in that budget.
        target = sum(g.max_allocated_blocks_per_request(vllm_config) for g in self.paired_targets)
        return max(0, cdiv(required * 100, self.draft_pool_percent) - target)


class _DSparkCacheConfig(KVCacheConfig):
    """Expose the actual per-layer extent to the unified LBHNC allocator."""

    def num_blocks_of(self, tensor: KVCacheTensor) -> int:
        for group in self.kv_cache_groups:
            if (
                isinstance(group, _DSparkKVCacheGroup)
                and group.paired_targets
                and tensor.layers[0] in group.kv_cache_specs
            ):
                return group.draft_blocks(self.num_blocks)
        return super().num_blocks_of(tensor)

    def num_blocks_per_group(self, pool0_num_blocks: int) -> tuple[int, ...]:
        return tuple(
            g.draft_blocks(pool0_num_blocks)
            if isinstance(g, _DSparkKVCacheGroup) and g.paired_targets
            else pool0_num_blocks
            for g in self.kv_cache_groups
        )


def _draft_pool_scale(memory: int, target_bytes: int, draft_bytes: int, required: int, min_target: int) -> int:
    """Choose the smallest whole-percent scale that covers the decode tails."""
    base = memory // (target_bytes + draft_bytes)
    if base >= required:
        return 100
    # Round up the byte charge in the same way as the builder. Never take
    # space from a target that cannot admit even one maximum-length request.
    target = (memory - required * draft_bytes) // target_bytes
    if target < min_target:
        return 100
    scale = cdiv(100 * required, target)
    # A fractional final draft page may cost a target page at the boundary.
    for ratio in (scale, scale + 1):
        count = memory // (target_bytes + cdiv(draft_bytes * ratio, 100))
        if count >= min_target and count * ratio // 100 >= required:
            return ratio
    return 100


def plan_dspark_decode_pools(
    config: VllmConfig, available_memory: list[int], groups: list[KVCacheGroup]
) -> list[KVCacheGroup]:
    """Plan once before vLLM projects global groups into worker views."""
    # This hook also runs for non-Ascend planners. Only a private window
    # with paired target groups needs Ascend configuration or pool sizing.
    draft = next((g for g in groups if isinstance(g, _DSparkKVCacheGroup) and g.paired_targets), None)
    if draft is None or not use_dspark_independent_block_pool(config):
        return groups
    transfer = config.kv_transfer_config
    if (
        transfer is None
        or transfer.kv_role != "kv_consumer"
        or config.parallel_config.pipeline_parallel_size != 1
        or config.cache_config.num_gpu_blocks_override is not None
    ):
        return groups
    params = draft.manager_config.params
    scheduler = config.scheduler_config
    # One full verification step consumes the bonus token and K draft tokens.
    # This is a sizing estimate, never a hard admission or scheduling limit.
    batched = scheduler.max_num_batched_tokens // (params.num_speculative_tokens + 1)
    lanes = min(scheduler.max_num_seqs, max(1, batched))
    # v0.36 and main differ on whether tail_tokens includes extra_retained_tokens.
    tail = (
        params.sliding_window
        + params.extra_retained_tokens
        + params.num_speculative_tokens * params.max_in_flight_steps
        + params.num_lookahead_tokens
    )
    pages = cdiv(tail, draft.block_size) + 1
    # Include the null block, a possible partial first page (above), and
    # one replacement tail per in-flight step for admission during turnover.
    required = 1 + (lanes + params.max_in_flight_steps) * pages
    memory = min(available_memory)
    target_bytes = _upstream_pool_bytes_per_block(config, list(draft.paired_targets))
    draft_bytes = _upstream_pool_bytes_per_block(config, [draft])
    longest = sum(g.max_allocated_blocks_per_request(config) for g in groups)
    min_target = 1 + max(lanes * len(draft.paired_targets), longest)
    ratio = _draft_pool_scale(memory, target_bytes, draft_bytes, required, min_target)
    if ratio == 100:
        return groups
    count = memory // (target_bytes + cdiv(draft_bytes * ratio, 100))
    logger.info(
        "Adaptive DSpark pool: lanes=%d pages_per_tail=%d requested=%d target=%d draft=%d memory=%d",
        lanes,
        pages,
        required,
        count,
        count * ratio // 100,
        memory,
    )
    return [replace(draft, draft_pool_percent=ratio) if g is draft else g for g in groups]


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

    def filter_kv_cache_layouts(self, vllm_config, candidates, layer_configs):
        policy = _select_layout_policy(layer_configs)
        select_layers = getattr(policy, "select_layout_layers", None)
        if select_layers is not None:
            layer_configs = select_layers(vllm_config, layer_configs)
        return super().filter_kv_cache_layouts(vllm_config, candidates, layer_configs)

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

        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_native_groups(self, vllm_config, configs):
        if is_hisparse_enabled(vllm_config):
            layout = get_hisparse_layout(tuple(config.spec for config in configs.values()), configs)
            hisparse_groups = layout.make_groups(vllm_config, configs, builder=self)
            return _apply_hisparse_ascendstore_admission(vllm_config, hisparse_groups)

        policy = _select_layout_policy(configs.values())
        if policy is not None:
            return policy.group_layers(vllm_config, configs)

        specs = {name: config.spec for name, config in configs.items()}
        if is_deepseek_v41_cache(configs):
            return group_layer_configs(configs)

        def default_groups(config, layouts):
            native = super(AscendKVCacheConfigBuilder, self).get_kv_cache_groups(
                config, {name: replace(configs[name], spec=spec) for name, spec in layouts.items()}
            )
            return [legacy_group_view(group) for group in native]

        if is_step5_kv_cache_spec(specs):
            groups = get_step5_kv_cache_groups(vllm_config, specs, default_groups)
        elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
            return paired_sfa_cache_groups(vllm_config, configs)
        elif any(is_glm5_next_cache_spec(spec) for spec in specs.values()):
            groups = get_glm5_next_kv_cache_groups(vllm_config, specs)
        else:
            groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, default_groups)
            if groups is None:
                mixed_specs = group_and_unify_kv_cache_specs(specs)
                if mixed_specs is not None and len(mixed_specs) >= 2:
                    groups = _get_kv_cache_groups_uniform_groups(mixed_specs)
                else:
                    native_groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(configs)
                    if native_groups is not None:
                        return native_groups
        if groups is None:
            native = super().get_kv_cache_groups(vllm_config, configs)
            speculative = getattr(vllm_config, "speculative_config", None)
            if speculative is not None and speculative.method == "dspark":
                return resize_dspark_window(vllm_config, native)
            return compact_dflash_pages(vllm_config, native)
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
            config = None
            if is_deepseek_v41_cache(kv_cache_groups):
                config = place_deepseek_v41_cache(vllm_config, kv_cache_groups, num_blocks)
            elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
                config = paired_sfa_cache_config(vllm_config, kv_cache_groups, num_blocks)
            else:
                legacy_groups = [legacy_group_view(group) for group in kv_cache_groups]
                if _get_glm5_next_cache_layout(legacy_groups) is not None:
                    config = get_glm5_next_kv_cache_config(vllm_config, legacy_groups, num_blocks)
                elif is_step5_groups(legacy_groups):
                    config = get_step5_kv_cache_config_from_groups(vllm_config, legacy_groups, num_blocks)
                elif is_qwen4_exp_kv_cache_groups(kv_cache_groups):
                    config = get_qwen4_exp_kv_cache_config(vllm_config, kv_cache_groups, num_blocks=num_blocks)
                elif (pools := _get_disjoint_pools(vllm_config, kv_cache_groups)) is not None:
                    config = self._place_disjoint_pools(vllm_config, kv_cache_groups, pools, num_blocks)
                elif tq_cache.uses_turboquant_groups(legacy_groups) or _has_deepseek_v4_layout(legacy_groups):
                    config = _place_deepseek_v4_cache(vllm_config, kv_cache_groups, legacy_groups, num_blocks)
            if config is None:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            config.kv_cache_groups = kv_cache_groups
            return _attach_transfer_and_speculation_metadata(vllm_config, config)

    def _place_disjoint_pools(self, vllm_config, groups, pools, num_blocks):
        build_pool = super().get_kv_cache_config_from_groups
        expanded = pools[-1][0].manager_cls is DSparkWindowManager and pools[-1][0].draft_pool_percent != 100
        counts = [num_blocks] * len(pools)
        if expanded:
            counts[-1] = pools[-1][0].draft_blocks(num_blocks)
        configs = [build_pool(vllm_config, pool, count) for pool, count in zip(pools, counts)]
        assert all(config.num_blocks == count for config, count in zip(configs, counts))
        pool_sizes = [max(tensor.size for tensor in config.kv_cache_tensors) for config in configs]
        size = sum(pool_sizes)
        config_cls = KVCacheConfig
        if expanded:
            # Reserve the fractional page at the tail. Only expose complete pages.
            budget = num_blocks * self._get_native_pool_bytes_per_block(vllm_config, groups)
            if size > budget:
                raise ValueError("DSpark pool placement exceeds planned KV memory")
            size = budget
            config_cls = _DSparkCacheConfig
        tensors: list[KVCacheTensor] = []
        offset = 0
        for config, pool_size in zip(configs, pool_sizes):
            tensors.extend(
                replace(tensor, size=size, offset=offset + tensor.offset) for tensor in config.kv_cache_tensors
            )
            offset += pool_size
        return config_cls(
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
        if vllm_config.model_config.hf_config.model_type == "kimi_k31":
            return paired_sfa_pool_bytes(native_groups)
        qwen_bytes = get_qwen4_exp_pool_bytes_per_block(native_groups)
        if qwen_bytes is not None:
            return qwen_bytes
        kv_cache_groups = [legacy_group_view(group) for group in kv_cache_groups]
        if is_step5_groups(kv_cache_groups):
            return get_step5_pool_bytes_per_block(kv_cache_groups)
        if (pools := _get_disjoint_pools(vllm_config, native_groups)) is not None:
            sizes = [_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools]
            if pools[-1][0].manager_cls is DSparkWindowManager:
                sizes[-1] = cdiv(sizes[-1] * pools[-1][0].draft_pool_percent, 100)
            return sum(sizes)
        if is_deepseek_v41_cache(native_groups):
            return get_deepseek_v41_pool_bytes_per_block(native_groups)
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
            paired_targets=tuple(g for g in groups if g is not group)
            if group.manager_cls is DSparkWindowManager
            else (),
        )
        for i, group in enumerate(groups)
    ]


def _get_disjoint_pools(vllm_config, groups: list[KVCacheGroup]) -> list[list[KVCacheGroup]] | None:
    """Use the same uniform pools for byte accounting and descriptor placement."""
    if not any(issubclass(group.manager_cls, MambaManager) for group in groups):
        return None
    if (pools := get_dflash_pools(vllm_config, groups)) is not None:
        return pools
    for draft in groups:
        if draft.manager_cls is DSparkWindowManager:
            # Place both ID spaces in non-overlapping regions of one slab.
            return [[g for g in groups if g is not draft], [draft]]

    # Reserve a disjoint backing region for each replicated dense draft group.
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
    elif _get_glm5_next_cache_layout(kv_cache_groups) is not None:
        kv_cache_config = get_glm5_next_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif not _is_deepseek_v4_groups(kv_cache_groups):
        kv_cache_config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
    else:
        kv_cache_config = _get_kv_cache_config_deepseek_v4_main(vllm_config, kv_cache_groups, num_blocks)
    return _attach_transfer_and_speculation_metadata(vllm_config, kv_cache_config)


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
