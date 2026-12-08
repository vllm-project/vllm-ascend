# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Model-specific KV cache and attention metadata hooks isolated from attn_utils.

Core worker utilities in ``vllm_ascend/worker/v2/attn_utils.py`` delegate all
model-specific KV cache allocation, view reconstruction, unified-pool gating,
and per-builder metadata adaptations through this module so the generic worker
path remains free of hardcoded model types and model-internal imports.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import Any

import torch
import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer  # type: ignore[import-not-found]
from vllm.config import VllmConfig
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, KVCacheTensor, KVQuantMode
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadataBuilder
from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    get_group_layout,
)
from vllm_ascend.models.glm5next.cache_views import (
    allocate_glm5next_kpool_tail_tensor,
    can_use_glm_unified_kv_cache,
    reshape_glm5next_kv_cache_layer,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    Qwen4KVCacheLayout,
    allocate_qwen4_kv_cache,
    build_qwen4_kv_cache_layout,
    reshape_qwen4_kv_cache_layer,
)
from vllm_ascend.models.step5.cache_config import (
    allocate_step_kv_cache_tensor,
    is_step5_aux_layer,
    is_step5_summary_layer,
    is_step_model_config,
    reshape_step5_aux_kv_cache,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.cache import uses_turboquant_groups

QSAMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder

_DEEPSEEK_UNIFIED_MODEL_TYPES: tuple[str, ...] = (
    "deepseek_v4",
    "deepseek_v41",
    "deepseek_v41_text",
)
_GLM_UNIFIED_MODEL_TYPE = "glm_moe_dsa"
_PAIRED_SFA_MODEL_TYPE = "kimi_k31"
_GEMMA4_SHARED_MODEL_TYPE = "gemma4_text"


def _get_text_model_type(vllm_config: VllmConfig) -> str | None:
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    return getattr(text_config, "model_type", None)


def _get_hf_model_type(vllm_config: VllmConfig) -> str | None:
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    return getattr(hf_config, "model_type", None)


# ---------------------------------------------------------------------------
# Spec alignment & unified-pool routing hooks
# ---------------------------------------------------------------------------


def is_excluded_from_hybrid_attention_alignment(layer_name: str) -> bool:
    """Whether a layer's auxiliary spec should skip dense attention page alignment."""
    return is_step5_summary_layer(layer_name)


def uses_unconditional_unified_kv_cache(vllm_config: VllmConfig) -> bool:
    """Models that always materialize their pool via unified_allocate_kv_cache."""
    return _get_text_model_type(vllm_config) in _DEEPSEEK_UNIFIED_MODEL_TYPES


def uses_gated_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
    *,
    uses_specialized_allocator: Callable[[], bool],
    runtime_cache_groups: Callable[[Sequence[AttentionGroup], Sequence[int]], Iterable[tuple[AttentionGroup, int]]],
    c8_mxfp_enabled: Callable[[], bool],
    fa_quant_enabled: Callable[[], bool],
) -> bool:
    """Models that use unified_allocate_kv_cache when backend invariants hold."""
    if _get_text_model_type(vllm_config) != _GLM_UNIFIED_MODEL_TYPE:
        return False
    return can_use_glm_unified_kv_cache(
        kv_cache_config,
        attn_groups,
        kernel_block_sizes,
        uses_specialized_allocator=uses_specialized_allocator,
        runtime_cache_groups=runtime_cache_groups,
        c8_mxfp_enabled=c8_mxfp_enabled,
        fa_quant_enabled=fa_quant_enabled,
    )


def requires_model_hybrid_backing(vllm_config: VllmConfig) -> bool:
    """Whether a model requires a shared hybrid backing even without Mamba layers."""
    # K3.1 PP ranks with only recurrent or draft layers still use paired backing.
    return _get_hf_model_type(vllm_config) == _PAIRED_SFA_MODEL_TYPE


# ---------------------------------------------------------------------------
# Gemma 4 shared full/sliding KV cache
# ---------------------------------------------------------------------------


def can_share_full_and_sliding_kv_cache(vllm_config: VllmConfig, specs: Iterable[KVCacheSpec]) -> bool:
    """Keep Gemma 4's budget and the V2 runner on the same dense layout.

    Equal physical pages let full and sliding-window groups overlay the same
    pool even when their head dimensions and tokens per block differ. Keep
    specialized/quantized caches and distributed transfer on their existing
    allocation paths. Limit this regression fix to Gemma 4 so other models
    retain their existing allocation behavior.
    """
    if _get_text_model_type(vllm_config) != _GEMMA4_SHARED_MODEL_TYPE:
        return False
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16", "bfloat16"):
        return False
    specs = tuple(specs)
    if {type(spec) for spec in specs} != {FullAttentionSpec, SlidingWindowSpec}:
        return False
    if vllm_config.kv_transfer_config is not None:
        return False
    parallel_config = vllm_config.parallel_config
    if parallel_config.decode_context_parallel_size != 1 or parallel_config.prefill_context_parallel_size != 1:
        return False
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not (layout.is_layer_compact and layout.is_block_compact):
        return False
    return len({spec.page_size_bytes for spec in specs}) == 1 and all(
        spec.dtype in (torch.float16, torch.bfloat16)
        and spec.kv_quant_mode == KVQuantMode.NONE
        and spec.head_size == spec.head_size_v
        and spec.page_size_bytes == spec.real_page_size_bytes
        and spec.tokens_per_state == 1
        and spec.num_head_slots is None
        and spec.state_content_bytes is None
        for spec in specs
    )


def allocate_shared_attention_kv_cache(
    kv_cache_config: KVCacheConfig,
    allocate: Callable[[int], torch.Tensor],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Materialize overlay descriptors as contiguous K/V views of one pool.

    Groups share block IDs from one scheduler pool, so the same ID cannot be
    live in two groups at once. Split each layer slot into K and V halves;
    equal, unpadded pages and equal K/V widths make this mapping identical
    across groups while preserving the contiguous layout required by PA.
    Upstream constructs the layer coverage, offsets and allocation bounds.
    Check only the shared backing and contiguous strides required here:
    upstream permits alignment padding that this K/V split cannot consume.
    """
    descriptors = kv_cache_config.kv_cache_tensors
    specs = {
        name: spec for group in kv_cache_config.kv_cache_groups for name, spec in get_group_layer_layouts(group).items()
    }
    sizes = {descriptor.size for descriptor in descriptors}
    if len(sizes) != 1 or kv_cache_config.num_blocks <= 0:
        raise ValueError("Shared attention KV cache requires one nonempty backing allocation.")
    backing_size = sizes.pop()
    regions: dict[str, tuple[int, int]] = {}
    for descriptor in descriptors:
        for index, name in enumerate(descriptor.layers):
            spec = specs[name]
            layer_size = kv_cache_config.num_blocks * spec.page_size_bytes
            start = descriptor.offset + index * descriptor.layer_stride
            if descriptor.layer_stride != layer_size or descriptor.block_stride != spec.page_size_bytes:
                raise ValueError(f"Invalid shared attention KV cache descriptor for {name}.")
            regions[name] = (start, layer_size)
    backing = allocate(backing_size)
    return {
        name: (
            backing[start : start + layer_size // 2],
            backing[start + layer_size // 2 : start + layer_size],
        )
        for name, (start, layer_size) in regions.items()
    }


# ---------------------------------------------------------------------------
# Model-level KV allocation & reshape dispatch
# ---------------------------------------------------------------------------


def try_allocate_model_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    layer_kv_cache_spec: Mapping[str, KVCacheSpec],
    allocate_fn: Callable[[int], torch.Tensor],
    *,
    sfa_enabled: bool = False,
) -> dict[str, Any] | None:
    """Whole-pool model allocation overrides (Gemma 4 shared pool)."""
    if not sfa_enabled and can_share_full_and_sliding_kv_cache(vllm_config, layer_kv_cache_spec.values()):
        return allocate_shared_attention_kv_cache(kv_cache_config, allocate_fn)
    return None


def try_allocate_model_slab_kv_cache(
    kv_cache_config: KVCacheConfig,
    allocate_fn: Callable[[int], torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    """Allocate model-owned slab-based KV caches (e.g. Qwen4 QSA hybrid) if active."""
    return allocate_qwen4_kv_cache(kv_cache_config, allocate_fn)


@dataclass
class ModelTensorAllocationState:
    """Per-call state shared across KVCacheTensor entries during allocation."""

    is_step_model: bool = False
    step_backings: dict[int, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> ModelTensorAllocationState:
        return cls(is_step_model=is_step_model_config(vllm_config))


def try_allocate_kpool_tail_kv_cache_tensor(
    kv_cache_tensor: KVCacheTensor,
    shared_names: list[str],
    layer_kv_cache_spec: dict[str, KVCacheSpec],
    allocate_fn: Callable[[int], torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    """Allocate shared small-page backing for GLM5Next KPool tail layers."""
    return allocate_glm5next_kpool_tail_tensor(
        kv_cache_tensor,
        shared_names,
        layer_kv_cache_spec,
        allocate_fn,
    )


def try_allocate_step_kv_cache_tensor(
    alloc_state: ModelTensorAllocationState,
    kv_cache_tensor: KVCacheTensor,
    shared_names: list[str],
    layer_kv_cache_spec: dict[str, KVCacheSpec],
    kv_cache_config: KVCacheConfig,
    allocate_fn: Callable[[int], torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    """Allocate per-page-size shared backings for Step3.5/3.7/5 models."""
    if alloc_state.is_step_model:
        return allocate_step_kv_cache_tensor(
            kv_cache_tensor,
            shared_names,
            layer_kv_cache_spec,
            kv_cache_config,
            alloc_state.step_backings,
            allocate_fn,
        )
    return None


@dataclass(frozen=True)
class ModelReshapeState:
    """Precomputed model layout metadata shared across layers during reshape."""

    qwen4_cache_layout: Qwen4KVCacheLayout | None = None

    @classmethod
    def from_kv_cache_config(cls, kv_cache_config: KVCacheConfig) -> ModelReshapeState:
        return cls(
            qwen4_cache_layout=build_qwen4_kv_cache_layout(
                kv_cache_config.kv_cache_groups,
                kv_cache_config.num_blocks,
            )
        )


def try_reshape_model_kv_cache_before_generic(
    reshape_state: ModelReshapeState,
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
    raw_cache: Any,
    kv_cache_config: KVCacheConfig,
    selected_kernel_block_size: int,
    kernel_block_size: int,
    *,
    has_layerwise_reuse: bool,
) -> Any | None:
    """Model view reconstruction that runs before generic spec dispatch (Qwen4)."""
    if reshape_state.qwen4_cache_layout is not None:
        return reshape_qwen4_kv_cache_layer(
            reshape_state.qwen4_cache_layout,
            layer_name,
            kv_cache_spec,
            raw_cache,
            kv_cache_config,
            selected_kernel_block_size,
            kernel_block_size,
            has_layerwise_reuse=has_layerwise_reuse,
        )
    return None


def try_reshape_model_kv_cache_after_hidden_state(
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
    raw_cache: Any,
    group: AttentionGroup,
    kv_cache_config: KVCacheConfig,
    kernel_block_size: int,
) -> Any | None:
    """Model view reconstruction after HiddenStateCacheSpec (GLM5Next)."""
    return reshape_glm5next_kv_cache_layer(
        layer_name,
        kv_cache_spec,
        raw_cache,
        attn_backend=getattr(group, "backend", None),
        num_blocks=kv_cache_config.num_blocks,
        kernel_block_size=kernel_block_size,
    )


def try_reshape_model_kv_cache_before_attention_spec(
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
    raw_cache: Any,
    kv_cache_config: KVCacheConfig,
) -> torch.Tensor | None:
    """Model auxiliary view reconstruction before generic AttentionSpec (Step5)."""
    if is_step5_aux_layer(layer_name):
        return reshape_step5_aux_kv_cache(
            layer_name,
            kv_cache_spec,
            raw_cache,
            kv_cache_config.num_blocks,
        )
    return None


# ---------------------------------------------------------------------------
# Model/builder-specific attention metadata adaptation
# ---------------------------------------------------------------------------


@dataclass
class ModelAttnMetadataStepContext:
    """Encapsulates model/builder-specific metadata quirks per forward step.

    Isolates DSA (DeepSeek V4 + TurboQuant), DeepSeek V4.1, SFA target/draft,
    QSA graph-pad adjustments, and GDN ``num_actual_reqs`` propagation from
    ``build_attn_metadata`` in ``attn_utils.py``.
    """

    num_reqs: int
    num_actual_reqs: int
    num_actual_tokens: int
    num_input_tokens: int
    pcp_context: Any
    full_graph_mode: bool
    for_cudagraph_capture: bool
    skip_ring_state_update: bool
    draft_layer_names: set[str] | None
    common_ratio_to_sas_metadata: dict[Any, Any] = field(default_factory=dict)
    common_v41_batch_metadata: dict[str, Any] = field(default_factory=dict)
    formatted_slot_mappings: torch.Tensor | None = None

    @classmethod
    def create(
        cls,
        *,
        attn_groups: Sequence[Sequence[AttentionGroup]],
        kv_cache_groups: Sequence[Any],
        slot_mappings: torch.Tensor,
        num_reqs: int,
        num_actual_reqs: int,
        num_actual_tokens: int,
        num_input_tokens: int,
        pcp_context: Any,
        full_graph_mode: bool,
        for_cudagraph_capture: bool,
        skip_ring_state_update: bool,
        draft_layer_names: set[str] | None,
    ) -> ModelAttnMetadataStepContext:
        formatted_slot_mappings = None
        if uses_turboquant_groups(kv_cache_groups):
            dsa_builder = next(
                (
                    builder
                    for cache_group in attn_groups
                    for attn_group in cache_group
                    if isinstance(builder := attn_group.get_metadata_builder(0), AscendDSAMetadataBuilder)
                ),
                None,
            )
            # TurboQuant is also the packed SFA main cache, which has no DSA
            # metadata builder and does not consume a formatted slot mapping.
            if dsa_builder is not None:
                block_sizes = getattr(dsa_builder, "tq_group_block_sizes", None)
                if (
                    block_sizes is None
                    or block_sizes.dtype != slot_mappings.dtype
                    or block_sizes.device != slot_mappings.device
                ):
                    # Group geometry is fixed for this builder. Keep one device tensor
                    # so metadata preparation does not add an H2D copy on every step.
                    block_sizes = torch.tensor(
                        [
                            (layout.first_spec if isinstance(layout, UniformTypeKVCacheSpecs) else layout).num_states
                            for layout in map(get_group_layout, kv_cache_groups)
                        ],
                        dtype=slot_mappings.dtype,
                        device=slot_mappings.device,
                    ).unsqueeze(1)
                    dsa_builder.tq_group_block_sizes = block_sizes
                plan = get_dsa_attn_kv_plan(dsa_builder.vllm_config, dsa_builder.compressor_ratio)
                formatted_slot_mappings = plan.format_dsa_slot_mapping(
                    slot_mappings[:, :num_input_tokens],
                    block_sizes,
                )
        return cls(
            num_reqs=num_reqs,
            num_actual_reqs=num_actual_reqs,
            num_actual_tokens=num_actual_tokens,
            num_input_tokens=num_input_tokens,
            pcp_context=pcp_context,
            full_graph_mode=full_graph_mode,
            for_cudagraph_capture=for_cudagraph_capture,
            skip_ring_state_update=skip_ring_state_update,
            draft_layer_names=draft_layer_names,
            formatted_slot_mappings=formatted_slot_mappings,
        )

    def prepare_group_variants_and_kwargs(
        self,
        *,
        group_idx: int,
        attn_group: AttentionGroup,
        attn_metadata_builder: Any,
        common_attn_metadata: Any,
        attn_metadata_extra_kwargs: dict[str, Any],
        group_shared_metadata: dict[str, Any],
        group_prefill_override: bool,
    ) -> list[tuple[list[str], Any]]:
        """Adjust common metadata variants and extra kwargs for one AttentionGroup."""
        is_dsa_builder = isinstance(attn_metadata_builder, AscendDSAMetadataBuilder)
        is_v41_builder = isinstance(attn_metadata_builder, AscendDSAV41MetadataBuilder)
        is_sfa_builder = isinstance(attn_metadata_builder, AscendSFAMetadataBuilder)
        is_qsa_indexer = isinstance(attn_metadata_builder, QSAMetadataBuilder)

        layer_common = common_attn_metadata
        if is_qsa_indexer and self.num_reqs > self.num_actual_reqs:
            # FULL graph padding appends dummy request boundaries to the
            # shared query_start_loc, while QSA reads the CPU tail as its
            # mapped-token count. Expose only the live request boundaries.
            layer_common = layer_common.replace(
                query_start_loc_cpu=layer_common.query_start_loc_cpu[: self.num_actual_reqs + 1],
            )
        backend = getattr(attn_group, "backend", None)
        is_qsa_group = is_qsa_indexer or getattr(backend, "uses_qsa_page_major_kv_view", False)
        if is_qsa_group:
            if self.pcp_context is not None and (self.full_graph_mode or self.for_cudagraph_capture):
                layer_common = layer_common.replace(graph_pad_size=self.num_input_tokens)
            elif self.full_graph_mode and self.num_input_tokens > self.num_actual_tokens:
                # QSA sizes LI and GBSA tiling buffers from num_actual_tokens.
                # Replay needs the captured row count. The indexer's CPU
                # query boundary still marks the end of the live rows.
                layer_common = layer_common.replace(num_actual_tokens=self.num_input_tokens)

        metadata_variants: list[tuple[list[str], Any]] = [(attn_group.layer_names, layer_common)]
        if is_sfa_builder and self.draft_layer_names:
            target_names = [name for name in attn_group.layer_names if name not in self.draft_layer_names]
            draft_names = [name for name in attn_group.layer_names if name in self.draft_layer_names]
            if draft_names:
                # Shallow copy avoids re-running the 47-field dataclass __init__
                # via dataclasses.replace() on every decode step.
                draft_common = copy(common_attn_metadata)
                draft_common.copy_sfa_draft_index = 0
                draft_common.copy_sfa_restore_tails = False
                metadata_variants = ([(target_names, common_attn_metadata)] if target_names else []) + [
                    (draft_names, draft_common)
                ]

        if is_dsa_builder:
            # DSA cache groups share request-level metadata during replay.
            attn_metadata_extra_kwargs.update(
                num_actual_reqs=self.num_actual_reqs,
                common_ratio_to_sas_metadata=self.common_ratio_to_sas_metadata,
                # FULL graphs replay the padded batch; DSA PCP restore
                # indices must span the padded extent. Mirror the V4.1
                # branch so the flag also reaches builders during capture.
                full_graph_mode=self.full_graph_mode or self.for_cudagraph_capture,
            )
            if self.formatted_slot_mappings is not None:
                attn_metadata_extra_kwargs["formatted_slot_mapping"] = self.formatted_slot_mappings[group_idx]
        elif is_v41_builder:
            # Only query overrides affect SMLA; unrelated model-specific
            # fields must not disable sharing of batch coordinates or RoPE.
            smla_override = bool(
                {"replay_start", "replay_max_seq_len", "replay_seq_lens", "ori_sparse_indices", "num_query_heads"}
                & attn_metadata_extra_kwargs.keys()
            )
            attn_metadata_extra_kwargs.update(
                num_actual_reqs=self.num_actual_reqs,
                skip_ring_state_update=self.skip_ring_state_update,
                common_v41_metadata=group_shared_metadata,
                common_v41_batch_metadata=self.common_v41_batch_metadata,
                v41_prefill_override=group_prefill_override,
                v41_smla_override=smla_override,
                # Upstream capture prepares metadata with runtime mode
                # NONE and for_cudagraph_capture=True. Keep V4.1 indexer
                # branches in the graph even for a short dummy sequence.
                full_graph_mode=self.full_graph_mode or self.for_cudagraph_capture,
            )
        elif not self.for_cudagraph_capture and isinstance(attn_metadata_builder, GDNAttentionMetadataBuilder):
            attn_metadata_extra_kwargs["num_actual_reqs"] = self.num_actual_reqs

        return metadata_variants

    def record_after_group_build(self, attn_metadata_builder: Any) -> None:
        if isinstance(attn_metadata_builder, AscendDSAMetadataBuilder):
            # Preserve sharing even if a builder replaces one of the
            # dictionaries while constructing its metadata.
            self.common_ratio_to_sas_metadata = getattr(
                attn_metadata_builder,
                "common_ratio_to_sas_metadata",
                self.common_ratio_to_sas_metadata,
            )
