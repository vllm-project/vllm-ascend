# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/attn_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend V2 attention spec discovery, state selection, and metadata construction."""

import sys
import types
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import vllm.v1.worker.gpu.spec_decode.speculator as _speculator
from vllm.config import (
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
)
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup, customize_attention_spec

import vllm_ascend.worker.utils as _worker_utils
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_spec
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
from vllm_ascend.attention.dsa_v1 import format_dsa_turboquant_slot_mappings
from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, prepare_dsa_v41_group_metadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.models.qwen4_exp.cache_config import prepare_qsa_group_metadata
from vllm_ascend.models.step5.cache_config import is_step5_summary_layer
from vllm_ascend.utils import is_c8_mxfp_kv_quant, vllm_version_is

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig
    from vllm.v1.worker.utils import customize_layer_config

    from vllm_ascend.core.kv_cache_compat import bridge_attention_layout


_SKIP_RING_STATE_UPDATE: ContextVar[bool] = ContextVar("_SKIP_RING_STATE_UPDATE", default=False)


@contextmanager
def skip_ring_state_update(enabled: bool):
    """Scope dummy runs that must not touch V4.1 compressor ring state."""
    token = _SKIP_RING_STATE_UPDATE.set(enabled)
    try:
        yield
    finally:
        _SKIP_RING_STATE_UPDATE.reset(token)


def ring_state_update_skipped() -> bool:
    return _SKIP_RING_STATE_UPDATE.get()


def _align_hybrid_attention_page_sizes(kv_cache_specs: dict[str, KVCacheSpec], minimum_page_size: int = 0) -> None:
    """Align dense K/V segments before padding a shared Attention/Mamba pool."""
    if any(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in kv_cache_specs.values()):
        return
    attention_specs = {
        name: spec
        for name, spec in kv_cache_specs.items()
        if type(spec) in (FullAttentionSpec, SlidingWindowSpec) and not is_step5_summary_layer(name)
    }
    if not attention_specs:
        return
    reference = max(attention_specs.values(), key=lambda spec: spec.real_page_size_bytes)
    page_size = reference.real_page_size_bytes
    for layer_name, spec in attention_specs.items():
        if spec.head_size * reference.head_size_v != reference.head_size * spec.head_size_v:
            raise ValueError(
                f"Cannot align hybrid attention K/V pages for {layer_name}: "
                "the shared contiguous cache requires matching K/V size ratios."
            )
        if page_size % spec.real_page_size_bytes == 0 and (ratio := page_size // spec.real_page_size_bytes) > 1:
            kv_cache_specs[layer_name] = replace(
                spec,
                block_size=spec.block_size * ratio,
                page_size_padded=max(spec.page_size_padded, page_size) if spec.page_size_padded is not None else None,
            )


def get_kv_cache_spec(vllm_config: VllmConfig) -> dict[str, KVCacheSpec]:
    """Build Ascend-specific KV cache specs for v2 worker patching."""
    return _collect_cache_layouts(vllm_config)[0]


if not vllm_version_is("0.34.0"):

    def get_kv_cache_layer_configs(vllm_config: VllmConfig) -> dict[str, KVCacheLayerConfig]:
        layouts, configs = _collect_cache_layouts(vllm_config)
        return {name: replace(configs[name], spec=spec) for name, spec in layouts.items()}


def _collect_cache_layouts(vllm_config: VllmConfig):
    kv_cache_spec: dict[str, KVCacheSpec] = {}
    configs: dict[str, Any] = {}
    attention_layer_names: list[str] = []
    mamba_specs: dict[str, MambaSpec] = {}
    is_v034 = vllm_version_is("0.34.0")
    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)

    def _module_cache(attn_module: AttentionLayerBase, cfg: VllmConfig):
        if is_v034:
            spec = attn_module.get_kv_cache_spec(cfg)
            return spec, None, isinstance(spec, SlidingWindowSpec)
        cfg_entry = attn_module.get_kv_cache_config(cfg)
        if cfg_entry is None:
            return None, None, False
        return cfg_entry.spec, cfg_entry, issubclass(cfg_entry.manager_cls, SlidingWindowManager)

    for layer_name, attn_module in attn_layers.items():
        if getattr(attn_module, "kv_sharing_target_layer_name", None):
            continue
        spec, config, sliding = _module_cache(attn_module, vllm_config)
        if (
            isinstance(attn_module, Attention)
            and attn_module.is_draft_layer
            and sliding
            and spec is not None
            and spec.page_size_padded is not None
            and spec.page_size_padded < spec.real_page_size_bytes
        ):
            layer_config = copy(vllm_config)
            layer_config.cache_config = copy(vllm_config.cache_config)
            layer_config.cache_config.skip_page_size_padded = None
            spec, config, _ = _module_cache(attn_module, layer_config)
        if spec is None:
            continue

        if is_v034:
            if attn_module.is_draft_layer:
                spec = replace(spec, is_draft=True)
        else:
            assert config is not None
            configs[layer_name] = replace(config, is_draft=config.is_draft or attn_module.is_draft_layer)

        if isinstance(spec, MambaSpec):
            mamba_specs[layer_name] = spec
            continue

        if isinstance(attn_module, MLAAttention) and vllm_config.attention_config.hisparse_config is not None:
            source_layout: dict[str, Any] = {}
            if getattr(attn_module.impl, "enable_sparse_sfa_c8", False):
                from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

                source_layout.update(head_size=C8_ROW_BYTES, dtype=attn_module.impl.c8_cache_dtype)
            kv_cache_spec[layer_name] = replace(
                spec, is_index_group_leader=attn_module.hisparse_cache.runtime.is_group_leader, **source_layout
            )
            continue

        if isinstance(spec, AttentionSpec):
            if is_v034:
                spec = customize_attention_spec(attn_module.get_attn_backend(), spec)
            else:
                config = customize_layer_config(attn_module.get_attn_backend(), configs[layer_name], layer_name)
                configs[layer_name] = config
                spec = config.spec

        full_attention = (
            type(spec) is FullAttentionSpec
            if is_v034
            else type(spec) is AttentionSpec and config.manager_cls is FullAttentionManager
        )
        if full_attention and is_c8_mxfp_kv_quant(vllm_config):
            spec = mxfp_cache_spec(spec)
        if not is_v034:
            spec = bridge_attention_layout(replace(configs[layer_name], spec=spec))
        kv_cache_spec[layer_name] = spec
        if isinstance(spec, AttentionSpec) and getattr(attn_module, "align_kv_cache_with_mamba", True):
            attention_layer_names.append(layer_name)

    if mamba_specs and not any(
        getattr(attn_layers[name], "defer_hybrid_cache_alignment", False) is True for name in mamba_specs
    ):
        if any(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in kv_cache_spec.values()):
            kv_cache_spec.update(mamba_specs)
            return kv_cache_spec, configs
        descriptor_native_attn = any(
            isinstance(kv_cache_spec.get(name), AttentionSpec)
            and getattr(layer.get_attn_backend(), "uses_descriptor_cache_view", False)
            for name, layer in attn_layers.items()
        )
        if descriptor_native_attn:
            target_page_size = max(spec.page_size_bytes for spec in mamba_specs.values())
        else:
            _align_hybrid_attention_page_sizes(kv_cache_spec)
            target_page_size = max(spec.page_size_bytes for spec in (*kv_cache_spec.values(), *mamba_specs.values()))
            for layer_name, spec in mamba_specs.items():
                if spec.page_size_bytes < target_page_size:
                    mamba_specs[layer_name] = replace(spec, page_size_padded=target_page_size)
        for layer_name in attention_layer_names:
            spec = kv_cache_spec[layer_name]
            if spec.page_size_bytes < target_page_size:
                kv_cache_spec[layer_name] = replace(spec, page_size_padded=target_page_size)
    kv_cache_spec.update(mamba_specs)

    if vllm_config.attention_config.hisparse_config is not None:
        from vllm.v1.hisparse.binding import resolve_hisparse_specs

        from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs

        packed_row_bytes = None
        if get_ascend_config().enable_sparse_sfa_c8:
            from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

            packed_row_bytes = C8_ROW_BYTES
        if is_v034:
            kv_cache_spec = resolve_hisparse_specs(vllm_config, kv_cache_spec, attn_layers)
        else:
            configs = resolve_hisparse_specs(
                vllm_config,
                {name: replace(configs[name], spec=spec) for name, spec in kv_cache_spec.items()},
                attn_layers,
            )
            kv_cache_spec = {name: config.spec for name, config in configs.items()}
        kv_cache_spec = align_hisparse_indexer_specs(kv_cache_spec, packed_row_bytes=packed_row_bytes)
    return kv_cache_spec, configs


def _get_parallel_config_for_attn_metadata(attn_groups: list[list[AttentionGroup]]) -> ParallelConfig | None:
    """Use the attention builder's KV layout when no config was passed."""
    for groups in attn_groups:
        for group in groups:
            if (builder_config := getattr(group.get_metadata_builder(0), "vllm_config", None)) is not None:
                return builder_config.parallel_config
    vllm_config = get_current_vllm_config_or_none()
    return vllm_config.parallel_config if vllm_config is not None else None


def initialize_kernel_block_table_buffers(
    attn_groups: Iterable[AttentionGroup], max_num_reqs: int, manager_table_widths: Sequence[int]
) -> None:
    """Reserve Ascend PCP/FIA/encoder mapping capacity before warmup or graph capture."""
    for group in attn_groups:
        if (table := group.kernel_block_table) is None:
            continue
        assert group.kernel_block_size is not None
        required_columns = manager_table_widths[group.kv_cache_group_id] * (
            group.kv_cache_spec.block_size // group.kernel_block_size
        )
        rows, columns = max(table.shape[1], max_num_reqs), max(table.shape[2], required_columns)
        if rows != table.shape[1] or columns != table.shape[2]:
            expanded = table.new_zeros((table.shape[0], rows, columns))
            expanded[:, : table.shape[1], : table.shape[2]].copy_(table)
            group.kernel_block_table = expanded


def build_attn_metadata(
    *,
    attn_groups: list[list[AttentionGroup]],
    num_reqs: int,
    num_actual_reqs: int | None = None,
    num_tokens: int,
    query_start_loc_gpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    max_query_len: int,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    block_tables: Sequence[torch.Tensor],
    slot_mappings: torch.Tensor,
    kv_cache_config: KVCacheConfig,
    dcp_local_seq_lens: torch.Tensor | None = None,
    parallel_config: ParallelConfig | None = None,
    seq_lens_np: np.ndarray | None = None,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    num_computed_tokens_cpu: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    attn_state: Any | None = None,
    graph_pad_size: int = -1,
    num_actual_tokens: int | None = None,
    num_input_tokens: int | None = None,
    is_prefilling: torch.Tensor | None = None,
    pcp_context: "AscendPCPAttentionContext | None" = None,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    for_cudagraph_capture: bool = False,
    causal: bool | torch.Tensor | Mapping[int, bool] = True,
    full_graph_mode: bool = False,
    skip_ring_state_update: bool | None = None,
    req_ids_tensor: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    offload_dummy: bool = False,
    req_topk_buffer_slots: torch.Tensor | None = None,
    req_topk_buffer_active: torch.Tensor | None = None,
    req_topk_buffer_stable_prefixes: torch.Tensor | None = None,
    copy_sfa_draft_index: int | None = None,
    copy_sfa_restore_tails: bool = False,
    draft_layer_names: set[str] | None = None,
    common_metadata_callback=None,
) -> dict[str, Any]:
    """Build attention metadata for Ascend NPUs."""
    if skip_ring_state_update is None:
        skip_ring_state_update = ring_state_update_skipped()
    if seq_lens_np is None:
        seq_lens_np = (
            seq_lens_cpu_upper_bound[:num_reqs].numpy()
            if seq_lens_cpu_upper_bound is not None
            else np.full(num_reqs, max_seq_len, dtype=np.int32)
        )
    seq_lens_cpu = torch.from_numpy(seq_lens_np)[:num_reqs]
    if seq_lens_cpu_upper_bound is None:
        seq_lens_cpu_upper_bound = seq_lens_cpu

    dcp_local_seq_lens_cpu = None
    if dcp_local_seq_lens is not None:
        parallel_config = parallel_config or _get_parallel_config_for_attn_metadata(attn_groups)
        assert parallel_config is not None, "DCP metadata requires an attention builder or vLLM parallel config."
        dcp_local_seq_lens_cpu = get_dcp_local_seq_lens(
            seq_lens_cpu,
            dcp_size=parallel_config.decode_context_parallel_size,
            dcp_rank=get_dcp_group().rank_in_group,
            cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
        )

    num_actual_tokens = num_tokens if num_actual_tokens is None else num_actual_tokens
    num_input_tokens = num_tokens if num_input_tokens is None else num_input_tokens
    num_actual_reqs = num_reqs if num_actual_reqs is None else num_actual_reqs
    if positions is None:
        positions = torch.zeros(num_input_tokens, dtype=torch.int64, device=query_start_loc_gpu.device)

    attn_metadata: dict[str, Any] = {}
    step_metadata_builders: list[tuple[list[str], Any]] = []
    step_state: dict[str, Any] = {}
    kv_cache_groups = kv_cache_config.kv_cache_groups
    formatted_slot_mappings = format_dsa_turboquant_slot_mappings(
        attn_groups, kv_cache_groups, slot_mappings, num_input_tokens, get_plan_fn=get_dsa_attn_kv_plan
    )
    for i in range(len(kv_cache_groups)):
        if not attn_groups[i]:
            continue
        group_causal = causal if isinstance(causal, (bool, torch.Tensor)) else causal.get(i, True)
        group_shared_metadata: dict[str, Any] = {}
        common_extra = (
            model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs)
            if model_specific_attn_metadata is not None
            else {}
        )
        group_prefill_override = "is_prefilling" in common_extra
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            seq_lens=seq_lens[:num_reqs],
            num_reqs=num_reqs,
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            block_table_tensor=block_tables[i],
            slot_mapping=slot_mappings[i],
            positions=positions,
            attn_state=attn_state,
            graph_pad_size=graph_pad_size,
            num_input_tokens=num_input_tokens,
            is_prefilling=common_extra.pop("is_prefilling", is_prefilling),
            max_seq_len=max_seq_len,
            causal=group_causal,
            req_ids_tensor=req_ids_tensor,
            token_to_req=token_to_req,
            offload_dummy=offload_dummy,
            req_topk_buffer_slots=req_topk_buffer_slots,
            req_topk_buffer_active=req_topk_buffer_active,
            req_topk_buffer_stable_prefixes=req_topk_buffer_stable_prefixes,
            copy_sfa_draft_index=copy_sfa_draft_index,
            copy_sfa_restore_tails=copy_sfa_restore_tails,
            dcp_local_seq_lens=dcp_local_seq_lens,
            dcp_local_seq_lens_cpu=dcp_local_seq_lens_cpu,
            pcp_context=pcp_context,
            pcp_cache_group_idx=i if pcp_context is not None else None,
            **common_extra,
        )
        if common_metadata_callback is not None:
            common_metadata_callback(i, common_attn_metadata)

        for attn_group in attn_groups[i]:
            attn_metadata_builder = attn_group.get_metadata_builder(0)
            if callable(getattr(attn_metadata_builder, "prepare_step_metadata", None)):
                step_metadata_builders.append((attn_group.layer_names, attn_metadata_builder))
            attn_metadata_extra_kwargs = (
                model_specific_attn_metadata.get_extra_attn_kwargs(attn_metadata_builder, num_reqs)
                if not for_cudagraph_capture and model_specific_attn_metadata is not None
                else {}
            )
            group_kwargs = dict(
                group_idx=i,
                attn_group=attn_group,
                common_attn_metadata=common_attn_metadata,
                attn_metadata_extra_kwargs=attn_metadata_extra_kwargs,
                step_state=step_state,
                group_shared_metadata=group_shared_metadata,
                group_prefill_override=group_prefill_override,
                num_actual_reqs=num_actual_reqs,
                skip_ring_state_update=skip_ring_state_update,
                full_graph_mode=full_graph_mode,
                for_cudagraph_capture=for_cudagraph_capture,
                draft_layer_names=draft_layer_names,
                formatted_slot_mappings=formatted_slot_mappings,
            )
            prepare_group = getattr(attn_metadata_builder, "prepare_group_metadata", None)
            if callable(prepare_group):
                metadata_variants = prepare_group(**group_kwargs)
            elif isinstance(attn_metadata_builder, AscendDSAV41MetadataBuilder):
                metadata_variants = prepare_dsa_v41_group_metadata(**group_kwargs)
            else:
                if not for_cudagraph_capture and isinstance(attn_metadata_builder, GDNAttentionMetadataBuilder):
                    attn_metadata_extra_kwargs["num_actual_reqs"] = num_actual_reqs
                metadata_variants = prepare_qsa_group_metadata(
                    attn_group,
                    attn_metadata_builder,
                    common_attn_metadata,
                    num_reqs=num_reqs,
                    num_actual_reqs=num_actual_reqs,
                    num_actual_tokens=num_actual_tokens,
                    num_input_tokens=num_input_tokens,
                    pcp_context=pcp_context,
                    full_graph_mode=full_graph_mode,
                    for_cudagraph_capture=for_cudagraph_capture,
                )
            group_pcp_context = pcp_context.for_attention_group(attn_group) if pcp_context is not None else None
            after_build = getattr(attn_metadata_builder, "record_after_group_build", None)
            for variant_names, variant_common in metadata_variants:
                if group_pcp_context is not pcp_context:
                    variant_common = replace(variant_common, pcp_context=group_pcp_context)
                if for_cudagraph_capture:
                    metadata = attn_metadata_builder.build_for_cudagraph_capture(
                        attn_group._with_kernel_block_table(variant_common), **attn_metadata_extra_kwargs
                    )
                else:
                    metadata = attn_group.build_metadata(
                        common_prefix_len=0, common_attn_metadata=variant_common, **attn_metadata_extra_kwargs
                    )
                if callable(after_build):
                    after_build(step_state)
                for layer_name in variant_names:
                    attn_metadata[layer_name] = metadata
    if step_metadata_builders:
        rows = min(num_actual_tokens, int(query_start_loc_cpu[num_actual_reqs]))
        prepared_metadata_ids: set[int] = set()
        for layer_names, builder in step_metadata_builders:
            builder.prepare_step_metadata(attn_metadata, layer_names, rows, prepared_metadata_ids)
    return attn_metadata


def build_attn_state(
    vllm_config: VllmConfig,
    seq_lens_np: np.ndarray,
    num_reqs,
    num_scheduled_tokens,
    num_valid_tokens,
    kv_cache_config: KVCacheConfig | None = None,
):
    """Build attention state for Ascend attention backends."""
    if vllm_config.model_config.runner_type == "pooling":
        if kv_cache_config is None:
            raise RuntimeError("Pooling attention state requires KVCacheConfig.")
        return (
            AscendAttentionState.PrefillCacheHit
            if kv_cache_config.kv_cache_groups
            else AscendAttentionState.PrefillNoCache
        )
    if np.array_equal(seq_lens_np[:num_reqs], num_scheduled_tokens):
        return AscendAttentionState.PrefillNoCache
    if np.all(num_scheduled_tokens == 1):
        return AscendAttentionState.DecodeOnly
    if np.all(num_valid_tokens == 1) or vllm_config.scheduler_config.enable_chunked_prefill:
        return AscendAttentionState.ChunkedPrefill
    return AscendAttentionState.PrefillCacheHit


_BUILD_ATTN_METADATA_MODULE = _speculator


@contextmanager
def build_attn_metadata_wrapper():
    """Context manager to override attention metadata building for Ascend NPUs."""
    original_func = _BUILD_ATTN_METADATA_MODULE.build_attn_metadata
    try:
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = build_attn_metadata
        yield
    finally:
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = original_func


@contextmanager
def build_attn_metadata_factory(
    positions,
    pad,
    is_prefilling,
    seq_lens_cpu=None,
    *,
    attn_state=None,
    parallel_config=None,
    offload_kwargs=None,
):
    """Wrap build_attn_metadata with Ascend draft-model context inside build_attn_metadata_wrapper()."""
    raw = _BUILD_ATTN_METADATA_MODULE.build_attn_metadata

    def build_attn_metadata(*args, **kwargs):
        kwargs["positions"] = positions[:pad]
        kwargs["is_prefilling"] = is_prefilling
        kwargs["attn_state"] = attn_state
        kwargs["parallel_config"] = parallel_config
        if seq_lens_cpu is not None:
            kwargs["seq_lens_np"] = seq_lens_cpu.numpy()
        if offload_kwargs is not None:
            kwargs.update(offload_kwargs)
        return raw(*args, **kwargs)

    try:
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = build_attn_metadata
        yield
    finally:
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = raw


# Re-export worker KV cache symbols and mirror test monkeypatches onto worker.utils.
for _attr in dir(_worker_utils):
    if not _attr.startswith("__") and _attr not in globals():
        globals()[_attr] = getattr(_worker_utils, _attr)


class _AttnUtilsModule(types.ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if not name.startswith("__") and hasattr(_worker_utils, name):
            setattr(_worker_utils, name, value)


sys.modules[__name__].__class__ = _AttnUtilsModule
