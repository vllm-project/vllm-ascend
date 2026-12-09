# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/attn_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


import math
from collections.abc import Callable, Iterable, Mapping, Sequence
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
    get_current_vllm_config,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.distributed import get_dcp_group, get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup, customize_attention_spec, select_common_block_size

from vllm_ascend.ascend_config import KVPPConfig, get_ascend_config
from vllm_ascend.attention.attention_c8_mxfp import (
    mxfp_cache_spec,
    mxfp_cache_views_for_spec,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
from vllm_ascend.attention.dsa_v1 import format_dsa_turboquant_slot_mappings
from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, prepare_dsa_v41_group_metadata
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    requires_contiguous_pa_kv_cache,
    supports_strided_mla_cache,
    use_component_major_mla_pd_layout,
)
from vllm_ascend.core.kv_cache_compat import (
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    SlidingWindowSpec,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_config_builder import (
    allocate_shared_attention_kv_cache,  # noqa: F401
    can_share_full_and_sliding_kv_cache,  # noqa: F401
    requires_model_hybrid_backing,
    try_allocate_shared_attention_kv_cache,
    uses_gated_unified_kv_cache,
    uses_unconditional_unified_kv_cache,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    get_kv_cache_compression_ratio,
    requires_padded_page_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    allocate_cache_backing,
    get_layerwise_reuse_layout,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    allocate_kv_cache_tensors_for_sparse_kv_offload,
    reshape_kv_cache_tensors_for_sparse_kv_offload,
)
from vllm_ascend.models.glm5next.cache_views import (
    allocate_glm5next_kpool_tail_tensor,
    reshape_glm5next_kv_cache_layer,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    allocate_qwen4_kv_cache,
    build_qwen4_kv_cache_layout,
    prepare_qsa_group_metadata,
    reshape_qwen4_kv_cache_layer,
)
from vllm_ascend.models.step5.cache_config import (
    allocate_step_kv_cache_tensor,
    is_step5_summary_layer,
    is_step_model_config,
    reshape_step5_aux_kv_cache,
)
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import (
    calc_split_factor,
    enable_sfa,
    get_kv_cache_tensor_layers,
    is_c8_mxfp_kv_quant,
    is_hidden_state_cache_spec,
    kv_cache_spec_uses_packed_sfa_main_cache,
    vllm_version_is,
)
from vllm_ascend.worker.kvpp_cache import allocate_kvpp_cache
from vllm_ascend.worker.utils import (
    get_single_raw_mla_backing,
    make_page_strided_cache_view,
    row_major_strides,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig
    from vllm.v1.worker.utils import customize_layer_config

    from vllm_ascend.core.kv_cache_compat import bridge_attention_layout


# MRV2's upstream _dummy_run drops runner-specific kwargs such as``skip_gdn_state_update``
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
        # Paired SFA has two physical page classes. Row byte ratios must never
        # change the logical token ownership or checkpoint granularity.
        return
    # MLA and compressed-cache subclasses manage their own storage layouts.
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
        if page_size % spec.real_page_size_bytes:
            # Keep the logical block size and let the caller pad the physical page.
            continue
        ratio = page_size // spec.real_page_size_bytes
        if ratio > 1:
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
            # The draft must fit one kernel block; target padding can be smaller.
            layer_config = copy(vllm_config)
            layer_config.cache_config = copy(vllm_config.cache_config)
            layer_config.cache_config.skip_page_size_padded = None
            spec, config, _ = _module_cache(attn_module, layer_config)
        if spec is None:
            continue

        # Apply the upstream draft ownership tag before Ascend rebuilds MLA specs.
        if is_v034:
            if attn_module.is_draft_layer:
                spec = replace(spec, is_draft=True)
        else:
            assert config is not None
            configs[layer_name] = replace(config, is_draft=config.is_draft or attn_module.is_draft_layer)

        if isinstance(spec, MambaSpec):
            # Keep Mamba groups after attention groups for stable graph parameter updates.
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
    # Draft graph capture has no current vLLM config, but its attention
    # builders retain the draft config used to create their KV layout.
    for groups in attn_groups:
        for group in groups:
            builder_config = getattr(group.get_metadata_builder(0), "vllm_config", None)
            if builder_config is not None:
                return builder_config.parallel_config

    vllm_config = get_current_vllm_config_or_none()
    return vllm_config.parallel_config if vllm_config is not None else None


def initialize_kernel_block_table_buffers(
    attn_groups: Iterable[AttentionGroup], max_num_reqs: int, manager_table_widths: Sequence[int]
) -> None:
    """Reserve Ascend mapping capacity before warmup or graph capture.

    Upstream sizes Group mappings for scheduler requests. PCP can expose two
    local rows per request, and FIA can append a padding request. Reallocate
    once during initialization so mapping never resizes graph-owned storage.
    Use actual manager-table widths because encoder tables can be wider than
    the decoder-based allocation made by AttentionGroup.
    """
    for group in attn_groups:
        table = group.kernel_block_table
        if table is None:
            continue
        assert group.kernel_block_size is not None
        blocks_per_manager = group.kv_cache_spec.block_size // group.kernel_block_size
        required_columns = manager_table_widths[group.kv_cache_group_id] * blocks_per_manager
        rows = max(table.shape[1], max_num_reqs)
        columns = max(table.shape[2], required_columns)
        if rows == table.shape[1] and columns == table.shape[2]:
            continue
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
    # extra attributes for ascend npus.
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
        if parallel_config is None:
            parallel_config = _get_parallel_config_for_attn_metadata(attn_groups)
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
        attn_groups,
        kv_cache_groups,
        slot_mappings,
        num_input_tokens,
        get_plan_fn=get_dsa_attn_kv_plan,
    )
    for i, kv_cache_spec in enumerate(kv_cache_groups):
        # Resident/hot storage groups have no Attention metadata consumer.
        if not attn_groups[i]:
            continue
        block_table = block_tables[i]
        slot_mapping = slot_mappings[i]
        group_causal = causal if isinstance(causal, (bool, torch.Tensor)) else causal.get(i, True)
        group_shared_metadata: dict[str, Any] = {}

        common_attn_metadata_extra_kwargs = (
            model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs)
            if model_specific_attn_metadata is not None
            else {}
        )
        group_prefill_override = "is_prefilling" in common_attn_metadata_extra_kwargs
        common_is_prefilling = common_attn_metadata_extra_kwargs.pop(
            "is_prefilling",
            is_prefilling,
        )
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            seq_lens=seq_lens[:num_reqs],
            num_reqs=num_reqs,
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            positions=positions,
            attn_state=attn_state,
            graph_pad_size=graph_pad_size,
            num_input_tokens=num_input_tokens,
            is_prefilling=common_is_prefilling,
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
            **common_attn_metadata_extra_kwargs,
        )
        if common_metadata_callback is not None:
            common_metadata_callback(i, common_attn_metadata)

        for attn_group in attn_groups[i]:
            attn_metadata_builder = attn_group.get_metadata_builder(0)
            if callable(getattr(attn_metadata_builder, "prepare_step_metadata", None)):
                step_metadata_builders.append((attn_group.layer_names, attn_metadata_builder))
            attn_metadata_extra_kwargs = (
                model_specific_attn_metadata.get_extra_attn_kwargs(
                    attn_metadata_builder,
                    num_reqs,
                )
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
            # Map manager block IDs to this AttentionGroup's kernel blocks
            # before building metadata for either execution or graph capture.
            group_pcp_context = pcp_context.for_attention_group(attn_group) if pcp_context is not None else None
            after_build = getattr(attn_metadata_builder, "record_after_group_build", None)
            for variant_names, variant_common in metadata_variants:
                if group_pcp_context is not pcp_context:
                    variant_common = replace(variant_common, pcp_context=group_pcp_context)
                if for_cudagraph_capture:
                    metadata = attn_metadata_builder.build_for_cudagraph_capture(
                        attn_group._with_kernel_block_table(variant_common),
                        **attn_metadata_extra_kwargs,
                    )
                else:
                    metadata = attn_group.build_metadata(
                        common_prefix_len=0,
                        common_attn_metadata=variant_common,
                        **attn_metadata_extra_kwargs,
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
    """Build attention state for npu's attention backend."""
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


def _get_layer_kv_cache_specs(kv_cache_config: KVCacheConfig) -> dict[str, KVCacheSpec]:
    return {
        name: spec for group in kv_cache_config.kv_cache_groups for name, spec in get_group_layer_layouts(group).items()
    }


def _get_attention_kv_cache_dims(
    layer_name: str,
    kv_cache_spec: AttentionSpec,
) -> tuple[int, int]:
    if isinstance(kv_cache_spec, AscendMLAAttentionSpec):
        attn_layers = get_layers_from_vllm_config(get_current_vllm_config(), AttentionLayerBase, [layer_name])
        attn_layer = attn_layers[layer_name]
        if not isinstance(attn_layer, MLAAttention):
            raise TypeError(f"Expected an MLAAttention layer for {layer_name}, got {type(attn_layer).__name__}.")
        return attn_layer.kv_lora_rank, attn_layer.qk_rope_head_dim

    head_size_v = getattr(kv_cache_spec, "head_size_v", kv_cache_spec.head_size)
    return kv_cache_spec.head_size, head_size_v


def _reshape_combined_mla_kv_cache(
    raw_cache: torch.Tensor,
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    dtype: torch.dtype,
    page_stride_bytes: int,
    num_blocks_per_kv_block: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place both MLA components in each page's kernel slots, preserving shared-pool page addresses."""
    if len(k_shape) != 4 or len(v_shape) != 4 or k_shape[:3] != v_shape[:3]:
        raise ValueError("Combined MLA cache components must have matching block/token/head dimensions.")
    dtype_size = get_dtype_size(dtype)
    if num_blocks_per_kv_block < 1:
        raise ValueError("Combined MLA cache requires a positive kernel-block ratio.")
    if page_stride_bytes <= 0 or page_stride_bytes % (num_blocks_per_kv_block * dtype_size):
        raise ValueError("Combined MLA pages must split into dtype-aligned kernel slots.")
    slot_stride_bytes = page_stride_bytes // num_blocks_per_kv_block
    k_block_bytes = math.prod(k_shape[1:]) * dtype_size
    v_block_bytes = math.prod(v_shape[1:]) * dtype_size
    if k_block_bytes + v_block_bytes > slot_stride_bytes:
        raise ValueError("Combined MLA kernel slot is smaller than its K/V components.")
    if k_shape[0] * slot_stride_bytes > raw_cache.numel() * raw_cache.element_size():
        raise ValueError("Combined MLA kernel slots exceed the layer's raw cache slice.")
    storage_offset_bytes = raw_cache.storage_offset() * raw_cache.element_size()
    if storage_offset_bytes % dtype_size:
        raise ValueError("Combined MLA raw cache offset must be dtype-aligned.")
    typed_cache = raw_cache.view(dtype)
    return tuple(  # type: ignore[return-value]
        torch.as_strided(
            typed_cache,
            size=shape,
            stride=(slot_stride_bytes // dtype_size, *(math.prod(shape[d + 1 :]) for d in range(1, len(shape)))),
            storage_offset=(storage_offset_bytes + offset_bytes) // dtype_size,
        )
        for shape, offset_bytes in ((k_shape, 0), (v_shape, k_block_bytes))
    )


def _reshape_combined_attention_kv_cache(
    raw_cache: torch.Tensor,
    kv_cache_shape: tuple[int, ...],
    dtype: torch.dtype,
    page_stride_bytes: int,
    num_blocks_per_kv_block: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create block-strided K/V views over padded physical pages."""
    if len(kv_cache_shape) != 5 or kv_cache_shape[0] != 2:
        raise ValueError("Combined Attention cache must have shape [K/V, blocks, block_size, heads, dim].")
    dtype_size = get_dtype_size(dtype)
    if page_stride_bytes % dtype_size:
        raise ValueError("Physical Attention page is not aligned to its dtype.")

    hidden_size = math.prod(kv_cache_shape[2:])
    if num_blocks_per_kv_block < 1:
        raise ValueError("The number of kernel blocks per KV block must be positive.")
    if page_stride_bytes % (num_blocks_per_kv_block * dtype_size):
        raise ValueError("Padded combined Attention pages must split into dtype-aligned kernel blocks.")
    kernel_stride_bytes = page_stride_bytes // num_blocks_per_kv_block
    if kernel_stride_bytes < 2 * hidden_size * dtype_size:
        raise ValueError("Physical Attention page is too small for its kernel blocks.")
    combined_cache = torch.as_strided(
        raw_cache.view(dtype),
        size=kv_cache_shape,
        stride=(
            hidden_size,
            kernel_stride_bytes // dtype_size,
            *row_major_strides(kv_cache_shape)[2:],
        ),
    )
    return combined_cache[0], combined_cache[1]


def _align_memory(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    data_ptr = tensor.data_ptr()
    aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
    offset = (aligned_addr - data_ptr) // tensor.element_size()
    return tensor[int(offset) :]


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _allocate_int8_cache_tensor(
    numel: int,
    alignment: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate an int8 raw cache tensor, aligned to `alignment` when KV transfer is active."""
    if numel <= 0:
        raise ValueError(f"Invalid cache tensor size: {numel}")
    if get_current_vllm_config().kv_transfer_config is None:
        return torch.zeros(numel, dtype=torch.int8, device=device)
    raw_tensor = torch.zeros(numel + alignment, dtype=torch.int8, device=device)
    return _align_memory(raw_tensor, alignment)[:numel]


def _uses_single_raw_mla_cache(
    vllm_config: VllmConfig,
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
) -> bool:
    """Whether an MLA layer uses the Ascend single raw backing protocol."""
    if (
        not isinstance(kv_cache_spec, AscendMLAAttentionSpec)
        or not kv_cache_spec.supports_single_raw_backing
        or not use_component_major_mla_pd_layout(vllm_config)
    ):
        return False
    attn_module = get_layers_from_vllm_config(vllm_config, AttentionLayerBase, [layer_name]).get(layer_name)
    if not isinstance(attn_module, MLAAttention) or getattr(attn_module, "indexer", None) is not None:
        return False
    impl = getattr(attn_module, "impl", None)
    if getattr(impl, "use_pcp", False) or getattr(impl, "is_pcp_decode_sharded", False):
        return False
    if getattr(impl, "use_flashmla", False):
        return True
    return not enable_sfa(vllm_config) and supports_strided_mla_cache(vllm_config, attn_module, kv_cache_spec)


def _allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    shared_layers: dict[str, str],
    device: torch.device,
) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
    """Allocate raw KV cache tensors or K/V pairs indexed by layer name."""
    vllm_config = get_current_vllm_config()
    if KVPPConfig.from_vllm_config(vllm_config).size > 1:
        caches = allocate_kvpp_cache(vllm_config, kv_cache_config, device)
        specs = _get_layer_kv_cache_specs(kv_cache_config)
        return {
            name: parts if isinstance(specs[name], AscendSFAIndexerCacheSpec) or len(parts) > 1 else parts[0]
            for name, parts in caches.items()
        }
    kv_cache_raw_tensors: dict[str, Any] = {}
    alignment = KV_CACHE_BUFFER_ALIGNMENT
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config)

    def allocate_fn(size: int) -> torch.Tensor:
        return _allocate_int8_cache_tensor(size, alignment, device)

    def split_kv_sizes(
        name: str, spec: AttentionSpec, total_bytes: int, *, use_fa_quant: bool = True
    ) -> tuple[int, int]:
        k_dim, v_dim = _get_attention_kv_cache_dims(name, spec)
        k_factor, v_factor = (
            vllm_config.quant_config.get_kv_quant_split_factor(name, [k_dim, v_dim])
            if use_fa_quant and enable_fa_quant(vllm_config)
            else calc_split_factor([k_dim, v_dim])
        )
        return int(total_bytes // k_factor), int(total_bytes // v_factor)

    reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
    if reuse_layout is not None:
        return allocate_cache_backing(
            kv_cache_config,
            layer_kv_cache_spec,
            allocate_fn,
            reuse_layout.cache_view_sizes,
        )

    attn_layers: dict[str, AttentionLayerBase] | None = None
    shared_allocated = try_allocate_shared_attention_kv_cache(
        vllm_config,
        kv_cache_config,
        layer_kv_cache_spec,
        allocate_fn,
        sfa_enabled=enable_sfa(vllm_config),
    )
    if shared_allocated is not None:
        return shared_allocated
    if requires_padded_page_layout(layer_kv_cache_spec.values()) and any(
        d.layer_stride == 0 for d in kv_cache_config.kv_cache_tensors
    ):
        slot_layers: set[str] = set()
        for descriptor in kv_cache_config.kv_cache_tensors:
            names = get_kv_cache_tensor_layers(descriptor)
            if (
                not names
                or descriptor.offset != 0
                or descriptor.layer_stride != 0
                or descriptor.block_stride <= 0
                or descriptor.size != kv_cache_config.num_blocks * descriptor.block_stride
                or any(layer_kv_cache_spec[name].page_size_bytes != descriptor.block_stride for name in names)
            ):
                raise ValueError("Invalid padded shared-slot KV cache descriptor geometry.")
            slot_layers.update(names)
        if layer_kv_cache_spec.keys() != (slot_layers | shared_layers.keys()):
            raise ValueError("Padded shared-slot KV cache descriptors must cover every cache spec.")

        for descriptor in kv_cache_config.kv_cache_tensors:
            backing = allocate_fn(descriptor.size)
            for name in get_kv_cache_tensor_layers(descriptor):
                kv_cache_raw_tensors[name] = backing
        return kv_cache_raw_tensors

    use_hybrid_layout = any(isinstance(s, MambaSpec) for s in layer_kv_cache_spec.values()) and any(
        isinstance(s, AttentionSpec) for s in layer_kv_cache_spec.values()
    )
    qwen4_allocated = allocate_qwen4_kv_cache(kv_cache_config, allocate_fn)
    if qwen4_allocated is not None:
        return qwen4_allocated

    hybrid_backing: torch.Tensor | None = None
    step_backings: dict[int, torch.Tensor] | None = {} if is_step_model_config(vllm_config) else None
    if use_hybrid_layout or requires_model_hybrid_backing(vllm_config):
        hybrid_backing = allocate_fn(kv_cache_config.kv_cache_tensors[0].size)

    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        shared_names = get_kv_cache_tensor_layers(kv_cache_tensor)
        if not shared_names:
            continue

        kpool_tail_allocated = allocate_glm5next_kpool_tail_tensor(
            kv_cache_tensor,
            shared_names,
            layer_kv_cache_spec,
            allocate_fn,
        )
        if kpool_tail_allocated is not None:
            kv_cache_raw_tensors.update(kpool_tail_allocated)
            continue

        example_layer_name = shared_names[0]
        example_spec = layer_kv_cache_spec[example_layer_name]
        has_hidden_state = any(is_hidden_state_cache_spec(layer_kv_cache_spec[ln]) for ln in shared_names)

        if not has_hidden_state and step_backings is not None:
            kv_cache_raw_tensors.update(
                allocate_step_kv_cache_tensor(
                    kv_cache_tensor,
                    shared_names,
                    layer_kv_cache_spec,
                    kv_cache_config,
                    step_backings,
                    allocate_fn,
                )
            )
            continue

        if has_hidden_state or hybrid_backing is not None:
            for layer_idx, layer_name in enumerate(shared_names):
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if is_hidden_state_cache_spec(layer_spec) or hybrid_backing is None:
                    kv_cache_raw_tensors[layer_name] = allocate_fn(layer_size)
                else:
                    start = kv_cache_tensor.offset + layer_idx * kv_cache_tensor.layer_stride
                    end = start + layer_size
                    if has_hidden_state and end > hybrid_backing.numel():
                        raise ValueError(f"Hybrid KV cache view for {layer_name} exceeds the backing allocation.")
                    kv_cache_raw_tensors[layer_name] = hybrid_backing[start:end]
            continue

        if any(isinstance(layer_kv_cache_spec[name], MambaSpec) for name in shared_names) or use_hybrid_layout:
            tensor = allocate_fn(kv_cache_tensor.size)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = tensor
            continue
        assert isinstance(example_spec, AttentionSpec)

        if isinstance(example_spec, AscendSFAIndexerCacheSpec):
            base_elems = (
                kv_cache_config.num_blocks
                * example_spec.sfa_dcp_replicated_indexer_size
                * example_spec.block_size
                * example_spec.num_kv_heads
            )
            k_tensor_size = base_elems * example_spec.head_size * get_dtype_size(example_spec.dtype)
            if example_spec.scale_dim:
                scale_elem = get_dtype_size(example_spec.scale_dtype)
                scale_tensor_size = base_elems * example_spec.scale_dim * scale_elem
                scale_offset = _align_up(k_tensor_size, scale_elem)
                for layer_name_inner in shared_names:
                    raw = allocate_fn(scale_offset + scale_tensor_size)
                    kv_cache_raw_tensors[layer_name_inner] = (
                        raw[:k_tensor_size],
                        raw[scale_offset : scale_offset + scale_tensor_size],
                    )
            else:
                for layer_name_inner in shared_names:
                    kv_cache_raw_tensors[layer_name_inner] = (allocate_fn(k_tensor_size),)
            continue

        if all(
            _uses_single_raw_mla_cache(vllm_config, layer_name, layer_kv_cache_spec[layer_name])
            for layer_name in shared_names
        ):
            for layer_name in shared_names:
                raw_size = kv_cache_config.num_blocks * layer_kv_cache_spec[layer_name].page_size_bytes
                kv_cache_raw_tensors[layer_name] = (allocate_fn(raw_size),)
            continue

        kv_cache_tensor_size = kv_cache_config.num_blocks * example_spec.page_size_bytes
        if getattr(example_spec, "store_on_host", False):
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                if not getattr(layer_spec, "store_on_host", False):
                    raise ValueError("Sparse KV offload cannot share a cache allocation with device-resident layers")
                k_size, v_size = split_kv_sizes(
                    layer_name,
                    layer_spec,
                    kv_cache_config.num_blocks * layer_spec.page_size_bytes,
                    use_fa_quant=False,
                )
                kv_cache_raw_tensors[layer_name] = allocate_kv_cache_tensors_for_sparse_kv_offload(
                    k_size,
                    v_size,
                    alignment,
                    get_tensor_model_parallel_rank(),
                    get_ascend_config().sparse_kv_offload_config.keep_device_kv_cache,
                    lambda size, align: _allocate_int8_cache_tensor(size, align, device),
                )
        elif enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(example_spec):
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = allocate_fn(kv_cache_tensor_size)
        elif type(example_spec) is FullAttentionSpec and not enable_sfa(vllm_config):
            use_dcp = getattr(getattr(vllm_config, "parallel_config", None), "decode_context_parallel_size", 1) > 1
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if type(layer_spec) is not FullAttentionSpec or is_c8_mxfp_kv_quant(vllm_config):
                    kv_cache_raw_tensors[layer_name] = allocate_fn(layer_size)
                    continue
                if attn_layers is None:
                    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
                layer = attn_layers.get(layer_name)
                backend = layer.get_attn_backend() if layer is not None else None
                if (
                    (backend is None or not backend.is_sparse())
                    and not use_dcp
                    and not requires_contiguous_pa_kv_cache(layer, vllm_config, layer_spec)
                ):
                    kv_cache_raw_tensors[layer_name] = allocate_fn(layer_size)
                    continue
                if layer_spec.page_size_bytes != layer_spec.real_page_size_bytes:
                    raise ValueError(
                        f"Sparse Attention backend for {layer_name} requires "
                        "unpadded FullAttention pages for contiguous K/V cache."
                    )
                k_size, v_size = split_kv_sizes(layer_name, layer_spec, layer_size)
                kv_cache_raw_tensors[layer_name] = (allocate_fn(k_size), allocate_fn(v_size))
        else:
            k_size, v_size = split_kv_sizes(example_layer_name, example_spec, kv_cache_tensor_size)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = (allocate_fn(k_size), allocate_fn(v_size))

    layer_names = {layer_name for group in kv_cache_config.kv_cache_groups for layer_name in group.layer_names}
    assert layer_names == (kv_cache_raw_tensors.keys() | shared_layers.keys()), (
        "Some layers are not correctly initialized"
    )
    return kv_cache_raw_tensors


def _get_cache_attention_groups(
    kv_cache_config: KVCacheConfig,
    attn_layers: Mapping[str, AttentionLayerBase],
    shared_layers: Mapping[str, str],
    kernel_block_sizes: Sequence[int] = (),
) -> list[AttentionGroup]:
    """Resolve each cache owner's backend and spec without changing placement."""
    attn_groups: list[AttentionGroup] = []
    for group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
        group_map: dict[tuple[str, KVCacheSpec, int], AttentionGroup] = {}
        group_order: list[tuple[str, KVCacheSpec, int]] = []
        for layer_name, layer_spec in get_group_layer_layouts(kv_cache_group, excluded_layers=shared_layers).items():
            layer = attn_layers[layer_name]
            if isinstance(layer_spec, EncoderOnlyAttentionSpec):
                continue
            backend = layer.get_attn_backend()
            key = (backend.full_cls_name(), layer_spec, getattr(layer, "num_heads", 0))
            if key not in group_map:
                attn_group = AttentionGroup(
                    backend=backend,
                    layer_names=[layer_name],
                    kv_cache_spec=layer_spec,
                    kv_cache_group_id=group_id,
                )
                if (
                    isinstance(layer_spec, AttentionSpec)
                    and layer_spec.has_layer_views
                    and group_id < len(kernel_block_sizes)
                ):
                    # Match create_metadata_builders() without rebuilding its
                    # metadata buffers. Each backend can use smaller pages than
                    # the common view size of its KV cache group; keep caller
                    # sizes when synthetic test specs use sub-kernel blocks.
                    try:
                        kernel_block_size = select_common_block_size(
                            kernel_block_sizes[group_id],
                            [backend],
                            [layer_spec],
                            **({} if vllm_version_is("0.34.0") else {"layer_names": [[layer_name]]}),
                        )
                    except ValueError:
                        kernel_block_size = kernel_block_sizes[group_id]
                    if kernel_block_size != layer_spec.block_size:
                        attn_group.kernel_block_size = kernel_block_size
                group_map[key] = attn_group
                group_order.append(key)
            else:
                group_map[key].layer_names.append(layer_name)
        attn_groups.extend(group_map[key] for key in group_order)

    return attn_groups


def create_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
    block_stride: int,
) -> list[torch.Tensor]:
    """Create dense page-internal components with a fixed physical page stride.

    Shared by DeepSeek attention and Mamba state views, whose component shapes
    can have different ranks. Keep this tensor operation separate from
    create_kv_cache_runtime_views, which resolves attention backends, layer
    placements and shared-layer aliases for the unified allocation path.
    """
    base = raw_tensor.storage_offset() * raw_tensor.element_size()
    offset = base
    views = []
    for shape, dtype in zip(cache_shapes, cache_dtypes):
        itemsize = get_dtype_size(dtype)
        if offset % itemsize or block_stride % itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        component_bytes = math.prod(shape[1:]) * itemsize
        if offset - base + (shape[0] - 1) * block_stride + component_bytes > raw_tensor.nbytes:
            raise ValueError("Cache view exceeds the backing allocation")
        views.append(
            torch.as_strided(
                raw_tensor.view(dtype),
                shape,
                (block_stride // itemsize, *row_major_strides(shape)[1:]),
                storage_offset=offset // itemsize,
            )
        )
        offset += component_bytes
    return views


def create_contiguous_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
) -> list[torch.Tensor]:
    """Create contiguous component planes sequentially across a layer's byte slice."""
    base = raw_tensor.storage_offset() * raw_tensor.element_size()
    offset = 0
    views = []
    for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True):
        itemsize = get_dtype_size(dtype)
        if (base + offset) % itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        size = math.prod(shape) * itemsize
        if offset + size > raw_tensor.nbytes:
            raise ValueError("Cache view exceeds the backing allocation")
        views.append(raw_tensor.narrow(0, offset, size).view(dtype).view(shape))
        offset += size
    return views


def _runtime_cache_groups(
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
) -> Iterable[tuple[AttentionGroup, int]]:
    # Encoder-only groups have no runtime KV blocks.
    for group in attn_groups:
        if group.kv_cache_group_id < len(kernel_block_sizes):
            yield group, group.kernel_block_size or kernel_block_sizes[group.kv_cache_group_id]


def create_kv_cache_runtime_views(
    kv_cache_config: KVCacheConfig,
    backing: torch.Tensor,
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
    shared_layers: Mapping[str, str],
    layout: Any = None,
) -> dict[str, Any]:
    """Delegate component views to backends using the descriptor placements."""
    placements = {
        name: (descriptor, layer_index)
        for descriptor in kv_cache_config.kv_cache_tensors
        for layer_index, name in enumerate(descriptor.layers)
    }
    caches: dict[str, Any] = {}
    for group, kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        spec = group.kv_cache_spec
        backend = getattr(group, "backend", None)
        uses_contiguous = getattr(backend, "uses_contiguous_cache_components", False)
        uses_hnd_fn = getattr(backend, "uses_hnd_runtime_views", None)
        uses_hnd = bool(uses_hnd_fn(layout)) if callable(uses_hnd_fn) else False
        wrap_views = getattr(backend, "wrap_kv_cache_views", None)
        for name in group.layer_names:
            descriptor, layer_index = placements[name]
            num_blocks = kv_cache_config.num_blocks_of(descriptor)
            if num_blocks <= 0:
                raise ValueError(f"KV cache placement for {name} requires a positive block count.")
            start = descriptor.offset + layer_index * descriptor.layer_stride
            span = (num_blocks - 1) * descriptor.block_stride + spec.page_size_bytes
            if start < 0 or descriptor.block_stride < spec.page_size_bytes or start + span > backing.nbytes:
                raise ValueError(f"KV cache placement for {name} exceeds its backing allocation.")
            raw = backing[start : start + span]
            if isinstance(spec, MambaSpec):
                cache_shapes = [(num_blocks, *shape) for shape in spec.shapes]
                components = create_cache_component_views(
                    raw,
                    cache_shapes,
                    list(spec.dtypes),
                    descriptor.block_stride,
                )
                caches[name] = wrap_views(components) if wrap_views is not None else components
                continue
            shapes = backend.get_runtime_shapes(
                spec,
                num_blocks,
                layout,
                kernel_block_size=kernel_block_size,
            )
            dtypes = (spec.dtype, spec.scale_dtype) if getattr(spec, "scale_dim", 0) else (spec.dtype,) * len(shapes)
            # Backend shapes describe bytes in [B, H, N, *inner, C]; kernels
            # consume [B, H, N, *inner, D] under HND or [B, N, H, *inner, D] under NHD.
            cache_shapes = [
                (blocks, heads, tokens, *inner, content_bytes // get_dtype_size(dtype))
                if uses_hnd
                else (blocks, tokens, heads, *inner, content_bytes // get_dtype_size(dtype))
                for (blocks, heads, tokens, *inner, content_bytes), dtype in zip(shapes, dtypes, strict=True)
            ]
            if uses_contiguous:
                if descriptor.block_stride != spec.page_size_bytes:
                    raise ValueError(
                        f"Contiguous cache components for {name} require dense layer blocks "
                        f"(block_stride={descriptor.block_stride}, page_size_bytes={spec.page_size_bytes})."
                    )
                components = create_contiguous_cache_component_views(raw, cache_shapes, dtypes)
            else:
                pages_per_block, rem_blocks = divmod(shapes[0][0], num_blocks)
                if rem_blocks != 0 or descriptor.block_stride % pages_per_block != 0:
                    raise ValueError(f"Invalid kernel page ratio for {name}.")
                if pages_per_block > 1 and descriptor.block_stride != spec.page_size_bytes:
                    raise ValueError(
                        f"Multi-page blocks for {name} require unpadded block_stride "
                        f"(block_stride={descriptor.block_stride}, page_size_bytes={spec.page_size_bytes})."
                    )
                components = create_cache_component_views(
                    raw,
                    cache_shapes,
                    dtypes,
                    descriptor.block_stride // pages_per_block,
                )
            caches[name] = wrap_views(components) if wrap_views is not None else components
    for name, target in shared_layers.items():
        caches[name] = caches[target]
    return caches


def _resolve_cache_attention_groups(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    kernel_block_sizes: Sequence[int],
) -> tuple[dict[str, AttentionLayerBase], dict[str, str], list[AttentionGroup]]:
    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if getattr(compilation_config, "static_forward_context", None) is not None:
        shared_layers = get_shared_kv_cache_layers(vllm_config)
    else:
        shared_layers = {
            layer_name: target_layer
            for layer_name, layer in attn_layers.items()
            if (target_layer := getattr(layer, "kv_sharing_target_layer_name", None))
        }
    attn_groups = _get_cache_attention_groups(kv_cache_config, attn_layers, shared_layers, kernel_block_sizes)
    return attn_layers, shared_layers, attn_groups


def unified_allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: Any,
    kernel_block_sizes: list[int],
    *,
    attn_groups: Sequence[AttentionGroup] | None = None,
    shared_layers: Mapping[str, str] | None = None,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Materialize the shared pool described by upstream byte placements.

    Backends interpret each layer's page through their runtime view interface;
    allocation and component construction do not use the legacy reshape path.
    """
    if not kv_cache_config.kv_cache_tensors:
        return {}
    sizes = {descriptor.size for descriptor in kv_cache_config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Unified KV cache descriptors must share one backing allocation.")
    if attn_groups is None or shared_layers is None:
        _, resolved_shared, resolved_groups = _resolve_cache_attention_groups(
            get_current_vllm_config(), kv_cache_config, kernel_block_sizes
        )
        shared_layers = resolved_shared if shared_layers is None else shared_layers
        attn_groups = resolved_groups if attn_groups is None else attn_groups
    backing_size = sizes.pop()

    logger.info("Allocating unified KV cache: %d bytes", backing_size)
    buf = (
        allocate(backing_size)
        if allocate is not None
        else _allocate_int8_cache_tensor(backing_size, KV_CACHE_BUFFER_ALIGNMENT, device)
    )
    return create_kv_cache_runtime_views(kv_cache_config, buf, attn_groups, kernel_block_sizes, shared_layers, layout)


def _can_use_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_layers: Mapping[str, AttentionLayerBase],
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
    layout: Any = None,
) -> bool:
    """Whether all runtime cache groups satisfy unified-pool operator and view invariants."""
    if (
        KVPPConfig.from_vllm_config(vllm_config).size > 1
        or get_layerwise_reuse_layout(kv_cache_config) is not None
        or is_c8_mxfp_kv_quant(vllm_config)
        or enable_fa_quant(vllm_config)
        or any(getattr(g.kv_cache_spec, "store_on_host", False) for g in attn_groups)
    ):
        return False
    enable_c8_quant = bool(getattr(getattr(vllm_config, "quant_config", None), "enable_c8_quant", False))
    strides = {name: d.block_stride for d in kv_cache_config.kv_cache_tensors for name in d.layers}
    for group, _ in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            if any(strides.get(name, 0) < spec.page_size_bytes for name in group.layer_names):
                return False
            continue
        backend = getattr(group, "backend", None)
        supports = getattr(backend, "supports_unified_runtime_views", None)
        if not (bool(supports()) if callable(supports) else callable(getattr(backend, "get_runtime_shapes", None))):
            return False
        for name in group.layer_names:
            impl = getattr(attn_layers.get(name), "impl", None)
            if any(getattr(impl, attr, False) for attr in ("use_flashmla", "enable_kv_nz", "fa_quant_layer")):
                return False
        uses_hnd_fn = getattr(backend, "uses_hnd_runtime_views", None)
        if callable(uses_hnd_fn) and uses_hnd_fn(layout):
            # Static C8 (_nz_5d_view) and _npu_paged_attention only consume NHD views.
            if enable_c8_quant or (
                type(spec) is FullAttentionSpec
                and any(
                    requires_contiguous_pa_kv_cache(attn_layers.get(name), vllm_config, spec)
                    for name in group.layer_names
                )
            ):
                return False
        if getattr(backend, "uses_contiguous_cache_components", False) and (
            getattr(spec, "page_size_padded", None) is not None
            or any(strides.get(name) != spec.page_size_bytes for name in group.layer_names)
        ):
            return False
    return True


def allocate_kv_cache_main(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: Any,
    kernel_block_sizes: list[int],
    *,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Allocate Ascend KV cache through vLLM main's #51718 entry point."""
    vllm_config = get_current_vllm_config()
    if uses_unconditional_unified_kv_cache(vllm_config):
        return unified_allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes, allocate=allocate)

    attn_layers, shared_layers, attn_groups = _resolve_cache_attention_groups(
        vllm_config, kv_cache_config, kernel_block_sizes
    )
    can_use_unified = lambda: _can_use_unified_kv_cache(
        vllm_config,
        kv_cache_config,
        attn_layers,
        attn_groups,
        kernel_block_sizes,
        layout=layout,
    )

    if uses_gated_unified_kv_cache(
        vllm_config,
        kv_cache_config,
        can_use_unified=can_use_unified,
        sfa_enabled=lambda: enable_sfa(vllm_config),
    ) or (allocate is not None and can_use_unified()):
        return unified_allocate_kv_cache(
            kv_cache_config,
            device,
            layout,
            kernel_block_sizes,
            attn_groups=attn_groups,
            shared_layers=shared_layers,
            allocate=allocate,
        )
    if allocate is not None:
        raise NotImplementedError(
            "Custom KV cache allocator requires a unified single-backing KV cache layout on Ascend."
        )

    raw_tensors = _allocate_kv_cache(
        kv_cache_config,
        shared_layers=shared_layers,
        device=device,
    )

    # Different KV groups can share a slot by using separate block pages.
    # Splitting the whole slot by component can put data in another group's page.
    if len(kv_cache_config.kv_cache_groups) == 1 and get_layerwise_reuse_layout(kv_cache_config) is not None:
        for group in attn_groups:
            prepare_view = getattr(group.backend, "prepare_layerwise_cache_view", None)
            if prepare_view is None:
                continue
            for layer_name in group.layer_names:
                raw_cache = raw_tensors[layer_name]
                if isinstance(raw_cache, torch.Tensor):
                    raw_tensors[layer_name] = prepare_view(raw_cache, group.kv_cache_spec, attn_layers[layer_name])

    return _reshape_kv_cache_v2(
        attn_groups=attn_groups,
        kv_cache_raw_tensors=raw_tensors,
        cache_dtype=vllm_config.cache_config.cache_dtype,
        kernel_block_sizes=kernel_block_sizes,
        shared_kv_cache_layers=shared_layers,
        kv_cache_config=kv_cache_config,
    )


def _reshape_mamba_kv_cache(raw_cache: torch.Tensor, kv_cache_spec: MambaSpec) -> list[torch.Tensor]:
    """Create logical state views over padded physical hybrid pages."""
    physical_page_size = kv_cache_spec.page_size_padded or kv_cache_spec.page_size_bytes
    if raw_cache.numel() % physical_page_size:
        raise ValueError("Mamba cache allocation is not a whole number of physical pages.")
    num_blocks = raw_cache.numel() // physical_page_size
    return create_cache_component_views(
        raw_cache,
        [(num_blocks, *shape) for shape in kv_cache_spec.shapes],
        list(kv_cache_spec.dtypes),
        physical_page_size,
    )


def _reshape_kv_cache_v2(
    attn_groups: Sequence[AttentionGroup],
    kv_cache_raw_tensors: dict[str, Any],
    cache_dtype: str,
    kernel_block_sizes: list[int],
    shared_kv_cache_layers: dict[str, str],
    kv_cache_config: "KVCacheConfig | None" = None,
) -> dict[str, Any]:
    if kv_cache_config is None:
        raise ValueError("Reshape KV cache requires KVCacheConfig.")

    vllm_config = get_current_vllm_config()
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config)
    kv_caches: dict[str, Any] = {}
    qwen4_layout = build_qwen4_kv_cache_layout(kv_cache_config.kv_cache_groups, kv_cache_config.num_blocks)
    has_layerwise_reuse = get_layerwise_reuse_layout(kv_cache_config) is not None
    for group, selected_kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        group_spec = group.kv_cache_spec
        kernel_block_size = selected_kernel_block_size
        if isinstance(group_spec, AttentionSpec) and group_spec.num_states != group_spec.block_size:
            kernel_block_size = (
                group_spec.get_num_kernel_states(selected_kernel_block_size)
                if getattr(group_spec, "indexes_kv_by_block_stride", False)
                else group_spec.num_states
            )

        for layer_name in group.layer_names:
            if layer_name in shared_kv_cache_layers:
                continue

            kv_cache_spec = layer_kv_cache_spec[layer_name]
            raw_cache = kv_cache_raw_tensors[layer_name]

            if type(kv_cache_spec) is FullAttentionSpec and is_c8_mxfp_kv_quant(vllm_config):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError("C8_MXFP requires one combined raw allocation per layer.")
                kv_caches[layer_name] = mxfp_cache_views_for_spec(raw_cache, kv_cache_spec, kernel_block_size)
                continue

            qwen4_view = reshape_qwen4_kv_cache_layer(
                qwen4_layout,
                layer_name,
                raw_cache,
                selected_kernel_block_size,
                kernel_block_size,
                has_layerwise_reuse=has_layerwise_reuse,
            )
            if qwen4_view is not None:
                kv_caches[layer_name] = qwen4_view
                continue

            if isinstance(group_spec, AscendSFAIndexerCacheSpec):
                raw_parts = raw_cache if isinstance(raw_cache, tuple) else (raw_cache,)
                total_bytes = sum(part.numel() for part in raw_parts)
                num_blocks, remainder = divmod(total_bytes, group_spec.page_size_bytes)
                assert remainder == 0 and num_blocks >= kv_cache_config.num_blocks
                assert group_spec.block_size % kernel_block_size == 0

                parts_per_block = group_spec.sfa_dcp_replicated_indexer_size * (
                    group_spec.block_size // kernel_block_size
                )
                shape_args = (num_blocks * parts_per_block, kernel_block_size, group_spec.num_kv_heads)
                shapes = [group.backend.get_kv_cache_shape(*shape_args, group_spec.head_size)]
                dtypes = [group_spec.dtype]
                if group_spec.scale_dim:
                    scale_shape = group.backend.get_kv_cache_shape(*shape_args, group_spec.scale_dim)
                    if group_spec.cache_sparse_li_c4:
                        scale_shape = (*scale_shape[:-1], group_spec.scale_dim // 2, 2)
                    shapes.append(scale_shape)
                    dtypes.append(group_spec.scale_dtype)

                if isinstance(raw_cache, torch.Tensor) and group_spec.scale_dim:
                    # Each kernel page contains its keys followed by its scales.
                    page_bytes = group_spec.page_size_bytes // parts_per_block
                    kv_caches[layer_name] = tuple(create_cache_component_views(raw_cache, shapes, dtypes, page_bytes))
                else:
                    kv_caches[layer_name] = tuple(
                        part.view(dtype).view(shape)
                        for part, dtype, shape in zip(raw_parts, dtypes, shapes, strict=True)
                    )
                continue
            if getattr(kv_cache_spec, "store_on_host", False):
                kv_caches[layer_name] = reshape_kv_cache_tensors_for_sparse_kv_offload(
                    raw_cache,
                    kv_cache_spec,
                    group.backend,
                    get_tensor_model_parallel_rank(),
                    vllm_config,
                    get_ascend_config().sparse_kv_offload_config,
                )
                continue
            if is_hidden_state_cache_spec(kv_cache_spec):
                # Single tensor for extract_hidden_states (no K/V split).
                # HiddenStateCacheSpec subclasses MLAAttentionSpec, so this
                # must run before the generic MLA reshape path.
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError(f"Hidden-state cache for {layer_name} must use one raw tensor.")
                if raw_cache.numel() % kv_cache_spec.page_size_bytes:
                    raise ValueError(f"KV cache for {layer_name} is not a whole number of pages.")
                num_blocks = raw_cache.numel() // kv_cache_spec.page_size_bytes
                if num_blocks < kv_cache_config.num_blocks:
                    raise ValueError(f"Hidden-state cache for {layer_name} has fewer blocks than KVCacheManager.")
                # #51718 removes the backend shape hook and changes
                # basic_cache writes to [block, :, offset, :].
                kv_cache_shape = (
                    num_blocks,
                    kv_cache_spec.num_heads,
                    kv_cache_spec.num_states,
                    kv_cache_spec.state_content_size_bytes // get_dtype_size(kv_cache_spec.dtype),
                )
                kv_caches[layer_name] = make_page_strided_cache_view(
                    raw_cache,
                    kv_cache_shape,
                    kv_cache_spec.dtype,
                    kv_cache_spec.page_size_bytes,
                )
                continue

            glm5_view = reshape_glm5next_kv_cache_layer(
                layer_name,
                kv_cache_spec,
                raw_cache,
                attn_backend=getattr(group, "backend", None),
                num_blocks=kv_cache_config.num_blocks,
                kernel_block_size=kernel_block_size,
            )
            if glm5_view is not None:
                kv_caches[layer_name] = glm5_view
                continue
            if isinstance(kv_cache_spec, MambaSpec):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError(f"Mamba cache for {layer_name} must use one raw tensor.")
                mamba_cache = _reshape_mamba_kv_cache(raw_cache, kv_cache_spec)
                if mamba_cache[0].shape[0] < kv_cache_config.num_blocks:
                    raise ValueError(f"Mamba cache for {layer_name} has fewer blocks than KVCacheManager.")
                kv_caches[layer_name] = mamba_cache
                continue

            single_raw_mla_cache = get_single_raw_mla_backing(raw_cache)

            if single_raw_mla_cache is not None and _uses_single_raw_mla_cache(vllm_config, layer_name, kv_cache_spec):
                kernel_blocks_per_manager = kv_cache_spec.block_size // kernel_block_size
                slot_bytes = kv_cache_spec.page_size_bytes // kernel_blocks_per_manager
                component_shape = (
                    kv_cache_config.num_blocks * kernel_blocks_per_manager,
                    kernel_block_size,
                    kv_cache_spec.num_kv_heads,
                )
                nope_dim, rope_dim = _get_attention_kv_cache_dims(layer_name, kv_cache_spec)
                fused_dim = nope_dim + rope_dim

                attn_impl = vllm_config.compilation_config.static_forward_context[layer_name].impl
                if attn_impl.use_flashmla:
                    # FlashMLA consumes one token-fused tensor with
                    # [nope | rope] in the trailing 576 lanes of every token.
                    fused_cache = make_page_strided_cache_view(
                        single_raw_mla_cache,
                        (*component_shape, fused_dim),
                        kv_cache_spec.dtype,
                        slot_bytes,
                    )
                    kv_caches[layer_name] = fused_cache
                    continue

                # FIA keeps each component internally contiguous and puts
                # the hybrid-page padding only in the leading block stride.
                kv_caches[layer_name] = _reshape_combined_mla_kv_cache(
                    single_raw_mla_cache,
                    (*component_shape, nope_dim),
                    (*component_shape, rope_dim),
                    kv_cache_spec.dtype,
                    kv_cache_spec.page_size_bytes,
                    kernel_blocks_per_manager,
                )
                continue

            step5_view = reshape_step5_aux_kv_cache(
                layer_name,
                kv_cache_spec,
                raw_cache,
                kv_cache_config.num_blocks,
            )
            if step5_view is not None:
                kv_caches[layer_name] = step5_view
                continue
            if not isinstance(kv_cache_spec, AttentionSpec):
                raise TypeError(f"Unsupported KV cache spec: {type(kv_cache_spec).__name__}.")

            if isinstance(raw_cache, tuple):
                raw_k_tensor, raw_v_tensor = raw_cache
                total_bytes = raw_k_tensor.numel() + raw_v_tensor.numel()
                page_stride_bytes = kv_cache_spec.page_size_bytes
            else:
                # Attention and Mamba use independent logical views over one
                # physical padded-page geometry.
                total_bytes = raw_cache.numel()
                page_stride_bytes = (
                    kv_cache_spec.page_size_padded
                    if kv_cache_spec.page_size_padded is not None
                    else kv_cache_spec.page_size_bytes
                )

            if total_bytes % page_stride_bytes:
                raise ValueError(f"KV cache for {layer_name} is not a whole number of pages.")
            num_blocks = total_bytes // page_stride_bytes
            num_blocks_per_kv_block = kv_cache_spec.num_states // kernel_block_size
            kernel_num_blocks = num_blocks * num_blocks_per_kv_block
            is_draft = getattr(kv_cache_spec, "is_draft", False)
            kv_cache_shape = group.backend.get_kv_cache_shape(
                kernel_num_blocks,
                kernel_block_size,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                (getattr(kv_cache_spec, "cache_dtype_str", None) or "auto") if is_draft else cache_dtype,
            )
            if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)) and (
                get_kv_cache_compression_ratio(kv_cache_spec) > 1
            ):
                raw_single = raw_cache[0] if isinstance(raw_cache, tuple) else raw_cache
                if isinstance(raw_cache, tuple) and len(raw_cache) != 1:
                    raise ValueError(f"Compressed indexer cache for {layer_name} must be a single tensor.")
                shape = tuple(kv_cache_shape)
                strides = row_major_strides(shape)
                typed_slot = raw_single.view(kv_cache_spec.dtype)
                if strides[0] * shape[0] != typed_slot.numel():
                    raise ValueError(
                        f"Compressed indexer cache for {layer_name} does not exactly fill the small slot: "
                        f"packed={strides[0] * shape[0]} elements, slot={typed_slot.numel()}."
                    )
                kv_caches[layer_name] = (torch.as_strided(typed_slot, size=shape, stride=strides),)
                continue
            if enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(kv_cache_spec):
                num_blocks_, block_size_, num_kv_heads, _ = kv_cache_shape
                k_shape: tuple[int, ...] = (num_blocks_, block_size_, num_kv_heads, kv_cache_spec.head_size)
                kv_caches[layer_name] = (raw_cache.view(kv_cache_spec.dtype).view(k_shape),)
                continue
            if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)):
                num_blocks_, block_size_, num_kv_heads, _ = kv_cache_shape
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, kv_cache_spec)
                k_shape = (num_blocks_, block_size_, num_kv_heads, k_dim)
                v_shape: tuple[int, ...] = (num_blocks_, block_size_, num_kv_heads, v_dim)
            else:
                k_shape = kv_cache_shape[1:]
                v_shape = (*kv_cache_shape[1:-1], getattr(kv_cache_spec, "head_size_v", kv_cache_spec.head_size))

            k_dtype = v_dtype = kv_cache_spec.dtype
            if (
                isinstance(kv_cache_spec, AscendMLAAttentionSpec)
                and not enable_sfa(vllm_config)
                and enable_fa_quant(vllm_config)
            ):
                k_dtype, v_dtype = vllm_config.quant_config.get_kv_quant_dtype(
                    layer_name,
                    kv_cache_spec.dtype,
                    vllm_config.model_config,
                )

            if isinstance(raw_cache, tuple):
                raw_k_tensor, raw_v_tensor = raw_cache
                kv_caches[layer_name] = (
                    raw_k_tensor.view(k_dtype).view(k_shape),
                    raw_v_tensor.view(v_dtype).view(v_shape),
                )
            else:
                if k_dtype != v_dtype:
                    raise ValueError("Combined hybrid K/V cache requires matching K/V dtypes.")
                kv_caches[layer_name] = (
                    _reshape_combined_mla_kv_cache(
                        raw_cache, k_shape, v_shape, k_dtype, page_stride_bytes, num_blocks_per_kv_block
                    )
                    if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec))
                    else _reshape_combined_attention_kv_cache(
                        raw_cache, kv_cache_shape, k_dtype, page_stride_bytes, num_blocks_per_kv_block
                    )
                )

    for layer_name, target_layer_name in shared_kv_cache_layers.items():
        kv_caches[layer_name] = kv_caches[target_layer_name]
    return kv_caches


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
    """Wrap build_attn_metadata with Ascend draft-model context.

    The generic (Ascend) ``build_attn_metadata`` reads ``positions`` inside the
    DSA/MLA ``build_decode_metadata`` for cos/sin, but the flat upstream
    speculator path does not forward them. Attention state is left to the
    caller/backend instead of forcing the legacy speculative state. Must run inside
    ``build_attn_metadata_wrapper()``.
    """
    raw = _BUILD_ATTN_METADATA_MODULE.build_attn_metadata  # cache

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
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = raw  # restore
