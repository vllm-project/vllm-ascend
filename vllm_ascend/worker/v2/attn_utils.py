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


import inspect
import math
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer  # type: ignore[import-not-found]
import vllm.v1.worker.gpu.spec_decode.speculator as _speculator
from vllm.config import (
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.distributed import get_dcp_group
from vllm.logger import logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    compute_layer_kv_cache_shape_bytes,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup, layer_kernel_block_size, select_common_block_size

from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_views_for_spec
from vllm_ascend.attention.attention_int8_gqa import qfa_int8_cache_spec
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadataBuilder
from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    requires_contiguous_pa_kv_cache,
)
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
)
from vllm_ascend.core.kv_cache_placement import get_kvpp_allocation_plan
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    allocate_cache_backing,
    get_layerwise_reuse_layout,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    allocate_host_kv_caches_for_sparse_kv_offload,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import align_memory
from vllm_ascend.quantization.methods.kv_cache.turboquant.cache import uses_turboquant_groups
from vllm_ascend.utils import (
    calc_split_factor,
    get_kv_cache_tensor_layers,
    is_c8_mxfp_kv_quant,
    is_hidden_state_cache_spec,
    is_qfa_int8_kv_quant,
    vllm_version_is,
)

if TYPE_CHECKING:
    from vllm_ascend.models.deepseek_v41.flashmla_kv.batch_swa import SWAGroup
    from vllm_ascend.ops.triton.packed_cache_slot_mapping import PackedSlotGroup
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig
from vllm.v1.worker.utils import customize_layer_config, groups_with_metadata_builders

from vllm_ascend.core.kv_cache_compat import bridge_attention_layout

QSAMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder


def get_kv_cache_spec(vllm_config: VllmConfig) -> dict[str, KVCacheSpec]:
    """Build Ascend-specific KV cache specs for v2 worker patching."""
    return _collect_cache_layouts(vllm_config)[0]


def get_kv_cache_layer_configs(vllm_config: VllmConfig) -> dict[str, KVCacheLayerConfig]:
    layouts, configs = _collect_cache_layouts(vllm_config)
    return {name: replace(configs[name], spec=spec) for name, spec in layouts.items()}


def _collect_cache_layouts(vllm_config: VllmConfig):
    kv_cache_spec: dict[str, KVCacheSpec] = {}
    configs: dict[str, Any] = {}
    attention_config = getattr(vllm_config, "attention_config", None)
    hisparse_enabled = getattr(attention_config, "hisparse_config", None) is not None
    layer_type = AttentionLayerBase
    attn_layers = get_layers_from_vllm_config(vllm_config, layer_type)
    for layer_name, attn_module in attn_layers.items():
        if getattr(attn_module, "kv_sharing_target_layer_name", None):
            continue

        config = attn_module.get_kv_cache_config(vllm_config)
        if config is None:
            continue
        spec = config.spec
        if spec is None:
            continue

        # Speculator.load_model marks draft modules before cache planning.
        # Apply the upstream ownership tag before Ascend rebuilds MLA specs.
        configs[layer_name] = replace(config, is_draft=config.is_draft or attn_module.is_draft_layer)

        if isinstance(spec, AttentionSpec):
            # Match upstream customization, including kernel-block stride alignment.
            config = customize_layer_config(attn_module.get_attn_backend(), configs[layer_name], layer_name)
            configs[layer_name] = config
            spec = config.spec
        # Full and sliding-window managers can both expose a plain AttentionSpec.
        full_attention = type(spec) is AttentionSpec and config.manager_cls is FullAttentionManager
        if full_attention and spec.dtype == torch.int8 and is_qfa_int8_kv_quant(vllm_config):
            spec = qfa_int8_cache_spec(spec)
        spec = bridge_attention_layout(replace(configs[layer_name], spec=spec))
        kv_cache_spec[layer_name] = spec

    if hisparse_enabled:
        from vllm_ascend.hisparse.binding import resolve_ascend_hisparse_specs

        return resolve_ascend_hisparse_specs(vllm_config, kv_cache_spec, attn_layers, configs=configs)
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
    pcp_partitioned: bool = False,
    pcp_context: "AscendPCPAttentionContext | None" = None,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    for_cudagraph_capture: bool = False,
    # TODO(vllm-project/vllm#71940): [PATCH] Match the pinned build_attn_metadata signature when it gains tree parents.
    spec_tree_parents: torch.Tensor | None = None,
    causal: bool | Mapping[int, bool] = True,
    full_graph_mode: bool = False,
    req_ids_tensor: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    offload_dummy: bool = False,
    req_topk_buffer_slots: torch.Tensor | None = None,
    req_topk_buffer_active: torch.Tensor | None = None,
    req_topk_buffer_stable_prefixes: torch.Tensor | None = None,
    copy_sfa_draft_index: int | None = None,
    copy_sfa_restore_tails: bool = False,
    draft_layer_names: set[str] | None = None,
    draft_index: int = 0,
    slot_mapping_rows: tuple[torch.Tensor, ...] | None = None,
    common_metadata_callback=None,
    pre_step_metadata_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Build attention metadata for Ascend NPUs."""
    # Keep cache-group indices aligned with block_tables and slot_mappings.
    attn_groups = [groups_with_metadata_builders(groups) for groups in attn_groups]

    if seq_lens_np is None:
        if seq_lens_cpu_upper_bound is not None:
            # FIA needs a CPU-side seq_lens upper bound for each request when
            # speculative decoding does not provide exact CPU sequence lengths.
            seq_lens_np = seq_lens_cpu_upper_bound[:num_reqs].numpy()
        else:
            # The batch maximum is a looser bound and can further reduce
            # FIA accuracy by overstating individual KV sequence lengths.
            seq_lens_np = np.full(num_reqs, max_seq_len, dtype=np.int32)

    seq_lens_cpu = torch.from_numpy(seq_lens_np[:num_reqs])
    if seq_lens_cpu_upper_bound is None:
        # seq_lens_cpu is already an upper bound (possibly exact), so reuse it
        # when no separate CPU upper bound was supplied.
        seq_lens_cpu_upper_bound = seq_lens_cpu

    # Upstream prepares device-local lengths before building attention metadata.
    # Ascend FIA also needs a CPU list. Partition the existing CPU view here,
    # once per batch, without introducing a device-to-host synchronization.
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

    # Upstream speculative-decoding callers do not provide Ascend's separate
    # scheduled-token and padded-input-token counts. Without these fields,
    # ``num_tokens`` is the only available count and correctly serves as both
    # the actual token count and the model input token count.
    if num_actual_tokens is None:
        num_actual_tokens = num_tokens
    if num_input_tokens is None:
        num_input_tokens = num_tokens
    if num_actual_reqs is None:
        num_actual_reqs = num_reqs

    # positions will not be used directly in graph modes, so it is saft to create it here.
    if positions is None:
        positions = torch.zeros(num_input_tokens, dtype=torch.int64, device=query_start_loc_gpu.device)

    attn_metadata: dict[str, Any] = {}
    step_metadata_builders: list[tuple[list[str], Any]] = []
    # Share request-level DSA metadata across cache groups in one execution.
    common_ratio_to_sas_metadata: dict[Any, Any] = {}
    common_v41_batch_metadata: dict[Hashable, Any] = {}
    flashmla_swa_groups: list[SWAGroup] = []
    packed_slot_groups: list[PackedSlotGroup] | None = (
        [] if full_graph_mode and pcp_context is None and not for_cudagraph_capture else None
    )
    # TODO(vllm-project/vllm#74277): Revisit/drop local active_seq_lens and
    # slot_mapping_rows handling once vllm-ascend aligns with upstream build_attn_metadata.
    active_seq_lens = seq_lens if seq_lens.shape[0] == num_reqs else seq_lens[:num_reqs]
    # Reuse pre-sliced 1D row views when provided to avoid per-group tensor slicing.
    group_slot_mappings: tuple[torch.Tensor, ...] | torch.Tensor = (
        slot_mapping_rows if slot_mapping_rows is not None else slot_mappings
    )
    kv_cache_groups = kv_cache_config.kv_cache_groups
    global_groups = kv_cache_config.global_kv_cache_groups
    tq_groups = global_groups or kv_cache_groups
    batch_tq_slots = uses_turboquant_groups(tq_groups)
    formatted_slot_mappings = None
    if batch_tq_slots:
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
            block_sizes = dsa_builder.tq_group_block_sizes
            if (
                block_sizes is None
                or block_sizes.dtype != slot_mappings.dtype
                or block_sizes.device != slot_mappings.device
            ):
                # Group geometry is fixed for this builder. Keep one device tensor
                # so metadata preparation does not add an H2D copy on every step.
                block_sizes = torch.tensor(
                    [(next(iter(group.kv_cache_specs.values()))).num_states for group in tq_groups],
                    dtype=slot_mappings.dtype,
                    device=slot_mappings.device,
                ).unsqueeze(1)
                dsa_builder.tq_group_block_sizes = block_sizes
            plan = get_dsa_attn_kv_plan(dsa_builder.vllm_config, dsa_builder.compressor_ratio)
            formatted_slot_mappings = plan.format_dsa_slot_mapping(slot_mappings[:, :num_input_tokens], block_sizes)
    for i, kv_cache_spec in enumerate(kv_cache_groups):
        # Resident/hot storage groups have no Attention metadata consumer.
        if not attn_groups[i]:
            continue
        block_table = block_tables[i]
        slot_mapping = group_slot_mappings[i]
        # Hybrid drafters can configure causality per KV cache group.
        group_causal = causal if isinstance(causal, bool) else causal.get(i, True)
        common_v41_metadata: dict[Hashable, Any] = {}

        common_attn_metadata_extra_kwargs = (
            model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs)
            if model_specific_attn_metadata is not None
            else {}
        )
        v41_prefill_override = "is_prefilling" in common_attn_metadata_extra_kwargs
        common_is_prefilling = common_attn_metadata_extra_kwargs.pop(
            "is_prefilling",
            is_prefilling,
        )
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            seq_lens=active_seq_lens,
            num_reqs=num_reqs,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            draft_index=draft_index,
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
            # TODO(vllm-project/vllm#71940): [PATCH] Retain parent forwarding until vLLM builds Ascend metadata.
            spec_tree_parents=spec_tree_parents,
            pcp_cache_group_idx=i if pcp_context is not None else None,
            **common_attn_metadata_extra_kwargs,
        )
        common_attn_metadata.pcp_partitioned = pcp_partitioned
        if common_metadata_callback is not None:
            common_metadata_callback(i, common_attn_metadata)

        for attn_group in attn_groups[i]:
            attn_metadata_builder = attn_group.get_metadata_builder(0)
            if callable(getattr(attn_metadata_builder, "prepare_step_metadata", None)):
                step_metadata_builders.append((attn_group.layer_names, attn_metadata_builder))
            is_dsa_builder = isinstance(attn_metadata_builder, AscendDSAMetadataBuilder)
            is_v41_builder = isinstance(attn_metadata_builder, AscendDSAV41MetadataBuilder)
            is_sfa_builder = isinstance(attn_metadata_builder, AscendSFAMetadataBuilder)
            is_qsa_indexer = isinstance(attn_metadata_builder, QSAMetadataBuilder)
            layer_common = common_attn_metadata
            if is_qsa_indexer and num_reqs > num_actual_reqs:
                # FULL graph padding appends dummy request boundaries to the
                # shared query_start_loc, while QSA reads the CPU tail as its
                # mapped-token count. Expose only the live request boundaries.
                layer_common = layer_common.replace(
                    query_start_loc_cpu=layer_common.query_start_loc_cpu[: num_actual_reqs + 1],
                )
            backend = getattr(attn_group, "backend", None)
            is_qsa_group = is_qsa_indexer or getattr(backend, "uses_qsa_page_major_kv_view", False)
            if is_qsa_group:
                if pcp_context is not None and (full_graph_mode or for_cudagraph_capture):
                    layer_common = layer_common.replace(graph_pad_size=num_input_tokens)
                elif full_graph_mode and num_input_tokens > num_actual_tokens:
                    # QSA sizes LI and GBSA tiling buffers from num_actual_tokens.
                    # Replay needs the captured row count. The indexer's CPU
                    # query boundary still marks the end of the live rows.
                    layer_common = layer_common.replace(num_actual_tokens=num_input_tokens)
            metadata_variants = [(attn_group.layer_names, layer_common)]
            if is_sfa_builder and draft_layer_names:
                target_names = [name for name in attn_group.layer_names if name not in draft_layer_names]
                draft_names = [name for name in attn_group.layer_names if name in draft_layer_names]
                if draft_names:
                    draft_common = copy(common_attn_metadata)
                    draft_common.copy_sfa_draft_index = 0
                    draft_common.copy_sfa_restore_tails = False
                    metadata_variants = ([(target_names, common_attn_metadata)] if target_names else []) + [
                        (draft_names, draft_common)
                    ]
            attn_metadata_extra_kwargs = (
                model_specific_attn_metadata.get_extra_attn_kwargs(
                    attn_metadata_builder,
                    num_reqs,
                )
                if not for_cudagraph_capture and model_specific_attn_metadata is not None
                else {}
            )
            if is_dsa_builder:
                # DSA cache groups share request-level metadata during replay.
                attn_metadata_extra_kwargs.update(
                    num_actual_reqs=num_actual_reqs,
                    common_ratio_to_sas_metadata=common_ratio_to_sas_metadata,
                    # FULL graphs replay the padded batch; DSA PCP restore
                    # indices must span the padded extent. Mirror the V4.1
                    # branch so the flag also reaches builders during capture.
                    full_graph_mode=full_graph_mode or for_cudagraph_capture,
                )
                if formatted_slot_mappings is not None:
                    attn_metadata_extra_kwargs["formatted_slot_mapping"] = formatted_slot_mappings[i]
            elif is_v41_builder:
                if attn_metadata_builder.batch_swa_slot_mapping:
                    attn_metadata_extra_kwargs["v41_group_slots"] = (slot_mappings, i)
                # Only query overrides affect SMLA; unrelated model-specific
                # fields must not disable sharing of batch coordinates or RoPE.
                smla_override = bool(
                    {"replay_start", "replay_max_seq_len", "replay_seq_lens", "ori_sparse_indices", "num_query_heads"}
                    & attn_metadata_extra_kwargs.keys()
                )
                attn_metadata_extra_kwargs.update(
                    num_actual_reqs=num_actual_reqs,
                    common_v41_metadata=common_v41_metadata,
                    common_v41_batch_metadata=common_v41_batch_metadata,
                    flashmla_swa_groups=flashmla_swa_groups
                    if pcp_context is None and not for_cudagraph_capture
                    else None,
                    packed_slot_groups=packed_slot_groups,
                    v41_prefill_override=v41_prefill_override,
                    v41_smla_override=smla_override,
                    # Upstream capture prepares metadata with runtime mode
                    # NONE and for_cudagraph_capture=True. Keep V4.1 indexer
                    # branches in the graph even for a short dummy sequence.
                    full_graph_mode=full_graph_mode or for_cudagraph_capture,
                )
            # Map manager block IDs to this AttentionGroup's kernel blocks
            # before building metadata for either execution or graph capture.
            group_pcp_context = pcp_context.for_attention_group(attn_group) if pcp_context is not None else None
            for variant_names, variant_common in metadata_variants:
                if group_pcp_context is not pcp_context:
                    variant_common = replace(variant_common, pcp_context=group_pcp_context)
                if for_cudagraph_capture:
                    metadata = attn_metadata_builder.build_for_cudagraph_capture(
                        attn_group._with_kernel_block_table(variant_common),
                        **attn_metadata_extra_kwargs,
                    )
                else:
                    if isinstance(attn_metadata_builder, GDNAttentionMetadataBuilder):
                        attn_metadata_extra_kwargs["num_actual_reqs"] = num_actual_reqs
                    metadata = attn_group.build_metadata(
                        common_prefix_len=0,
                        common_attn_metadata=variant_common,
                        **attn_metadata_extra_kwargs,
                    )
                if is_dsa_builder:
                    # Preserve sharing even if a builder replaces one of the
                    # dictionaries while constructing its metadata.
                    common_ratio_to_sas_metadata = attn_metadata_builder.common_ratio_to_sas_metadata  # type: ignore[assignment]
                for layer_name in variant_names:
                    attn_metadata[layer_name] = metadata
    # Builders queue compatible SWA groups so one launch can refresh their persistent
    # row buffers before graph replay. Capture builds each group with explicit tensor arguments.
    if packed_slot_groups:
        from vllm_ascend.ops.triton.packed_cache_slot_mapping import flush_packed_cache_slot_mappings

        flush_packed_cache_slot_mappings(packed_slot_groups)
    if flashmla_swa_groups:
        from vllm_ascend.models.deepseek_v41.flashmla_kv.batch_swa import flush_swa_groups

        flush_swa_groups(flashmla_swa_groups)
    if pre_step_metadata_callback is not None:
        pre_step_metadata_callback(attn_metadata)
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
        kv_cache_groups = kv_cache_config.kv_cache_groups
        # Encoder-only models (e.g. BERT/BGE) keep no KV cache, so they produce
        # no kv cache groups and always run as uncached prefill.
        if not kv_cache_groups:
            attn_state = AscendAttentionState.PrefillNoCache
        else:
            attn_state = AscendAttentionState.PrefillCacheHit
    elif np.array_equal(seq_lens_np[:num_reqs], num_scheduled_tokens):
        attn_state = AscendAttentionState.PrefillNoCache
    # We assume it is the decode stage, where prefill occurs
    # but only one token is not hit in cache.
    elif np.all(num_scheduled_tokens == 1):
        attn_state = AscendAttentionState.DecodeOnly
    # Speculative decoding or splitfuse.
    elif np.all(num_valid_tokens == 1) or vllm_config.scheduler_config.enable_chunked_prefill:
        attn_state = AscendAttentionState.ChunkedPrefill
    else:
        attn_state = AscendAttentionState.PrefillCacheHit
    return attn_state


def _get_layer_kv_cache_specs(
    kv_cache_config: KVCacheConfig,
    shared_layers: Collection[str] = (),
) -> dict[str, KVCacheSpec]:
    return {
        name: spec
        for group in kv_cache_config.kv_cache_groups
        for name, spec in get_group_layer_layouts(group, excluded_layers=shared_layers).items()
    }


def _is_mla_cache_spec(spec: KVCacheSpec) -> bool:
    """Whether ``spec`` is an MLA/SFA cache spec (including SFA indexer, excluding hidden-state specs)."""
    return isinstance(spec, (AscendMLAAttentionSpec, MLAAttentionSpec)) and not is_hidden_state_cache_spec(spec)


def _reshape_combined_attention_kv_cache(
    raw_cache: torch.Tensor,
    kv_cache_shape: tuple[int, ...],
    dtype: torch.dtype,
    page_stride_bytes: int,
    num_blocks_per_kv_block: int = 1,
    v_head_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create page-local K/V views: each kernel block stores [K_b | V_b] in its padded page."""
    if len(kv_cache_shape) != 5 or kv_cache_shape[0] != 2:
        raise ValueError("Combined Attention cache must have shape [K/V, blocks, block_size, heads, dim].")
    k_shape = tuple(kv_cache_shape[1:])
    v_shape = k_shape if v_head_size is None else (*k_shape[:-1], v_head_size)
    dtype_size = get_dtype_size(dtype)
    if page_stride_bytes % dtype_size:
        raise ValueError("Physical Attention page is not aligned to its dtype.")
    k_elements = math.prod(k_shape[1:])
    v_elements = math.prod(v_shape[1:])
    if num_blocks_per_kv_block < 1:
        raise ValueError("The number of kernel blocks per KV block must be positive.")
    if page_stride_bytes % (num_blocks_per_kv_block * dtype_size):
        raise ValueError("Padded combined Attention pages must split into dtype-aligned kernel blocks.")
    kernel_stride = page_stride_bytes // num_blocks_per_kv_block // dtype_size
    if kernel_stride < k_elements + v_elements:
        raise ValueError("Physical Attention page is too small for its kernel blocks.")
    typed_cache = raw_cache.view(dtype)

    def component_view(shape: tuple[int, ...], offset: int) -> torch.Tensor:
        inner_strides = [math.prod(shape[dim + 1 :]) for dim in range(1, len(shape))]
        return torch.as_strided(
            typed_cache,
            size=shape,
            stride=(kernel_stride, *inner_strides),
            storage_offset=typed_cache.storage_offset() + offset,
        )

    return component_view(k_shape, 0), component_view(v_shape, k_elements)


def _allocate_int8_cache_tensor(
    numel: int,
    alignment: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate an int8 raw cache tensor.

    When KV transfer is enabled, the returned tensor's data_ptr is aligned
    to `alignment`. This keeps the original Mooncake/ADXL alignment behavior.
    """
    if numel <= 0:
        raise ValueError(f"Invalid cache tensor size: {numel}")

    vllm_config = get_current_vllm_config()
    if vllm_config.kv_transfer_config is None:
        return torch.zeros(numel, dtype=torch.int8, device=device)

    raw_tensor = torch.zeros(
        numel + alignment,
        dtype=torch.int8,
        device=device,
    )
    return align_memory(raw_tensor, alignment)[:numel]


def _allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    shared_layers: dict[str, str],
    device: torch.device,
) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
    """
    Initialize the KV cache buffer with the correct size. The buffer needs to be
    reshaped to the desired shape before being used by the models.

    FullAttention caches use a combined allocation for block-strided K/V
    views. Specialized caches keep their existing allocation layouts.
    KV transfer aligns each raw allocation to 2 MiB.

    Args:
        kv_cache_config: The KV cache config
        device: The device
    Returns:
        Raw cache tensors or K/V tensor pairs, indexed by layer name.
    """
    vllm_config = get_current_vllm_config()
    # init kv cache tensors
    kv_cache_raw_tensors: dict[str, Any] = {}
    # prefill disaggregation need the addr of cache tensor be aligned with 2M
    alignment = KV_CACHE_BUFFER_ALIGNMENT
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config, shared_layers)
    reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
    if reuse_layout is not None:
        if any(not getattr(spec, "supports_layerwise_reuse", True) for spec in layer_kv_cache_spec.values()):
            raise ValueError("The requested cache layout does not support layerwise cache reuse.")
        return allocate_cache_backing(
            kv_cache_config,
            layer_kv_cache_spec,
            lambda size: _allocate_int8_cache_tensor(size, alignment, device),
            reuse_layout.cache_view_sizes,
        )

    attn_layers: dict[str, AttentionLayerBase] | None = None
    has_mamba = any(isinstance(spec, MambaSpec) for spec in layer_kv_cache_spec.values())
    has_attention = any(isinstance(spec, AttentionSpec) for spec in layer_kv_cache_spec.values())
    use_hybrid_layout = has_mamba and has_attention
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    is_step_model = getattr(text_config, "model_type", None) in (
        "step5",
        "step5_vl",
        "step5_mtp",
    )

    # Hybrid groups share one backing; descriptors carry per-layer offsets.
    hybrid_backing: torch.Tensor | None = None
    step_backings: dict[tuple[int, int], torch.Tensor] = {}
    if use_hybrid_layout:
        hybrid_backing = _allocate_int8_cache_tensor(kv_cache_config.kv_cache_tensors[0].size, alignment, device)

    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        shared_names = get_kv_cache_tensor_layers(kv_cache_tensor)
        if not shared_names:
            continue

        example_layer_name = shared_names[0]
        example_spec = layer_kv_cache_spec[example_layer_name]

        # extract_hidden_states dumps are live at the same time as the target
        # model's Attention/Mamba caches. Keep HiddenStateCacheSpec off the
        # #51718 hybrid backing so float32 SSM writes cannot overlay bfloat16
        # hidden states, and size each dump from its own page.
        if any(is_hidden_state_cache_spec(layer_kv_cache_spec[ln]) for ln in shared_names):
            for layer_idx, layer_name in enumerate(shared_names):
                layer_spec = layer_kv_cache_spec[layer_name]
                if is_hidden_state_cache_spec(layer_spec) or hybrid_backing is None:
                    kv_cache_raw_tensors[layer_name] = _allocate_int8_cache_tensor(
                        kv_cache_config.num_blocks * layer_spec.page_size_bytes,
                        alignment,
                        device,
                    )
                    continue
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                start = kv_cache_tensor.offset + layer_idx * kv_cache_tensor.layer_stride
                end = start + layer_size
                if end > hybrid_backing.numel():
                    raise ValueError(f"Hybrid KV cache view for {layer_name} exceeds the backing allocation.")
                kv_cache_raw_tensors[layer_name] = hybrid_backing[start:end]
            continue

        if is_step_model:
            # Step5 main pages share one backing. The CSA tail ring and
            # sparse summary each use a separate backing of a different size.
            backing_key = kv_cache_tensor.size
            step_backing = step_backings.get(backing_key)
            if step_backing is None:
                step_backing = _allocate_int8_cache_tensor(kv_cache_tensor.size, alignment, device)
                step_backings[backing_key] = step_backing
            for layer_idx, layer_name in enumerate(shared_names):
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if (
                    kv_cache_tensor.layer_stride != layer_size
                    or kv_cache_tensor.block_stride != layer_spec.page_size_bytes
                ):
                    raise ValueError(f"Step KV cache requires contiguous per-layer views for {layer_name}.")
                start = kv_cache_tensor.offset + layer_idx * kv_cache_tensor.layer_stride
                end = start + layer_size
                if end > step_backing.numel():
                    raise ValueError(f"Step KV cache view for {layer_name} exceeds the backing allocation.")
                kv_cache_raw_tensors[layer_name] = step_backing[start:end]
            continue

        if hybrid_backing is not None:
            for layer_idx, layer_name in enumerate(shared_names):
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                start = kv_cache_tensor.offset + layer_idx * kv_cache_tensor.layer_stride
                kv_cache_raw_tensors[layer_name] = hybrid_backing[start : start + layer_size]
            continue

        # Mamba layers in the same descriptor share one raw allocation.
        contains_mamba = any(isinstance(layer_kv_cache_spec[layer_name], MambaSpec) for layer_name in shared_names)
        if contains_mamba:
            tensor = _allocate_int8_cache_tensor(kv_cache_tensor.size, alignment, device)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = tensor
            continue
        assert isinstance(example_spec, AttentionSpec)

        # vLLM #51718 packs all group layers into one tensor on main; the
        # per-layer size is the block count times this layer's own page size
        # (correct even when the tensor's group is not the largest group).
        kv_cache_tensor_size = kv_cache_config.num_blocks * example_spec.page_size_bytes
        if type(example_spec) is FullAttentionSpec:
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if type(layer_spec) is not FullAttentionSpec:
                    kv_cache_raw_tensors[layer_name] = _allocate_int8_cache_tensor(layer_size, alignment, device)
                    continue
                if is_c8_mxfp_kv_quant(vllm_config):
                    # One packet-backed allocation holds K, V and both scales.
                    kv_cache_raw_tensors[layer_name] = _allocate_int8_cache_tensor(layer_size, alignment, device)
                    continue
                if attn_layers is None:
                    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
                layer = attn_layers.get(layer_name)
                if not requires_contiguous_pa_kv_cache(layer, vllm_config, layer_spec):
                    kv_cache_raw_tensors[layer_name] = _allocate_int8_cache_tensor(layer_size, alignment, device)
                    continue
                k_dim = layer_spec.head_size
                v_dim = getattr(layer_spec, "head_size_v", layer_spec.head_size)
                k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                k_size = int(layer_size // k_factor)
                v_size = int(layer_size // v_factor)
                k_tensor = _allocate_int8_cache_tensor(k_size, alignment, device)
                v_tensor = _allocate_int8_cache_tensor(v_size, alignment, device)
                kv_cache_raw_tensors[layer_name] = (k_tensor, v_tensor)
        else:
            k_dim = example_spec.head_size
            v_dim = getattr(example_spec, "head_size_v", example_spec.head_size)
            k_factor, v_factor = calc_split_factor([k_dim, v_dim])
            k_size = int(kv_cache_tensor_size // k_factor)
            v_size = int(kv_cache_tensor_size // v_factor)
            for layer_name in shared_names:
                k_tensor = _allocate_int8_cache_tensor(k_size, alignment, device)
                v_tensor = _allocate_int8_cache_tensor(v_size, alignment, device)
                kv_cache_raw_tensors[layer_name] = (k_tensor, v_tensor)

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
                            kernel_block_sizes[group_id], [backend], [layer_spec], layer_names=[[layer_name]]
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
) -> tuple[torch.Tensor, ...]:
    """Create dense page-internal components with a fixed physical page stride.

    Shared by DeepSeek attention and Mamba state views, whose component shapes
    can have different ranks. Keep this tensor operation separate from
    create_kv_cache_runtime_views, which resolves attention backends, layer
    placements and shared-layer aliases for the unified allocation path.
    """
    base = raw_tensor.storage_offset() * raw_tensor.element_size()
    offset = base
    views = []
    for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True):
        itemsize = get_dtype_size(dtype)
        if offset % itemsize or block_stride % itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        component_bytes = math.prod(shape[1:]) * itemsize
        if offset - base + component_bytes > block_stride:
            raise ValueError("Cache components do not fit in a physical slot.")
        if offset - base + (shape[0] - 1) * block_stride + component_bytes > raw_tensor.nbytes:
            raise ValueError("Cache view exceeds the backing allocation")
        dense_strides = tuple(math.prod(shape[dim + 1 :]) for dim in range(len(shape)))
        views.append(
            torch.as_strided(
                raw_tensor.view(dtype),
                shape,
                (block_stride // itemsize, *dense_strides[1:]),
                storage_offset=offset // itemsize,
            )
        )
        offset += component_bytes
    return tuple(views)


def create_contiguous_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
) -> tuple[torch.Tensor, ...]:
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
    return tuple(views)


def _runtime_cache_groups(
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
) -> Iterable[tuple[AttentionGroup, int]]:
    # Encoder-only groups have no runtime KV blocks.
    for group in attn_groups:
        if group.kv_cache_group_id < len(kernel_block_sizes):
            yield group, group.kernel_block_size or kernel_block_sizes[group.kv_cache_group_id]


def _get_layer_kv_cache_spec(group_spec: KVCacheSpec, layer_name: str) -> KVCacheSpec:
    return group_spec.kv_cache_specs[layer_name] if isinstance(group_spec, UniformTypeKVCacheSpecs) else group_spec


def _uses_contiguous_cache_components(
    backend: Any,
    layer_spec: KVCacheSpec,
    *,
    layer: Any = None,
    vllm_config: VllmConfig | None = None,
) -> bool:
    hook = getattr(backend, "uses_contiguous_cache_components", None)
    if not callable(hook):
        return bool(hook)
    params = inspect.signature(hook).parameters
    kwargs: dict[str, Any] = {}
    if "layer" in params:
        kwargs["layer"] = layer
    if "vllm_config" in params:
        kwargs["vllm_config"] = vllm_config
    return bool(hook(layer_spec, **kwargs))


def _supports_kv_cache_runtime_views(backend: Any, layer_spec: KVCacheSpec) -> bool:
    return (
        hasattr(backend, "get_runtime_shapes_and_dtypes")
        or isinstance(layer_spec, (MambaSpec, CircularBufferSpec))
        or is_hidden_state_cache_spec(layer_spec)
    )


def _has_contiguous_cache_in_cross_group_slot(
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[AttentionGroup],
    layout: KVCacheLayout,
    kernel_block_sizes: Sequence[int] = (),
    *,
    attn_layers: Mapping[str, Any] | None = None,
    vllm_config: VllmConfig | None = None,
) -> bool:
    """Reject cross-group slots with incompatible contiguous component planes."""
    if len(kv_cache_config.kv_cache_groups) <= 1:
        return False
    group_ids = {name: i for i, group in enumerate(kv_cache_config.kv_cache_groups) for name in group.layer_names}
    group_by_layer = {name: group for group in attn_groups for name in group.layer_names}
    slots: dict[int, list[tuple[str, KVCacheTensor]]] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        for idx, name in enumerate(tensor.layers):
            offset = tensor.offset + idx * tensor.layer_stride
            slots.setdefault(offset, []).append((name, tensor))

    for layers in slots.values():
        if len({group_ids.get(name) for name, _ in layers} - {None}) <= 1:
            continue
        # Single-component and block-local layouts keep block i at i * block_stride.
        # A multi-component plane spans all blocks, so every layer sharing that
        # slot must put each plane (and each block within it) at the same address.
        planes = []
        for name, tensor in layers:
            group = group_by_layer.get(name)
            if group is None:
                continue
            spec = _get_layer_kv_cache_spec(group.kv_cache_spec, name)
            layer = attn_layers.get(name) if attn_layers is not None else None
            if not _uses_contiguous_cache_components(group.backend, spec, layer=layer, vllm_config=vllm_config):
                continue
            get_shapes = getattr(group.backend, "get_runtime_shapes_and_dtypes", None)
            if get_shapes is None:
                return True
            num_blocks = kv_cache_config.num_blocks_of(tensor)
            kernel_size = group.kernel_block_size
            if kernel_size is None and group.kv_cache_group_id < len(kernel_block_sizes):
                kernel_size = kernel_block_sizes[group.kv_cache_group_id]
            shapes, dtypes = get_shapes(spec, num_blocks, layout=layout, kernel_block_size=kernel_size)
            if len(shapes) > 1:
                planes.append((num_blocks, tensor.block_stride, shapes, dtypes))
        if planes and (len(planes) != len(layers) or any(plane != planes[0] for plane in planes[1:])):
            return True
    return False


def create_kv_cache_runtime_views(
    kv_cache_config: KVCacheConfig,
    backing: torch.Tensor,
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
    shared_layers: Mapping[str, str],
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
    *,
    attn_layers: Mapping[str, Any] | None = None,
    vllm_config: VllmConfig | None = None,
) -> dict[str, Any]:
    """Delegate component views to backends using the descriptor placements."""
    placements = {
        name: (descriptor, layer_index)
        for descriptor in kv_cache_config.kv_cache_tensors
        for layer_index, name in enumerate(descriptor.layers)
    }

    def _slice_layer(name: str, layer_spec: KVCacheSpec):
        descriptor, layer_index = placements[name]
        num_blocks = kv_cache_config.num_blocks_of(descriptor)
        start = descriptor.offset + layer_index * descriptor.layer_stride
        span = (num_blocks - 1) * descriptor.block_stride + layer_spec.page_size_bytes
        if (
            num_blocks <= 0
            or start < 0
            or descriptor.block_stride < layer_spec.page_size_bytes
            or start + span > backing.nbytes
        ):
            raise ValueError(f"KV cache placement for {name} exceeds its backing allocation.")
        return descriptor, num_blocks, start, backing[start : start + span]

    caches: dict[str, Any] = {}
    for group, kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        spec = group.kv_cache_spec
        backend = group.backend
        get_shapes_and_dtypes = getattr(backend, "get_runtime_shapes_and_dtypes", None)
        for name in group.layer_names:
            layer_spec = _get_layer_kv_cache_spec(spec, name)
            descriptor, num_blocks, start, raw = _slice_layer(name, layer_spec)
            if get_shapes_and_dtypes is not None:
                cache_shapes, dtypes = get_shapes_and_dtypes(
                    layer_spec,
                    num_blocks,
                    layout=layout,
                    kernel_block_size=kernel_block_size,
                )
                layer = attn_layers.get(name) if attn_layers is not None else None
                uses_contiguous = _uses_contiguous_cache_components(
                    backend, layer_spec, layer=layer, vllm_config=vllm_config
                )
            elif isinstance(layer_spec, MambaSpec):
                # Upstream Mamba/GDN backends do not implement Ascend's hook;
                # their multi-state shapes and dtypes live directly on MambaSpec.
                cache_shapes = tuple((num_blocks, *shape) for shape in layer_spec.shapes)
                dtypes = layer_spec.dtypes
                uses_contiguous = False
            elif isinstance(layer_spec, CircularBufferSpec) or is_hidden_state_cache_spec(layer_spec):
                # Upstream single-tensor specs without an Ascend hook (e.g.
                # extract_hidden_states and generic circular buffers) use
                # upstream's views directly. Narrow descriptor to this layer
                # and keep layer_stride > 0 for compute_layout_strides.
                layer_descriptor = replace(
                    descriptor, layers=[name], offset=start, layer_stride=descriptor.block_stride
                )
                (caches[name],) = create_kv_cache_views(
                    backing,
                    layer_spec,
                    num_blocks,
                    layout,
                    layer_descriptor,
                )
                continue
            else:
                raise NotImplementedError(f"{backend.__name__} does not implement get_runtime_shapes_and_dtypes.")
            if uses_contiguous:
                if (
                    getattr(layer_spec, "page_size_padded", None) is not None
                    or descriptor.block_stride != layer_spec.page_size_bytes
                ):
                    raise ValueError(
                        f"Contiguous cache components for {name} require dense unpadded layer blocks "
                        f"(block_stride={descriptor.block_stride}, page_size_bytes={layer_spec.page_size_bytes})."
                    )
                components = create_contiguous_cache_component_views(raw, cache_shapes, dtypes)
            else:
                block_stride = descriptor.block_stride
                ratio, rem = divmod(cache_shapes[0][0], num_blocks)
                if rem != 0 or ratio <= 0:
                    raise ValueError("Runtime blocks must be a positive multiple of manager blocks.")
                if ratio > 1:
                    # Splitting a manager page into multiple kernel slots requires adjacent
                    # physical slots (block_stride == page_size_bytes divisible by ratio).
                    if block_stride != layer_spec.page_size_bytes or block_stride % ratio != 0:
                        raise ValueError(
                            f"Splitting manager pages requires adjacent physical kernel slots. "
                            f"Layer {name}: block_stride={block_stride}, page_bytes={layer_spec.page_size_bytes}, "
                            f"manager_block_size={layer_spec.block_size}, kernel_block_size={kernel_block_size}."
                        )
                    block_stride //= ratio
                components = create_cache_component_views(raw, cache_shapes, dtypes, block_stride)
            caches[name] = components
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


if not vllm_version_is("0.36.0"):
    # Unified KV cache views are a post-v0.36.0 vLLM main feature; v0.36.0 has no
    # KVCacheMemory/KVCacheViews, so there is no shared pool to expose.
    from vllm.v1.kv_cache_interface import KVCacheMemory, KVCacheViews

    class _SplitKVCacheViews(KVCacheViews):
        """Separate Ascend K/V allocations have no single byte base per block pool."""

        def __init__(self, views: dict[str, Any], kernel_block_sizes: tuple[int, ...]):
            dict.__init__(self, views)
            self.kernel_block_sizes = kernel_block_sizes

        def clear(self) -> None:
            # Layer views own all split buffers. Upstream clear() also
            # detaches a single-pool allocation that this layout lacks.
            dict.clear(self)

        @property
        def memory(self) -> KVCacheMemory:
            raise NotImplementedError("KV connectors requiring pool-relative spans need a unified Ascend KV cache.")


def unified_allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int],
    *,
    attn_groups: Sequence[AttentionGroup],
    shared_layers: Mapping[str, str],
    attn_layers: Mapping[str, Any] | None = None,
    vllm_config: VllmConfig | None = None,
) -> dict[str, Any]:
    """Materialize the shared pool described by upstream byte placements.

    Backends interpret each layer's page through their runtime view interface;
    allocation and component construction do not use the legacy reshape path.
    """
    group_sizes = tuple(
        layer_kernel_block_size(i, kernel_block_sizes) or group.block_size
        for i, group in enumerate(kv_cache_config.kv_cache_groups)
    )
    if not kv_cache_config.kv_cache_tensors:
        if vllm_version_is("0.36.0"):
            return {}
        return KVCacheViews({}, KVCacheMemory((), (), (), {}), group_sizes)
    sizes = {descriptor.size for descriptor in kv_cache_config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Unified KV cache descriptors must share one backing allocation.")
    backing_size = sizes.pop()
    if kv_cache_config.num_blocks <= 0 or backing_size <= 0:
        raise ValueError("Unified KV cache requires positive block count and backing size.")
    if get_layerwise_reuse_layout(kv_cache_config) is not None and any(
        not getattr(spec, "supports_layerwise_reuse", True)
        for spec in _get_layer_kv_cache_specs(kv_cache_config).values()
    ):
        raise ValueError("The requested cache layout does not support layerwise cache reuse.")

    # Preserve the existing 2 MiB base-address alignment for KV transfer.
    logger.info("Allocating unified KV cache: %d bytes", backing_size)
    buf = _allocate_int8_cache_tensor(backing_size, KV_CACHE_BUFFER_ALIGNMENT, device)
    caches = create_kv_cache_runtime_views(
        kv_cache_config,
        buf,
        attn_groups,
        kernel_block_sizes,
        shared_layers,
        layout,
        attn_layers=attn_layers,
        vllm_config=vllm_config,
    )
    if vllm_version_is("0.36.0"):
        # v0.36.0 predates KVCacheMemory/KVCacheViews: the runner binds the
        # per-layer views directly, so return the plain layer dict.
        return caches
    # Ascend uses zero layer stride for singleton and rotating slots.
    # Core requires a positive stride. Give each alias a singleton descriptor
    # at the same offset without mutating the planner's sharing information.
    placement = kv_cache_config
    if any(t.layer_stride == 0 for t in kv_cache_config.kv_cache_tensors):
        tensors = []
        for tensor in kv_cache_config.kv_cache_tensors:
            if tensor.layer_stride:
                tensors.append(tensor)
                continue
            # Unified allocation only admits layer-outermost layouts.
            stride = tensor.block_stride * kv_cache_config.num_blocks_of(tensor)
            for name in tensor.layers:
                tensors.append(replace(tensor, layers=[name], layer_stride=stride))
        placement = replace(kv_cache_config, kv_cache_tensors=tensors)
    memory = KVCacheMemory((buf,), ((buf,),), placement.segments(layout), placement.layer_spans(layout))
    return KVCacheViews(caches, memory, group_sizes)


# Supported / tested non-MLA model_types routed through unified KV cache
# allocation (MLA/SFA models are matched structurally via _is_mla_cache_spec).
# Every entry corresponds to an actual model in vllm-ascend docs, recipes,
# custom model adapters, or E2E/SIT configs (Step-5 remains excluded until its
# dedicated migration PR).
_UNIFIED_KV_CACHE_MODEL_TYPES = (
    # Audio / Encoder-Decoder ASR (Cohere-Transcribe, Whisper, Qwen3-ASR)
    "cohere_asr",
    "cohere_asr_v2",
    "whisper",
    # DeepSeek V4 / V4.1
    "deepseek_v4",
    "deepseek_v41",
    "deepseek_v41_text",
    # Custom Ascend GQA / Hybrid adapters (Ergo, LFM2-VL, Mistral-5)
    "ergo",
    "lfm2",
    "lfm2_moe",
    "mistral5",
    "mistral5_mtp",
    # ERNIE-4.5 / PaddleOCR-VL
    "ernie4_5",
    "ernie4_5_moe",
    "paddleocr_vl",
    # Gemma 3 / Gemma 4
    "gemma3",
    "gemma3_text",
    "gemma4",
    "gemma4_mtp",
    "gemma4_text",
    "gemma4_unified",
    "gemma4_unified_text",
    # GLM-4 / GLM-5
    "glm4_moe",
    "glm5_next",
    "glm5_next_mtp",
    "glm5_next_text",
    "glm_loop_text",
    "glm_moe_dsa",
    # Hunyuan / HY4-Flash
    "hunyuan_v1_moe",
    "hy_v4_flash",
    "hy_v4_flash_vl",
    # Inkling 2
    "inkling2",
    "inkling2_dspark",
    "inkling2_loop",
    "inkling2_model",
    # InternLM3 / Llama / MiniCPM / Mixtral / Molmo / Nemotron / OLMoE
    "internlm3",
    "llama",
    "minicpm",
    "minicpm4",
    "mixtral",
    "molmo",
    "nemotron",
    "olmoe",
    # Kimi-Linear
    "kimi_linear",
    # MiniMax M2 / M3
    "minimax_m2",
    "minimax_m3_text",
    "minimax_m3_vl_text",
    # Muse Glimmer 1.5
    "muse_glimmer",
    "muse_glimmer_text",
    # Qwen2 / Qwen2.5 / Qwen3 / Qwen3.5 / Qwen4 (GQA, VLM, Audio, Mamba-Hybrid)
    "qwen2",
    "qwen2_vl",
    "qwen2_vl_text",
    "qwen2_5_vl",
    "qwen2_5_vl_text",
    "qwen3",
    "qwen3_asr",
    "qwen3_asr_text",
    "qwen3_moe",
    "qwen3_next",
    "qwen3_omni_moe_text",
    "qwen3_omni_moe_thinker",
    "qwen3_vl",
    "qwen3_vl_text",
    "qwen3_vl_moe",
    "qwen3_vl_moe_text",
    "qwen3_5_text",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
    "qwen4_exp_mtp",
    # Step 3.5 / 3.7
    "step3p5",
    "step3p7",
)


def _can_use_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    layout: KVCacheLayout,
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int] = (),
    *,
    attn_layers: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether ``allocate_kv_cache_main`` should route through ``unified_allocate_kv_cache``."""
    model_type = getattr(getattr(vllm_config.model_config, "hf_text_config", None), "model_type", None)
    has_mla = any(
        _is_mla_cache_spec(_get_layer_kv_cache_spec(group.kv_cache_spec, name))
        for group in attn_groups
        for name in group.layer_names
    )
    if (
        model_type not in _UNIFIED_KV_CACHE_MODEL_TYPES
        and get_kvpp_allocation_plan(kv_cache_config) is None
        and not has_mla
    ):
        return False
    return (
        layout.is_layer_compact
        and layout.is_block_compact
        and not any(
            getattr(spec, "store_on_host", False)
            for group in kv_cache_config.kv_cache_groups
            for spec in get_group_layer_layouts(group).values()
        )
        and all(
            _supports_kv_cache_runtime_views(group.backend, _get_layer_kv_cache_spec(group.kv_cache_spec, name))
            for group in attn_groups
            for name in group.layer_names
        )
        and not _has_contiguous_cache_in_cross_group_slot(
            kv_cache_config,
            attn_groups,
            layout,
            kernel_block_sizes,
            attn_layers=attn_layers,
            vllm_config=vllm_config,
        )
    )


def allocate_kv_cache_main(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int],
    *,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Allocate Ascend KV cache through vLLM main's #51718 entry point.

    vLLM #51718 replaced ``_allocate_kv_cache`` + ``_reshape_kv_cache`` with
    ``allocate_kv_cache`` and generic ``[B, H, N, C]`` views. Ascend attention
    still consumes separate K/V (and backend-specific state) tensors, so keep
    the Ascend allocation/reshape contract behind the new entry point.
    """
    if allocate is not None:
        raise NotImplementedError("Extensible KV cache allocation is not supported on Ascend.")
    vllm_config = get_current_vllm_config()
    attn_layers, shared_layers, attn_groups = _resolve_cache_attention_groups(
        vllm_config, kv_cache_config, kernel_block_sizes
    )
    if any(
        getattr(_get_layer_kv_cache_spec(g.kv_cache_spec, n), "store_on_host", False)
        for g in attn_groups
        for n in g.layer_names
    ):
        if not (layout.is_layer_compact and layout.is_block_compact):
            raise ValueError(f"Sparse KV offload requires a layer-compact, block-compact layout, got {layout.name}.")
        caches, device_config, device_groups = allocate_host_kv_caches_for_sparse_kv_offload(
            vllm_config,
            kv_cache_config,
            attn_groups,
            shared_layers,
            KV_CACHE_BUFFER_ALIGNMENT,
            lambda size, align: _allocate_int8_cache_tensor(size, align, device),
        )
        if device_groups:
            caches.update(
                unified_allocate_kv_cache(
                    device_config,
                    device,
                    layout,
                    kernel_block_sizes,
                    attn_groups=device_groups,
                    shared_layers={},
                    attn_layers=attn_layers,
                    vllm_config=vllm_config,
                )
            )
        for name, owner in get_shared_backing_layers(kv_cache_config.kv_cache_groups).items():
            caches[name] = caches[owner]
        for name, target in shared_layers.items():
            caches[name] = caches[target]
        if vllm_version_is("0.36.0"):
            return caches
        group_sizes = tuple(
            layer_kernel_block_size(i, kernel_block_sizes) or group.block_size
            for i, group in enumerate(kv_cache_config.kv_cache_groups)
        )
        return _SplitKVCacheViews(caches, group_sizes)
    if _can_use_unified_kv_cache(
        vllm_config, kv_cache_config, layout, attn_groups, kernel_block_sizes, attn_layers=attn_layers
    ):
        return unified_allocate_kv_cache(
            kv_cache_config,
            device,
            layout,
            kernel_block_sizes,
            attn_groups=attn_groups,
            shared_layers=shared_layers,
            attn_layers=attn_layers,
            vllm_config=vllm_config,
        )

    if get_kvpp_allocation_plan(kv_cache_config) is not None:
        raise ValueError("KVPP requires unified KV cache allocation.")
    if any(
        _is_mla_cache_spec(_get_layer_kv_cache_spec(g.kv_cache_spec, n)) for g in attn_groups for n in g.layer_names
    ):
        raise ValueError(
            "MLA/SFA KV caches require unified KV cache allocation with a supported layer-compact layout, "
            f"got layout={layout.name}."
        )

    raw_tensors = _allocate_kv_cache(
        kv_cache_config,
        shared_layers=shared_layers,
        device=device,
    )

    caches = _reshape_kv_cache_v2(
        attn_groups=attn_groups,
        kv_cache_raw_tensors=raw_tensors,
        cache_dtype=vllm_config.cache_config.cache_dtype,
        kernel_block_sizes=kernel_block_sizes,
        shared_kv_cache_layers=shared_layers,
        kv_cache_config=kv_cache_config,
    )
    if vllm_version_is("0.36.0"):
        return caches
    group_sizes = tuple(
        layer_kernel_block_size(i, kernel_block_sizes) or group.block_size
        for i, group in enumerate(kv_cache_config.kv_cache_groups)
    )
    if not kv_cache_config.kv_cache_tensors:
        return KVCacheViews(caches, KVCacheMemory((), (), (), {}), group_sizes)
    # Ascend connectors register the layer tensors directly. Never expose
    # offsets from a single-buffer plan as addresses into disjoint buffers.
    return _SplitKVCacheViews(caches, group_sizes)


def _reshape_mamba_kv_cache(
    raw_cache: torch.Tensor,
    kv_cache_spec: MambaSpec,
) -> tuple[torch.Tensor, ...]:
    """Create logical state views over padded physical hybrid pages."""
    physical_page_size = (
        kv_cache_spec.page_size_padded if kv_cache_spec.page_size_padded is not None else kv_cache_spec.page_size_bytes
    )
    if raw_cache.numel() % physical_page_size:
        raise ValueError("Mamba cache allocation is not a whole number of physical pages.")
    num_blocks = raw_cache.numel() // physical_page_size
    cache_shapes = [(num_blocks, *shape) for shape in kv_cache_spec.shapes]
    return create_cache_component_views(
        raw_cache,
        cache_shapes,
        kv_cache_spec.dtypes,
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
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config, shared_kv_cache_layers)
    kv_caches: dict[str, Any] = {}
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

            if (
                type(kv_cache_spec) is FullAttentionSpec
                and kv_cache_spec.dtype == torch.float8_e4m3fn
                and is_c8_mxfp_kv_quant(vllm_config)
            ):
                raw_cache = kv_cache_raw_tensors[layer_name]
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError("C8_MXFP requires one combined raw allocation per layer.")
                kv_caches[layer_name] = mxfp_cache_views_for_spec(raw_cache, kv_cache_spec, kernel_block_size)
                continue

            raw_cache = kv_cache_raw_tensors[layer_name]
            if is_hidden_state_cache_spec(kv_cache_spec):
                # Single tensor for extract_hidden_states (no K/V split).
                # HiddenStateCacheSpec subclasses MLAAttentionSpec, so this
                # must run before the legacy MLA rejection guard.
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
                typed_cache = raw_cache.view(kv_cache_spec.dtype)
                page_size_padded = kv_cache_spec.page_size_padded
                if page_size_padded is not None:
                    dtype_size = get_dtype_size(kv_cache_spec.dtype)
                    page_stride = page_size_padded // dtype_size
                    strides = [1] * len(kv_cache_shape)
                    for dim_idx in range(len(kv_cache_shape) - 2, -1, -1):
                        strides[dim_idx] = strides[dim_idx + 1] * kv_cache_shape[dim_idx + 1]
                    strides[0] = page_stride
                    kv_caches[layer_name] = torch.as_strided(
                        typed_cache,
                        size=kv_cache_shape,
                        stride=tuple(strides),
                    )
                else:
                    kv_caches[layer_name] = typed_cache.view(kv_cache_shape)
                continue

            if isinstance(kv_cache_spec, MambaSpec):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError(f"Mamba cache for {layer_name} must use one raw tensor.")
                mamba_cache = _reshape_mamba_kv_cache(raw_cache, kv_cache_spec)
                if mamba_cache[0].shape[0] < kv_cache_config.num_blocks:
                    raise ValueError(f"Mamba cache for {layer_name} has fewer blocks than KVCacheManager.")
                kv_caches[layer_name] = mamba_cache
                logger.debug(
                    "[non-contiguous-kv-cache][mrv2] mamba layer=%s "
                    "logical_page=%s physical_page=%s shapes=%s strides=%s "
                    "contiguous=%s",
                    layer_name,
                    kv_cache_spec.page_size_bytes,
                    kv_cache_spec.page_size_padded,
                    [tuple(tensor.shape) for tensor in mamba_cache],
                    [tensor.stride() for tensor in mamba_cache],
                    [tensor.is_contiguous() for tensor in mamba_cache],
                )
                continue

            # In Step5, the per-request CSA tail ring (CircularBufferSpec) and the
            # per-block FP8 sparse summary page (FullAttentionSpec) carry
            # their geometry in the upstream spec fields; the typed page
            # view is the generic compute_layer_kv_cache_shape_bytes +
            # as_strided reshape, and the layers unpack it themselves in
            # bind_kv_cache.
            if layer_name.endswith((".csa_tail_ring", ".sparse_summary_cache")):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError(f"Step5 auxiliary cache for {layer_name} must use one raw tensor.")
                page_bytes = kv_cache_spec.page_size_bytes
                shape = compute_layer_kv_cache_shape_bytes(kv_cache_spec, kv_cache_config.num_blocks)
                if math.prod(shape[1:]) > page_bytes:
                    raise ValueError(
                        f"Step5 auxiliary cache view for {layer_name} must "
                        f"fit inside one {page_bytes}-byte physical page."
                    )
                strides = [page_bytes, *torch.empty(shape[1:]).stride()]
                kv_caches[layer_name] = torch.as_strided(raw_cache, shape, tuple(strides)).view(kv_cache_spec.dtype)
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
            k_shape = kv_cache_shape[1:]
            v_shape = (
                *kv_cache_shape[1:-1],
                getattr(kv_cache_spec, "head_size_v", kv_cache_spec.head_size),
            )
            k_dtype = v_dtype = kv_cache_spec.dtype

            if isinstance(raw_cache, tuple):
                raw_k_tensor, raw_v_tensor = raw_cache
                k_cache = raw_k_tensor.view(k_dtype).view(k_shape)
                v_cache = raw_v_tensor.view(v_dtype).view(v_shape)
                kv_caches[layer_name] = (k_cache, v_cache)
            else:
                k_cache, v_cache = _reshape_combined_attention_kv_cache(
                    raw_cache,
                    kv_cache_shape,
                    k_dtype,
                    page_stride_bytes,
                    num_blocks_per_kv_block,
                    v_head_size=v_shape[-1],
                )
                kv_caches[layer_name] = (k_cache, v_cache)
                logger.debug(
                    "[non-contiguous-kv-cache][mrv2] attention layer=%s "
                    "shape=%s stride=%s k_contiguous=%s v_contiguous=%s",
                    layer_name,
                    tuple(kv_cache_shape),
                    (k_cache.stride(), v_cache.stride()),
                    k_cache.is_contiguous(),
                    v_cache.is_contiguous(),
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
    is_prefilling=None,
    seq_lens_cpu=None,
    *,
    attn_state=None,
    draft_index: int = 0,
    parallel_config=None,
    offload_kwargs=None,
    transform_model_metadata: Callable[[ModelSpecificAttnMetadata | None], ModelSpecificAttnMetadata | None]
    | None = None,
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
        if is_prefilling is not None:
            kwargs["is_prefilling"] = is_prefilling
        kwargs["attn_state"] = attn_state
        kwargs["draft_index"] = draft_index
        kwargs["parallel_config"] = parallel_config
        if seq_lens_cpu is not None:
            kwargs["seq_lens_np"] = seq_lens_cpu.numpy()
        if offload_kwargs is not None:
            kwargs.update(offload_kwargs)
        if transform_model_metadata is not None:
            kwargs["model_specific_attn_metadata"] = transform_model_metadata(
                kwargs.get("model_specific_attn_metadata")
            )
        return raw(*args, **kwargs)

    try:
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = build_attn_metadata
        yield
    finally:
        _BUILD_ATTN_METADATA_MODULE.build_attn_metadata = raw  # restore
