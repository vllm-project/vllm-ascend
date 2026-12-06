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
import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer  # type: ignore[import-not-found]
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
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    compute_layer_kv_cache_shape_bytes,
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
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadataBuilder
from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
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
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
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
from vllm_ascend.models.glm5next.cache_views import view_compressed_indexer_cache, view_kpool_tail_cache
from vllm_ascend.models.qwen4_exp.cache_config import (
    GDN,
    HIDDEN,
    PLE,
    QSA_COMPRESSED,
    QSA_MAIN,
    QSA_RAW,
    build_qwen4_kv_cache_layout,
    make_qsa_kernel_page_cache,
    make_slab_view,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.cache import uses_turboquant_groups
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
)
from vllm_ascend.worker.v2.huge1g_kv_allocator import (
    DEFAULT_SLAB_SLICE_ALIGNMENT,
    HUGE1G_PAGE_BYTES,
    Huge1GKVCacheSlabPool,
    active_huge1g_slab_pool,
    get_active_huge1g_slab_pool,
    is_huge1g_kv_cache_enabled,
    supports_huge1g_malloc,
    try_allocate_huge1g_int8_tensor,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig
    from vllm.v1.worker.utils import customize_layer_config

    from vllm_ascend.core.kv_cache_compat import bridge_attention_layout

QSAMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder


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
        if type(spec) in (FullAttentionSpec, SlidingWindowSpec) and not name.endswith((".sparse_summary_cache",))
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
    layer_type = AttentionLayerBase
    attn_layers = get_layers_from_vllm_config(vllm_config, layer_type)
    for layer_name, attn_module in attn_layers.items():
        if getattr(attn_module, "kv_sharing_target_layer_name", None):
            continue

        if vllm_version_is("0.34.0"):
            spec = attn_module.get_kv_cache_spec(vllm_config)
            sliding = isinstance(spec, SlidingWindowSpec)
        else:
            config = attn_module.get_kv_cache_config(vllm_config)
            if config is None:
                continue
            spec = config.spec
            sliding = issubclass(config.manager_cls, SlidingWindowManager)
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
            if vllm_version_is("0.34.0"):
                spec = attn_module.get_kv_cache_spec(layer_config)
            else:
                config = attn_module.get_kv_cache_config(layer_config)
                assert config is not None
                spec = config.spec
        if spec is None:
            continue

        # Speculator.load_model marks draft modules before cache planning.
        # Apply the upstream ownership tag before Ascend rebuilds MLA specs.
        if vllm_version_is("0.34.0"):
            if attn_module.is_draft_layer:
                spec = replace(spec, is_draft=True)
        else:
            configs[layer_name] = replace(config, is_draft=config.is_draft or attn_module.is_draft_layer)

        if isinstance(spec, MambaSpec):
            # Keep Mamba groups after attention groups. Ascend graph parameter
            # updates rely on this stable backend ordering.
            mamba_specs[layer_name] = spec
            continue

        if isinstance(attn_module, MLAAttention) and vllm_config.attention_config.hisparse_config is not None:
            # Keep Core's row-packed source spec and actual index-group ownership.
            source_layout: dict[str, Any] = {}
            if getattr(attn_module.impl, "enable_sparse_sfa_c8", False):
                from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

                source_layout.update(head_size=C8_ROW_BYTES, dtype=attn_module.impl.c8_cache_dtype)
            kv_cache_spec[layer_name] = replace(
                spec, is_index_group_leader=attn_module.hisparse_cache.runtime.is_group_leader, **source_layout
            )
            continue
        if isinstance(spec, AttentionSpec):
            # Match upstream customization, including kernel-block stride alignment.
            if vllm_version_is("0.34.0"):
                spec = customize_attention_spec(attn_module.get_attn_backend(), spec)
            else:
                config = customize_layer_config(attn_module.get_attn_backend(), configs[layer_name], layer_name)
                configs[layer_name] = config
                spec = config.spec
        full_attention = (
            type(spec) is FullAttentionSpec
            if vllm_version_is("0.34.0")
            else type(spec) is AttentionSpec and config.manager_cls is FullAttentionManager
        )
        if full_attention and is_c8_mxfp_kv_quant(vllm_config):
            spec = mxfp_cache_spec(spec)
        if not vllm_version_is("0.34.0"):
            spec = bridge_attention_layout(replace(configs[layer_name], spec=spec))
        kv_cache_spec[layer_name] = spec
        if isinstance(spec, AttentionSpec) and getattr(attn_module, "align_kv_cache_with_mamba", True):
            attention_layer_names.append(layer_name)
            continue

    # Recurrent layers with a dedicated planner preserve their native pages until placement.
    if mamba_specs and not any(
        getattr(attn_layers[name], "defer_hybrid_cache_alignment", False) is True for name in mamba_specs
    ):
        if any(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in kv_cache_spec.values()):
            # K3.1 recurrent padding is settled by NPUPlatform before the
            # layers construct their specs. Keep indexer/draft pages native.
            kv_cache_spec.update(mamba_specs)
            return kv_cache_spec, configs
        # QSA/CSA hybrid models (descriptor-native cache owners) need
        # the descriptor-native cache alignment: every align_kv_cache_with_mamba
        # attention layer (including the QSA main owners) pads its page up
        # to the Mamba page, while Mamba keeps its own page size. The
        # Qwen4 hybrid planner and the upstream page-size unification then
        # receive the same geometry the Qwen4 cache planner requires.
        descriptor_native_attn = {
            name
            for name, layer in attn_layers.items()
            if isinstance(kv_cache_spec.get(name), AttentionSpec)
            and getattr(layer.get_attn_backend(), "uses_descriptor_cache_view", False)
        }
        if descriptor_native_attn:
            mamba_page_size = max(spec.page_size_bytes for spec in mamba_specs.values())
            for layer_name in attention_layer_names:
                spec = kv_cache_spec[layer_name]
                if spec.page_size_bytes < mamba_page_size:
                    kv_cache_spec[layer_name] = replace(spec, page_size_padded=mamba_page_size)
        else:
            _align_hybrid_attention_page_sizes(kv_cache_spec)
            common_page_size = max(spec.page_size_bytes for spec in (*kv_cache_spec.values(), *mamba_specs.values()))
            for layer_name in attention_layer_names:
                spec = kv_cache_spec[layer_name]
                page_size_padded = (
                    common_page_size if spec.page_size_bytes < common_page_size else spec.page_size_padded
                )
                kv_cache_spec[layer_name] = replace(spec, page_size_padded=page_size_padded)
            for layer_name, spec in mamba_specs.items():
                if spec.page_size_bytes < common_page_size:
                    mamba_specs[layer_name] = replace(spec, page_size_padded=common_page_size)
    kv_cache_spec.update(mamba_specs)

    if vllm_config.attention_config.hisparse_config is not None:
        from vllm.v1.hisparse.binding import resolve_hisparse_specs

        from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs

        packed_row_bytes = None
        if get_ascend_config().enable_sparse_sfa_c8:
            from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

            packed_row_bytes = C8_ROW_BYTES
        if vllm_version_is("0.34.0"):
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
    causal: bool | Mapping[int, bool] = True,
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
        if seq_lens_cpu_upper_bound is not None:
            # FIA needs a CPU-side seq_lens upper bound for each request when
            # speculative decoding does not provide exact CPU sequence lengths.
            seq_lens_np = seq_lens_cpu_upper_bound[:num_reqs].numpy()
        else:
            # The batch maximum is a looser bound and can further reduce
            # FIA accuracy by overstating individual KV sequence lengths.
            seq_lens_np = np.full(num_reqs, max_seq_len, dtype=np.int32)

    seq_lens_cpu = torch.from_numpy(seq_lens_np)[:num_reqs]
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
    common_v41_batch_metadata: dict[str, Any] = {}
    kv_cache_groups = kv_cache_config.kv_cache_groups
    batch_tq_slots = uses_turboquant_groups(kv_cache_groups)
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
                    [
                        (layout.first_spec if isinstance(layout, UniformTypeKVCacheSpecs) else layout).num_states
                        for layout in map(get_group_layout, kv_cache_groups)
                    ],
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
        slot_mapping = slot_mappings[i]
        # Hybrid drafters can configure causality per KV cache group.
        group_causal = causal if isinstance(causal, bool) else causal.get(i, True)
        common_v41_metadata: dict[str, Any] = {}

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
                # Only query overrides affect SMLA; unrelated model-specific
                # fields must not disable sharing of batch coordinates or RoPE.
                smla_override = bool(
                    {"replay_start", "replay_max_seq_len", "replay_seq_lens", "ori_sparse_indices", "num_query_heads"}
                    & attn_metadata_extra_kwargs.keys()
                )
                attn_metadata_extra_kwargs.update(
                    num_actual_reqs=num_actual_reqs,
                    skip_ring_state_update=skip_ring_state_update,
                    common_v41_metadata=common_v41_metadata,
                    common_v41_batch_metadata=common_v41_batch_metadata,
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

    def component_view(shape, offset_bytes):
        dense_strides = [math.prod(shape[dim + 1 :]) for dim in range(len(shape))]
        return torch.as_strided(
            typed_cache,
            size=shape,
            stride=(slot_stride_bytes // dtype_size, *dense_strides[1:]),
            storage_offset=(storage_offset_bytes + offset_bytes) // dtype_size,
        )

    return component_view(k_shape, 0), component_view(v_shape, k_block_bytes)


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
    dense_strides = [math.prod(kv_cache_shape[dim + 1 :]) for dim in range(len(kv_cache_shape))]
    combined_cache = torch.as_strided(
        raw_cache.view(dtype),
        size=kv_cache_shape,
        stride=(
            hidden_size,
            kernel_stride_bytes // dtype_size,
            *dense_strides[2:],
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
    """Allocate an int8 raw cache tensor.

    When KV transfer is enabled, the returned tensor's data_ptr is aligned
    to `alignment`. This keeps the original Mooncake/ADXL alignment behavior.
    When a 1 GiB hugepage slab pool is active on NPU, carves an aligned slice
    out of the shared slab; for standalone >= 1 GiB backing allocations, tries
    1 GiB hugepage allocation directly with transparent fallback to
    ``torch.zeros``.
    """
    if numel <= 0:
        raise ValueError(f"Invalid cache tensor size: {numel}")

    vllm_config = get_current_vllm_config()
    needs_transfer_alignment = vllm_config.kv_transfer_config is not None
    slice_alignment = alignment if needs_transfer_alignment else DEFAULT_SLAB_SLICE_ALIGNMENT

    resolved_device = torch.device(device)
    pool = get_active_huge1g_slab_pool()
    if pool is not None and pool.device == resolved_device:
        view = pool.allocate(numel, slice_alignment)
        if view is not None:
            return view
    elif numel >= HUGE1G_PAGE_BYTES and (not needs_transfer_alignment or alignment <= HUGE1G_PAGE_BYTES):
        huge_tensor = try_allocate_huge1g_int8_tensor(
            numel,
            resolved_device,
            vllm_config=vllm_config,
            zero_init=True,
        )
        if huge_tensor is not None and (not needs_transfer_alignment or huge_tensor.data_ptr() % alignment == 0):
            return huge_tensor

    if not needs_transfer_alignment:
        return torch.zeros(numel, dtype=torch.int8, device=device)

    raw_tensor = torch.zeros(
        numel + alignment,
        dtype=torch.int8,
        device=device,
    )
    return _align_memory(raw_tensor, alignment)[:numel]


def _allocate_sparse_c8_indexer_tensors(
    dsa_k_tensor_size: int,
    dsa_k_scale_tensor_size: int,
    alignment: int,
    scale_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate dsa_k and dsa_k_scale from one aligned int8 raw allocation.

    Both returned tensors are logical views into the same underlying storage:

        sparse_c8_raw
            ├── dsa_k_tensor        int8 raw bytes
            └── dsa_k_scale_tensor  scale dtype raw bytes stored as int8 view

    `dsa_k_scale_tensor` is still returned as int8 raw storage. Later reshape
    code should continue to use:

        raw_dsa_k_scale_tensor.view(scale_dtype).view(scale_shape)

    This reduces HCCL/Mooncake registration count because register_buffer
    can merge these two views into one registered memory range.
    """
    if dsa_k_tensor_size <= 0:
        raise ValueError(f"Invalid dsa_k_tensor_size: {dsa_k_tensor_size}")
    if dsa_k_scale_tensor_size <= 0:
        raise ValueError(f"Invalid dsa_k_scale_tensor_size: {dsa_k_scale_tensor_size}")

    scale_dtype_size = torch.empty((), dtype=scale_dtype).element_size()

    # Ensure the scale view starts at an address aligned for scale_dtype.
    scale_offset = _align_up(dsa_k_tensor_size, scale_dtype_size)
    total_raw_size = scale_offset + dsa_k_scale_tensor_size

    sparse_c8_raw_tensor = _allocate_int8_cache_tensor(
        total_raw_size,
        alignment,
        device,
    )

    dsa_k_tensor = sparse_c8_raw_tensor[:dsa_k_tensor_size]
    dsa_k_scale_tensor = sparse_c8_raw_tensor[scale_offset : scale_offset + dsa_k_scale_tensor_size]

    assert dsa_k_tensor.is_contiguous()
    assert dsa_k_scale_tensor.is_contiguous()
    assert dsa_k_scale_tensor.data_ptr() % scale_dtype_size == 0
    assert dsa_k_scale_tensor.numel() % scale_dtype_size == 0

    return dsa_k_tensor, dsa_k_scale_tensor


def _uses_single_raw_mla_cache(
    vllm_config: VllmConfig,
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
) -> bool:
    """Whether an MLA layer uses the Ascend single raw backing protocol."""
    if not isinstance(kv_cache_spec, AscendMLAAttentionSpec):
        return False
    if not kv_cache_spec.supports_single_raw_backing:
        return False
    if not use_component_major_mla_pd_layout(vllm_config):
        return False

    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase, [layer_name])
    attn_module = attn_layers.get(layer_name)
    if attn_module is None:
        return False
    if not isinstance(attn_module, MLAAttention):
        return False
    if getattr(attn_module, "indexer", None) is not None:
        return False
    impl = getattr(attn_module, "impl", None)
    if getattr(impl, "use_pcp", False) or getattr(impl, "is_pcp_decode_sharded", False):
        # PCP gathers and sharded-decode writes still use the legacy
        # preprocessing contract. Keep their allocation compatible with it.
        return False
    if getattr(impl, "use_flashmla", False):
        # The external reader retains its fused-cache contract, including
        # DCP. Native FIA continues to follow the dependency's exclusions.
        return True
    if enable_sfa(vllm_config):
        return False
    return supports_strided_mla_cache(vllm_config, attn_module, kv_cache_spec)


def can_share_full_and_sliding_kv_cache(vllm_config: VllmConfig, specs: Iterable[KVCacheSpec]) -> bool:
    """Keep Gemma 4's budget and the V2 runner on the same dense layout.

    Equal physical pages let full and sliding-window groups overlay the same
    pool even when their head dimensions and tokens per block differ. Keep
    specialized/quantized caches and distributed transfer on their existing
    allocation paths. Limit this regression fix to Gemma 4 so other models
    retain their existing allocation behavior.
    """
    model_config = getattr(vllm_config, "model_config", None)
    text_config = getattr(model_config, "hf_text_config", None)
    if getattr(text_config, "model_type", None) != "gemma4_text":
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
    specs = _get_layer_kv_cache_specs(kv_cache_config)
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


def _estimate_kv_cache_pool_bytes(
    kv_cache_config: KVCacheConfig,
    layer_kv_cache_spec: Mapping[str, KVCacheSpec],
    vllm_config: VllmConfig,
    slice_alignment: int,
) -> int:
    """Estimate total aligned device bytes for `_allocate_kv_cache`.

    Used to size one contiguous 1 GiB hugepage slab for multi-layer or
    multi-descriptor KV pools so per-layer allocations do not round up to
    1 GiB individually. Single-backing layouts return 0 and allocate directly
    in `_allocate_int8_cache_tensor`.
    """
    reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
    if reuse_layout is not None:
        return sum(_align_up(t.size, slice_alignment) for t in reuse_layout.kv_cache_tensors)

    if not enable_sfa(vllm_config) and can_share_full_and_sliding_kv_cache(vllm_config, layer_kv_cache_spec.values()):
        return 0

    uses_padded_page_layout = requires_padded_page_layout(layer_kv_cache_spec.values())
    has_shared_slot_descriptors = any(descriptor.layer_stride == 0 for descriptor in kv_cache_config.kv_cache_tensors)
    if uses_padded_page_layout and has_shared_slot_descriptors:
        return sum(_align_up(descriptor.size, slice_alignment) for descriptor in kv_cache_config.kv_cache_tensors)

    qwen4_cache_layout = build_qwen4_kv_cache_layout(
        kv_cache_config.kv_cache_groups,
        kv_cache_config.num_blocks,
    )
    if qwen4_cache_layout is not None:
        total = _align_up(
            qwen4_cache_layout.slot_count * qwen4_cache_layout.slot_backing_size,
            slice_alignment,
        )
        for cache_owner in qwen4_cache_layout.owners:
            if cache_owner.role in (PLE, HIDDEN):
                size = (
                    cache_owner.spec.state_content_size_bytes
                    if isinstance(cache_owner.spec, MambaSpec)
                    else cache_owner.spec.page_size_bytes
                )
                total += _align_up(kv_cache_config.num_blocks * size, slice_alignment)
        return total

    has_mamba = any(isinstance(spec, MambaSpec) for spec in layer_kv_cache_spec.values())
    has_attention = any(isinstance(spec, AttentionSpec) for spec in layer_kv_cache_spec.values())
    use_hybrid_layout = has_mamba and has_attention
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    is_paired_sfa = getattr(hf_config, "model_type", None) == "kimi_k31"

    total = 0
    has_hybrid_backing = False
    if (use_hybrid_layout or is_paired_sfa) and kv_cache_config.kv_cache_tensors:
        has_hybrid_backing = True
        total += _align_up(kv_cache_config.kv_cache_tensors[0].size, slice_alignment)

    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    is_step_model = getattr(text_config, "model_type", None) in (
        "step3p5",
        "step3p7",
        "step5",
        "step5_vl",
        "step5_mtp",
    )
    seen_step_keys: set[int] = set()
    attn_layers: dict[str, AttentionLayerBase] | None = None

    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        shared_names = get_kv_cache_tensor_layers(kv_cache_tensor)
        if not shared_names:
            continue

        if any(isinstance(layer_kv_cache_spec[name], AscendIndexerKPoolTailSpec) for name in shared_names):
            total += _align_up(kv_cache_tensor.size, slice_alignment)
            continue

        if any(is_hidden_state_cache_spec(layer_kv_cache_spec[ln]) for ln in shared_names):
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                if is_hidden_state_cache_spec(layer_spec) or not has_hybrid_backing:
                    total += _align_up(kv_cache_config.num_blocks * layer_spec.page_size_bytes, slice_alignment)
            continue

        if is_step_model:
            backing_key = kv_cache_tensor.size
            if backing_key not in seen_step_keys:
                seen_step_keys.add(backing_key)
                total += _align_up(kv_cache_tensor.size, slice_alignment)
            continue

        if has_hybrid_backing:
            continue

        contains_mamba = any(isinstance(layer_kv_cache_spec[layer_name], MambaSpec) for layer_name in shared_names)
        if contains_mamba or use_hybrid_layout:
            total += _align_up(kv_cache_tensor.size, slice_alignment)
            continue

        example_layer_name = shared_names[0]
        example_spec = layer_kv_cache_spec[example_layer_name]

        if isinstance(example_spec, AscendSFAIndexerCacheSpec):
            num_blocks = kv_cache_config.num_blocks
            k_tensor_size = (
                num_blocks
                * example_spec.sfa_dcp_replicated_indexer_size
                * example_spec.block_size
                * example_spec.num_kv_heads
                * example_spec.head_size
                * get_dtype_size(example_spec.dtype)
            )
            if example_spec.scale_dim:
                scale_tensor_size = (
                    num_blocks
                    * example_spec.sfa_dcp_replicated_indexer_size
                    * example_spec.block_size
                    * example_spec.num_kv_heads
                    * example_spec.scale_dim
                    * get_dtype_size(example_spec.scale_dtype)
                )
                scale_dtype_size = get_dtype_size(example_spec.scale_dtype)
                per_layer = _align_up(k_tensor_size, scale_dtype_size) + scale_tensor_size
            else:
                per_layer = k_tensor_size
            total += len(shared_names) * _align_up(per_layer, slice_alignment)
            continue

        if all(
            _uses_single_raw_mla_cache(vllm_config, layer_name, layer_kv_cache_spec[layer_name])
            for layer_name in shared_names
        ):
            for layer_name in shared_names:
                raw_size = kv_cache_config.num_blocks * layer_kv_cache_spec[layer_name].page_size_bytes
                total += _align_up(raw_size, slice_alignment)
            continue

        kv_cache_tensor_size = kv_cache_config.num_blocks * example_spec.page_size_bytes
        if getattr(example_spec, "store_on_host", False):
            if get_ascend_config().sparse_kv_offload_config.keep_device_kv_cache:
                for layer_name in shared_names:
                    layer_spec = layer_kv_cache_spec[layer_name]
                    k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, layer_spec)
                    k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                    layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                    total += _align_up(int(layer_size // k_factor), slice_alignment)
                    total += _align_up(int(layer_size // v_factor), slice_alignment)
            continue

        if enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(example_spec):
            total += len(shared_names) * _align_up(kv_cache_tensor_size, slice_alignment)
            continue

        if type(example_spec) is FullAttentionSpec and not enable_sfa(vllm_config):
            use_dcp = getattr(getattr(vllm_config, "parallel_config", None), "decode_context_parallel_size", 1) > 1
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if type(layer_spec) is not FullAttentionSpec or is_c8_mxfp_kv_quant(vllm_config):
                    total += _align_up(layer_size, slice_alignment)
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
                    total += _align_up(layer_size, slice_alignment)
                    continue
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, layer_spec)
                if enable_fa_quant(vllm_config):
                    k_factor, v_factor = vllm_config.quant_config.get_kv_quant_split_factor(layer_name, [k_dim, v_dim])
                else:
                    k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                total += _align_up(int(layer_size // k_factor), slice_alignment)
                total += _align_up(int(layer_size // v_factor), slice_alignment)
            continue

        k_dim, v_dim = _get_attention_kv_cache_dims(example_layer_name, example_spec)
        if enable_fa_quant(vllm_config):
            k_factor, v_factor = vllm_config.quant_config.get_kv_quant_split_factor(example_layer_name, [k_dim, v_dim])
        else:
            k_factor, v_factor = calc_split_factor([k_dim, v_dim])
        k_size = int(kv_cache_tensor_size // k_factor)
        v_size = int(kv_cache_tensor_size // v_factor)
        total += len(shared_names) * (_align_up(k_size, slice_alignment) + _align_up(v_size, slice_alignment))

    return total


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
    if KVPPConfig.from_vllm_config(vllm_config).size > 1:
        caches = allocate_kvpp_cache(vllm_config, kv_cache_config, device)
        specs = _get_layer_kv_cache_specs(kv_cache_config)
        # Indexer reshape expects a tuple even without a quantization scale.
        # Single-component main MLA caches still use a raw Tensor.
        return {
            name: parts if isinstance(specs[name], AscendSFAIndexerCacheSpec) or len(parts) > 1 else parts[0]
            for name, parts in caches.items()
        }
    # prefill disaggregation need the addr of cache tensor be aligned with 2M
    alignment = KV_CACHE_BUFFER_ALIGNMENT
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config)

    resolved_device = torch.device(device)
    slab_pool: Huge1GKVCacheSlabPool | None = None
    if resolved_device.type == "npu" and is_huge1g_kv_cache_enabled(vllm_config) and supports_huge1g_malloc():
        slice_alignment = alignment if vllm_config.kv_transfer_config is not None else DEFAULT_SLAB_SLICE_ALIGNMENT
        total_bytes = _estimate_kv_cache_pool_bytes(
            kv_cache_config=kv_cache_config,
            layer_kv_cache_spec=layer_kv_cache_spec,
            vllm_config=vllm_config,
            slice_alignment=slice_alignment,
        )
        if total_bytes >= HUGE1G_PAGE_BYTES:
            slab_pool = Huge1GKVCacheSlabPool.try_create(
                total_bytes,
                resolved_device,
                min_slice_alignment=slice_alignment,
                vllm_config=vllm_config,
                allow_partial=True,
            )

    with active_huge1g_slab_pool(slab_pool):
        raw_tensors = _allocate_kv_cache_impl(
            kv_cache_config=kv_cache_config,
            shared_layers=shared_layers,
            device=device,
            vllm_config=vllm_config,
            alignment=alignment,
            layer_kv_cache_spec=layer_kv_cache_spec,
        )
    if slab_pool is not None and slab_pool.overflow_count > 0:
        logger.warning(
            "1 GiB hugepage KV cache slab pool served %d allocations (%.2f / %.2f GiB used) "
            "with %d tail allocations falling back to default NPU allocator.",
            slab_pool.alloc_count,
            slab_pool.used_bytes / (1 << 30),
            slab_pool.capacity_bytes / (1 << 30),
            slab_pool.overflow_count,
        )
    return raw_tensors


def _allocate_kv_cache_impl(
    kv_cache_config: KVCacheConfig,
    shared_layers: dict[str, str],
    device: torch.device,
    vllm_config: VllmConfig,
    alignment: int,
    layer_kv_cache_spec: dict[str, KVCacheSpec],
) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
    # init kv cache tensors
    kv_cache_raw_tensors: dict[str, Any] = {}
    reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
    if reuse_layout is not None:
        return allocate_cache_backing(
            kv_cache_config,
            layer_kv_cache_spec,
            lambda size: _allocate_int8_cache_tensor(size, alignment, device),
            reuse_layout.cache_view_sizes,
        )

    attn_layers: dict[str, AttentionLayerBase] | None = None
    # Gemma 4 full/sliding groups share one pool while retaining contiguous
    # K/V views. The worker keeps the full budget only for this V2 path.
    if not enable_sfa(vllm_config) and can_share_full_and_sliding_kv_cache(vllm_config, layer_kv_cache_spec.values()):
        return allocate_shared_attention_kv_cache(
            kv_cache_config,
            lambda size: _allocate_int8_cache_tensor(size, alignment, device),
        )
    uses_padded_page_layout = requires_padded_page_layout(layer_kv_cache_spec.values())
    has_shared_slot_descriptors = any(descriptor.layer_stride == 0 for descriptor in kv_cache_config.kv_cache_tensors)
    # GLM-Next emits one descriptor for each physical cache slot. Layers
    # listed by a descriptor deliberately alias that slot even when they
    # belong to different scheduler groups (for example MLA and Mamba, or
    # the compressed indexer and its state cache). This differs from the
    # generic main layout, which treats descriptor layers as independent
    # regions within one common backing.
    if uses_padded_page_layout and has_shared_slot_descriptors:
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
            backing = _allocate_int8_cache_tensor(descriptor.size, alignment, device)
            for name in get_kv_cache_tensor_layers(descriptor):
                kv_cache_raw_tensors[name] = backing
        return kv_cache_raw_tensors
    has_mamba = any(isinstance(spec, MambaSpec) for spec in layer_kv_cache_spec.values())
    has_attention = any(isinstance(spec, AttentionSpec) for spec in layer_kv_cache_spec.values())
    use_hybrid_layout = has_mamba and has_attention
    # Step-3.5/3.7 lay out their attention groups as views into one common
    # backing allocation. The group count is derived from kv_cache_config
    # below rather than being fixed here.
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    is_step_model = getattr(text_config, "model_type", None) in (
        "step3p5",
        "step3p7",
        "step5",
        "step5_vl",
        "step5_mtp",
    )

    # Qwen4 QSA hybrids (Qwen3.8 Flash Next): use the model-owned planner and
    # build the layout from the cache groups themselves. Allocate
    # slot_count shared slabs plus one dense bank per PLE/hidden owner.
    # Reshape must preserve the physical byte strides used by this planner.
    qwen4_cache_layout = build_qwen4_kv_cache_layout(
        kv_cache_config.kv_cache_groups,
        kv_cache_config.num_blocks,
    )
    if qwen4_cache_layout is not None:
        backing = _allocate_int8_cache_tensor(
            qwen4_cache_layout.slot_count * qwen4_cache_layout.slot_backing_size,
            alignment,
            device,
        )
        for cache_owner in qwen4_cache_layout.owners:
            if cache_owner.role in (PLE, HIDDEN):
                # PLE indexed updates require dense blocks; r2's larger
                # stride would materialize the entire state pool.
                size = (
                    cache_owner.spec.state_content_size_bytes
                    if isinstance(cache_owner.spec, MambaSpec)
                    else cache_owner.spec.page_size_bytes
                )
                kv_cache_raw_tensors[cache_owner.layer_name] = _allocate_int8_cache_tensor(
                    kv_cache_config.num_blocks * size, alignment, device
                )
            else:
                kv_cache_raw_tensors[cache_owner.layer_name] = backing
        return kv_cache_raw_tensors

    # Hybrid groups share one backing; descriptors carry per-layer offsets.
    hybrid_backing: torch.Tensor | None = None
    step_backings: dict[tuple[int, int], torch.Tensor] = {}
    # Match the paired planner's model scope. Generic DeepSeek/GLM SFA groups
    # also contain MLA and indexer specs, but retain independent allocations.
    # K3.1 PP ranks with only recurrent or draft layers still use paired backing.
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    is_paired_sfa = getattr(hf_config, "model_type", None) == "kimi_k31"
    if use_hybrid_layout or is_paired_sfa:
        hybrid_backing = _allocate_int8_cache_tensor(kv_cache_config.kv_cache_tensors[0].size, alignment, device)

    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        shared_names = get_kv_cache_tensor_layers(kv_cache_tensor)
        if not shared_names:
            continue

        if any(isinstance(layer_kv_cache_spec[name], AscendIndexerKPoolTailSpec) for name in shared_names):
            # The compressed indexer and request-private tail share a physical
            # small-page slot. Both need the same single backing allocation.
            raw_tensor = _allocate_int8_cache_tensor(kv_cache_tensor.size, alignment, device)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = raw_tensor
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
            # Step-3.5/3.7 describe interleaved full/sliding groups with
            # descriptors that all start at offset zero. Step5 additionally
            # splits the pool by page size (main 96 KiB pages alias one
            # backing exactly as before; the 32 KiB CSA tail ring and 4 KiB
            # sparse summary get their own).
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

        # Use one raw allocation for Mamba and hybrid caches. The reshape step
        # creates the V1-compatible contiguous state views and overlaps
        # Attention K/V with the aligned tail of the same buffer.
        contains_mamba = any(isinstance(layer_kv_cache_spec[layer_name], MambaSpec) for layer_name in shared_names)
        if contains_mamba or use_hybrid_layout:
            tensor = _allocate_int8_cache_tensor(kv_cache_tensor.size, alignment, device)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = tensor
            continue
        assert isinstance(example_spec, AttentionSpec)

        if isinstance(example_spec, AscendSFAIndexerCacheSpec):
            num_blocks = kv_cache_tensor.size // example_spec.page_size_bytes
            # vLLM #51718 packs all group layers into one tensor;
            # kv_cache_config.num_blocks is the per-layer block count.
            num_blocks = kv_cache_config.num_blocks

            k_tensor_size = (
                num_blocks
                * example_spec.sfa_dcp_replicated_indexer_size
                * example_spec.block_size
                * example_spec.num_kv_heads
                * example_spec.head_size
                * get_dtype_size(example_spec.dtype)
            )
            if example_spec.scale_dim:
                scale_tensor_size = (
                    num_blocks
                    * example_spec.sfa_dcp_replicated_indexer_size
                    * example_spec.block_size
                    * example_spec.num_kv_heads
                    * example_spec.scale_dim
                    * get_dtype_size(example_spec.scale_dtype)
                )
            else:
                scale_tensor_size = None
            # main: every layer owns its own region.
            for layer_name_inner in shared_names:
                if scale_tensor_size is not None:
                    kv_cache_raw_tensors[layer_name_inner] = _allocate_sparse_c8_indexer_tensors(
                        dsa_k_tensor_size=k_tensor_size,
                        dsa_k_scale_tensor_size=scale_tensor_size,
                        alignment=alignment,
                        scale_dtype=example_spec.scale_dtype,
                        device=device,
                    )
                else:
                    kv_cache_raw_tensors[layer_name_inner] = (
                        _allocate_int8_cache_tensor(k_tensor_size, alignment, device),
                    )

            continue

        if all(
            _uses_single_raw_mla_cache(vllm_config, layer_name, layer_kv_cache_spec[layer_name])
            for layer_name in shared_names
        ):
            for layer_name in shared_names:
                raw_size = kv_cache_config.num_blocks * layer_kv_cache_spec[layer_name].page_size_bytes
                kv_cache_raw_tensors[layer_name] = (_allocate_int8_cache_tensor(raw_size, alignment, device),)
            continue

        # vLLM #51718 packs all group layers into one tensor on main; the
        # per-layer size is the block count times this layer's own page size
        # (correct even when the tensor's group is not the largest group).
        kv_cache_tensor_size = kv_cache_config.num_blocks * example_spec.page_size_bytes
        # TODO:Subsequently, extend the `AttentionSpec` class in the vLLM community and remove these branches.
        if getattr(example_spec, "store_on_host", False):
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                if not getattr(layer_spec, "store_on_host", False):
                    raise ValueError("Sparse KV offload cannot share a cache allocation with device-resident layers")
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, layer_spec)
                k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                kv_cache_raw_tensors[layer_name] = allocate_kv_cache_tensors_for_sparse_kv_offload(
                    int(layer_size // k_factor),
                    int(layer_size // v_factor),
                    alignment,
                    get_tensor_model_parallel_rank(),
                    get_ascend_config().sparse_kv_offload_config.keep_device_kv_cache,
                    lambda size, align: _allocate_int8_cache_tensor(size, align, device),
                )
        elif enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(example_spec):
            k_size = kv_cache_tensor_size
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = _allocate_int8_cache_tensor(k_size, alignment, device)
        elif type(example_spec) is FullAttentionSpec and not enable_sfa(vllm_config):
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
                backend = layer.get_attn_backend() if layer is not None else None
                # TODO: Remove this DCP guard once DCP KV loading supports
                # the generic packed K/V cache layout.
                use_dcp = getattr(getattr(vllm_config, "parallel_config", None), "decode_context_parallel_size", 1) > 1
                if (
                    (backend is None or not backend.is_sparse())
                    and not use_dcp
                    and not requires_contiguous_pa_kv_cache(layer, vllm_config, layer_spec)
                ):
                    kv_cache_raw_tensors[layer_name] = _allocate_int8_cache_tensor(layer_size, alignment, device)
                    continue
                if layer_spec.page_size_bytes != layer_spec.real_page_size_bytes:
                    raise ValueError(
                        f"Sparse Attention backend for {layer_name} requires "
                        "unpadded FullAttention pages for contiguous K/V cache."
                    )
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, layer_spec)
                if enable_fa_quant(vllm_config):
                    k_factor, v_factor = vllm_config.quant_config.get_kv_quant_split_factor(layer_name, [k_dim, v_dim])
                else:
                    k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                k_size = int(layer_size // k_factor)
                v_size = int(layer_size // v_factor)
                k_tensor = _allocate_int8_cache_tensor(k_size, alignment, device)
                v_tensor = _allocate_int8_cache_tensor(v_size, alignment, device)
                kv_cache_raw_tensors[layer_name] = (k_tensor, v_tensor)
        else:
            k_dim, v_dim = _get_attention_kv_cache_dims(example_layer_name, example_spec)
            if enable_fa_quant(vllm_config):
                k_factor, v_factor = vllm_config.quant_config.get_kv_quant_split_factor(
                    example_layer_name, [k_dim, v_dim]
                )
            else:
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
        uses_contiguous = getattr(group.backend, "uses_contiguous_cache_components", False)
        for name in group.layer_names:
            descriptor, layer_index = placements[name]
            num_blocks = kv_cache_config.num_blocks_of(descriptor)
            start = descriptor.offset + layer_index * descriptor.layer_stride
            span = (num_blocks - 1) * descriptor.block_stride + spec.page_size_bytes
            if start < 0 or descriptor.block_stride < spec.page_size_bytes or start + span > backing.nbytes:
                raise ValueError(f"KV cache placement for {name} exceeds its backing allocation.")
            shapes = group.backend.get_runtime_shapes(
                spec,
                num_blocks,
                layout,
                kernel_block_size=kernel_block_size,
            )
            dtypes = (spec.dtype, spec.scale_dtype) if getattr(spec, "scale_dim", 0) else (spec.dtype,) * len(shapes)
            # Backend shapes describe bytes in [B, H, N, *inner, C]; kernels
            # consume [B, N, H, *inner, D] views in dtype elements.
            cache_shapes = [
                (blocks, tokens, heads, *inner, content_bytes // get_dtype_size(dtype))
                for (blocks, heads, tokens, *inner, content_bytes), dtype in zip(shapes, dtypes, strict=True)
            ]
            raw = backing[start : start + span]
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
            wrap_views = getattr(group.backend, "wrap_kv_cache_views", None)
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

    # Preserve the existing 2 MiB base-address alignment for KV transfer.
    logger.info("Allocating unified KV cache: %d bytes", backing_size)
    buf = _allocate_int8_cache_tensor(backing_size, KV_CACHE_BUFFER_ALIGNMENT, device)
    return create_kv_cache_runtime_views(
        kv_cache_config,
        buf,
        attn_groups,
        kernel_block_sizes,
        shared_layers,
        layout,
    )


def _uses_specialized_kv_allocator(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[AttentionGroup],
) -> bool:
    """KVPP, multi-group layerwise reuse, and sparse KV offload own dedicated layouts."""
    return (
        KVPPConfig.from_vllm_config(vllm_config).size > 1
        or (get_layerwise_reuse_layout(kv_cache_config) is not None and len(kv_cache_config.kv_cache_groups) > 1)
        or any(getattr(g.kv_cache_spec, "store_on_host", False) for g in attn_groups)
    )


def _can_use_glm_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
) -> bool:
    """Gate GLM's unified-pool path while legacy specialized modes remain active."""
    if _uses_specialized_kv_allocator(vllm_config, kv_cache_config, attn_groups):
        return False
    if is_c8_mxfp_kv_quant(vllm_config) or enable_fa_quant(vllm_config):
        return False
    strides = {name: d.block_stride for d in kv_cache_config.kv_cache_tensors for name in d.layers}
    return all(
        hasattr(g.backend, "get_runtime_shapes")
        and (
            not getattr(g.backend, "uses_contiguous_cache_components", False)
            or (
                getattr(g.kv_cache_spec, "page_size_padded", None) is None
                and all(strides.get(name) == g.kv_cache_spec.page_size_bytes for name in g.layer_names)
            )
        )
        for g, _ in _runtime_cache_groups(attn_groups, kernel_block_sizes)
    )


def allocate_kv_cache_main(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: Any,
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
    model_type = getattr(getattr(vllm_config.model_config, "hf_text_config", None), "model_type", None)
    if model_type in ("deepseek_v4", "deepseek_v41", "deepseek_v41_text"):
        return unified_allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes)

    attn_layers, shared_layers, attn_groups = _resolve_cache_attention_groups(
        vllm_config, kv_cache_config, kernel_block_sizes
    )

    if model_type == "glm_moe_dsa" and _can_use_glm_unified_kv_cache(
        vllm_config, kv_cache_config, attn_groups, kernel_block_sizes
    ):
        return unified_allocate_kv_cache(
            kv_cache_config,
            device,
            layout,
            kernel_block_sizes,
            attn_groups=attn_groups,
            shared_layers=shared_layers,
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


def _reshape_mamba_kv_cache(
    raw_cache: torch.Tensor,
    kv_cache_spec: MambaSpec,
) -> list[torch.Tensor]:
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
    # Qwen4 QSA hybrids (Qwen3.8 Flash Next) reconstruct every owner's
    # view from the same deterministic layout that _allocate_kv_cache used:
    # Shared slabs hold QSA/GDN slots and indexer regions; PLE/hidden banks are private.
    qwen4_cache_layout = build_qwen4_kv_cache_layout(
        kv_cache_config.kv_cache_groups,
        kv_cache_config.num_blocks,
    )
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

            if type(kv_cache_spec) is FullAttentionSpec and is_c8_mxfp_kv_quant(vllm_config):
                raw_cache = kv_cache_raw_tensors[layer_name]
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError("C8_MXFP requires one combined raw allocation per layer.")
                kv_caches[layer_name] = mxfp_cache_views_for_spec(raw_cache, kv_cache_spec, kernel_block_size)
                continue

            if qwen4_cache_layout is not None:
                # Model-owned Qwen4 hybrid view construction: each
                # owner addresses its role's regions inside its own slot of
                # the shared contiguous backing.
                owner = qwen4_cache_layout.owner(layer_name)
                raw_slab = kv_cache_raw_tensors[layer_name]
                if not isinstance(raw_slab, torch.Tensor):
                    raise ValueError(f"Qwen4 hybrid cache for {layer_name} must use one raw tensor.")
                slot_offset = owner.slot * qwen4_cache_layout.slot_backing_size
                if get_layerwise_reuse_layout(kv_cache_config) is not None and owner.role not in (PLE, HIDDEN):
                    # Reuse allocation already returns this owner's byte window.
                    # Keep component offsets relative to that window.
                    region_name = qwen4_cache_layout.region_name_for_owner(layer_name)
                    slot_offset = -qwen4_cache_layout.region(region_name).offset
                if owner.role == QSA_MAIN:
                    assert isinstance(kv_cache_spec, FullAttentionSpec)
                    region = qwen4_cache_layout.region("r0")
                    kv_caches[layer_name] = make_qsa_kernel_page_cache(
                        raw_slab,
                        dtype=kv_cache_spec.dtype,
                        num_blocks=kv_cache_config.num_blocks,
                        manager_block_size=kv_cache_spec.block_size,
                        kernel_block_size=kernel_block_size,
                        num_kv_heads=kv_cache_spec.num_kv_heads,
                        head_size=kv_cache_spec.head_size,
                        head_size_v=kv_cache_spec.head_size_v,
                        storage_offset=slot_offset + region.offset,
                        block_stride=region.block_stride,
                    )
                    continue
                if owner.role in (QSA_RAW, QSA_COMPRESSED):
                    assert isinstance(kv_cache_spec, AttentionSpec)
                    # ``tokens_per_state`` is the compressed cache's physical
                    # row ratio on current vLLM. QSA_RAW keeps the logical
                    # 768-token scheduler block; QSA_COMPRESSED stores
                    # block_size/ratio states per page.
                    storage_block_size = kv_cache_spec.block_size if owner.role == QSA_RAW else kv_cache_spec.num_states
                    region = qwen4_cache_layout.region("r4" if owner.role == QSA_RAW else "r5")
                    expected_page_bytes = (
                        storage_block_size
                        * kv_cache_spec.num_kv_heads
                        * kv_cache_spec.head_size
                        * get_dtype_size(kv_cache_spec.dtype)
                    )
                    if expected_page_bytes != region.page_size_bytes:
                        raise ValueError(
                            f"{layer_name} Qwen4 hybrid page mismatch: "
                            f"view={expected_page_bytes}, "
                            f"region={region.page_size_bytes}."
                        )
                    num_view_blocks = kv_cache_config.num_blocks
                    if owner.role == QSA_COMPRESSED:
                        # Match MRV2's virtual block table and builder spec:
                        # each kernel page owns selected_kernel_block_size / ratio keys.
                        kernel_pages = kv_cache_spec.block_size // selected_kernel_block_size
                        num_view_blocks *= kernel_pages
                        storage_block_size = kv_cache_spec.get_num_kernel_states(selected_kernel_block_size)
                    kv_caches[layer_name] = make_slab_view(
                        raw_slab,
                        dtype=kv_cache_spec.dtype,
                        num_blocks=num_view_blocks,
                        item_shape=(
                            kv_cache_spec.num_kv_heads,
                            storage_block_size,
                            kv_cache_spec.head_size,
                        ),
                        storage_offset=slot_offset + region.offset,
                    ).transpose(1, 2)
                    continue
                if owner.role == PLE:
                    assert isinstance(kv_cache_spec, MambaSpec)
                    kv_caches[layer_name] = [
                        make_slab_view(
                            raw_slab,
                            dtype=kv_cache_spec.dtypes[0],
                            num_blocks=kv_cache_config.num_blocks,
                            item_shape=tuple(kv_cache_spec.shapes[0]),
                            storage_offset=0,
                        )
                    ]
                    continue
                if owner.role == GDN:
                    assert isinstance(kv_cache_spec, MambaSpec)
                    region_names = ("r1", "r2")
                    if len(region_names) != len(kv_cache_spec.shapes):
                        raise RuntimeError(
                            f"Invalid Qwen4 hybrid Mamba role/shape for {layer_name}: "
                            f"role={owner.role}, shapes={kv_cache_spec.shapes}."
                        )
                    kv_caches[layer_name] = [
                        make_slab_view(
                            raw_slab,
                            dtype=dtype,
                            num_blocks=kv_cache_config.num_blocks,
                            item_shape=tuple(shape),
                            storage_offset=slot_offset + qwen4_cache_layout.region(region_name).offset,
                            block_stride=qwen4_cache_layout.region(region_name).block_stride,
                        )
                        for shape, dtype, region_name in zip(
                            kv_cache_spec.shapes,
                            kv_cache_spec.dtypes,
                            region_names,
                            strict=True,
                        )
                    ]
                    continue
                if owner.role != HIDDEN:
                    raise RuntimeError(f"Unsupported Qwen4 hybrid owner {owner}.")

            raw_cache = kv_cache_raw_tensors[layer_name]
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

            if isinstance(kv_cache_spec, AscendIndexerKPoolTailSpec):
                kv_caches[layer_name] = view_kpool_tail_cache(
                    layer_name, kv_cache_spec, raw_cache, kv_cache_config.num_blocks
                )
                continue
            if (
                isinstance(kv_cache_spec, AscendMLAAttentionSpec)
                and getattr(kv_cache_spec, "model_version", None) == "glm5_next"
                and get_kv_cache_compression_ratio(kv_cache_spec) > 1
            ):
                kv_caches[layer_name] = view_compressed_indexer_cache(
                    layer_name,
                    kv_cache_spec,
                    raw_cache,
                    group.backend,
                    kernel_block_size * get_kv_cache_compression_ratio(kv_cache_spec),
                )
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
            packed_sfa_main_cache = enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(kv_cache_spec)
            if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)) and (
                get_kv_cache_compression_ratio(kv_cache_spec) > 1
            ):
                raw_single = raw_cache[0] if isinstance(raw_cache, tuple) else raw_cache
                if isinstance(raw_cache, tuple) and len(raw_cache) != 1:
                    raise ValueError(f"Compressed indexer cache for {layer_name} must be a single tensor.")
                shape = tuple(kv_cache_shape)
                strides = [1] * len(shape)
                for dim_idx in range(len(shape) - 2, -1, -1):
                    strides[dim_idx] = strides[dim_idx + 1] * shape[dim_idx + 1]
                typed_slot = raw_single.view(kv_cache_spec.dtype)
                if strides[0] * shape[0] != typed_slot.numel():
                    raise ValueError(
                        f"Compressed indexer cache for {layer_name} does not exactly fill the small slot: "
                        f"packed={strides[0] * shape[0]} elements, slot={typed_slot.numel()}."
                    )
                cache = torch.as_strided(typed_slot, size=shape, stride=tuple(strides))
                kv_caches[layer_name] = (cache,)
                continue
            if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)):
                num_blocks_, block_size_, num_kv_heads, _ = kv_cache_shape
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, kv_cache_spec)
                k_shape: tuple[int, ...] = (num_blocks_, block_size_, num_kv_heads, k_dim)
                if packed_sfa_main_cache:
                    k_shape = (num_blocks_, block_size_, num_kv_heads, kv_cache_spec.head_size)
                    v_dim = 0
                v_shape: tuple[int, ...] = (num_blocks_, block_size_, num_kv_heads, v_dim)
            else:
                k_shape = kv_cache_shape[1:]
                v_shape = (
                    *kv_cache_shape[1:-1],
                    getattr(kv_cache_spec, "head_size_v", kv_cache_spec.head_size),
                )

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

            if packed_sfa_main_cache:
                raw_k_tensor = raw_cache
                # Allocation and the layer's reader/writer share this spec.
                k_dtype = kv_cache_spec.dtype
                k_cache = raw_k_tensor.view(k_dtype).view(k_shape)
                kv_caches[layer_name] = (k_cache,)
            elif isinstance(raw_cache, tuple):
                raw_k_tensor, raw_v_tensor = raw_cache
                k_cache = raw_k_tensor.view(k_dtype).view(k_shape)
                v_cache = raw_v_tensor.view(v_dtype).view(v_shape)
                kv_caches[layer_name] = (k_cache, v_cache)
            else:
                if k_dtype != v_dtype:
                    raise ValueError("Combined hybrid K/V cache requires matching K/V dtypes.")
                if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)):
                    k_cache, v_cache = _reshape_combined_mla_kv_cache(
                        raw_cache, k_shape, v_shape, k_dtype, page_stride_bytes, num_blocks_per_kv_block
                    )
                else:
                    k_cache, v_cache = _reshape_combined_attention_kv_cache(
                        raw_cache,
                        kv_cache_shape,
                        k_dtype,
                        page_stride_bytes,
                        num_blocks_per_kv_block,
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
