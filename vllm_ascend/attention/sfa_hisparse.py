# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend SFA execution over upstream HiSparse's resident and hot cache pool."""

import math
from dataclasses import dataclass
from functools import cached_property
from typing import cast

import torch
from torch.overrides import TorchFunctionMode
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan, HiSparseRuntime
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan as build_core_prefill_plan
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view
from vllm_ascend.hisparse.pcp import hisparse_write_target, prepare_pcp_query_metadata, prepare_pcp_query_states
from vllm_ascend.ops.triton.hisparse import _TRITON_SCATTER_MIN_REPRESENTATIVES, scatter_min_representatives
from vllm_ascend.utils import vllm_version_is

# Bound the temporary D2D packing workspace independently of prefill length.
_ATTENTION_CHUNK_ROWS = 32
_MAX_DECODE_REQUESTS = 32
# The packed QSFA tiling and compact prefetch count buffer both support 1024 rows.
_MAX_DECODE_ROWS = 1024
_TOPK = 2048


def finish_hisparse_kv_update(cache, metadata) -> None:
    """Publish real writes; capture forwards have no connector step to mirror.

    V2 runs both FULL-graph warmup and capture with runtime mode NONE.
    Preserve the device KV writes in those forwards, but leave Host mirror
    submission to the real connector step after graph replay.
    """
    if getattr(metadata, "hisparse_for_capture", False):
        return
    # Core finish_kv_update uses local query metadata; PCP mirror submission
    # must use gathered writes, which can include prefill from another rank.
    # Core exposes no backend hook to override this submission policy.
    if getattr(metadata, "hisparse_num_write_tokens", None) is None:
        cache.finish_kv_update()
    elif (
        not cache.dummy_batch
        and metadata.pcp_has_global_prefill
        and cache.submit_layer_mirror is not None
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
    ):
        cache.submit_layer_mirror()


def _supports_fused_decode(metadata, query: torch.Tensor, logical: torch.Tensor, *, max_query_len: int) -> bool:
    rows = metadata.num_decode_tokens
    # MTP verification appends query rows per request. On FULL graph capture,
    # the bucket can include padding that the resolver masks on replay.
    row_limit = min(_MAX_DECODE_ROWS, _MAX_DECODE_REQUESTS * max_query_len)
    return (
        metadata.num_prefills == 0
        and 1 <= metadata.num_decodes <= min(rows, _MAX_DECODE_REQUESTS)
        and 1 <= metadata.max_query_len <= max_query_len
        and rows <= row_limit
        and query.dtype == torch.bfloat16
        and query.ndim == 3
        and query.size(0) >= rows
        and 1 <= query.size(1) <= 64
        and query.size(2) == 512
        and logical.ndim == 2
        and logical.shape[0] >= rows
        and logical.shape[1] == _TOPK
    )


def _has_matching_query_rope(query: torch.Tensor, query_rope: torch.Tensor | None) -> bool:
    return query_rope is not None and query_rope.shape == (*query.shape[:-1], 64) and query_rope.dtype == query.dtype


def disjoint_pages(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Prove disjointness of strided page lanes, including interleaved HMA allocations."""
    if left.device != right.device:
        return False
    spans = []
    for tensor in (left, right):
        if (
            tensor.ndim != 3
            or min(tensor.shape) <= 0
            or tensor.stride(2) != 1
            or tensor.stride(1) != tensor.size(2)
            or tensor.stride(0) < tensor.size(1) * tensor.size(2)
        ):
            return False
        stride = tensor.stride(0) * tensor.element_size()
        page = tensor.size(1) * tensor.size(2) * tensor.element_size()
        start = tensor.data_ptr()
        spans.append((start, start + (tensor.size(0) - 1) * stride + page, stride, page))
    (a, a_end, a_stride, a_page), (b, b_end, b_stride, b_page) = spans
    if a_end <= b or b_end <= a:
        return True
    period = math.gcd(a_stride, b_stride)
    offset = (b - a) % period
    return a_page <= offset and offset + b_page <= period


def group_supported(group) -> bool:
    handles = group.caches
    if not group.has_indexer or len(handles) < 2 or any(cache.draft_layer for cache in handles):
        return False
    runtime_group = handles[0].runtime.index_group
    if [cache.runtime for cache in handles] != [runtime_group.leader, *runtime_group.followers]:
        return False
    for reader, target in zip(handles, handles[1:]):
        hot = target.runtime.hot.cache
        if (
            hot.dtype != torch.float8_e4m3fn
            or hot.ndim != 3
            or hot.size(2) != C8_ROW_BYTES
            or not disjoint_pages(reader.runtime.hot.cache, hot)
            or (reader.view is None and reader.block_table is not None)
            or (reader.view is not None and not disjoint_pages(reader.view.cache, hot))
        ):
            return False
    return True


def compact_plan(physical: torch.Tensor, shared):
    """Match the actual slice returned by Core, including its native decode row offset."""
    parent = shared.physical_topk_indices
    if physical.ndim != 2 or parent.ndim != 2 or parent.stride(0) <= 0:
        return None
    first, remainder = divmod(physical.storage_offset() - parent.storage_offset(), parent.stride(0))
    stop = first + physical.size(0)
    if remainder or first < 0 or stop > parent.size(0) or not cache_ops.same_view(physical, parent[first:stop]):
        return None
    return (
        shared.swap_host_physical_rows[first:stop],
        shared.swap_device_physical_rows[first:stop],
        shared.swap_counts[first:stop],
    )


class _PrefillSourceSelection(TorchFunctionMode):
    """Keep Core's prefill source selection on NPU with its original semantics.

    torch-npu 2.10.0.post7 / CANN 9.2.1 can interleave rows for ``x[:, ids]``
    when x has one column. index_select has the same semantics and returns
    correct rows. Its int64 scatter amin also falls back to CPU; use a scoped
    device atomic min for the representative-page reduction. Remove these
    workarounds when the supported device stack handles both operations.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if func is torch.Tensor.scatter_reduce_ and len(args) == 4:
            tensor, dim, index, source = args
            if (
                tensor.device.type == "npu"
                and dim == 0
                and options.get("reduce") == "amin"
                and options.get("include_self", True)
            ):
                return scatter_min_representatives(tensor, index, source)
        if func is torch.Tensor.__getitem__:
            tensor, index = args
            if (
                tensor.device.type == "npu"
                and tensor.ndim == 2
                and isinstance(index, tuple)
                and len(index) == 2
                and isinstance(index[0], slice)
                and index[0] == slice(None)
                and isinstance(index[1], torch.Tensor)
                and index[1].ndim == 1
            ):
                return torch.index_select(tensor, 1, index[1])
        return func(*args, **(kwargs or {}))


class AscendHiSparsePrefillStagingPlan(HiSparsePrefillStagingPlan):
    def ensure_gpu_sources(self, resident_state_rows, state_indices, resident_block_size) -> None:
        # Core retains source-key caching, representative-page selection and
        # current Resident/Host masks. The override affects only this call.
        with _PrefillSourceSelection():
            super().ensure_gpu_sources(resident_state_rows, state_indices, resident_block_size)


def build_hisparse_prefill_staging_plan(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    staging_block_capacity: int,
    first_request: int = 0,
) -> AscendHiSparsePrefillStagingPlan:
    request_offset = {} if vllm_version_is("0.34.0") else {"first_request": first_request}
    plan = build_core_prefill_plan(block_table, seq_lens, block_size, staging_block_capacity, **request_offset)
    return AscendHiSparsePrefillStagingPlan(
        block_table=plan.block_table,
        row_ids=plan.row_ids,
        dst_rows=plan.dst_rows,
        miss_mask=plan.miss_mask,
        block_size=plan.block_size,
        **request_offset,
    )


@dataclass
class AscendHiSparsePrefillMetadata:
    host_staging_plan: AscendHiSparsePrefillStagingPlan


@dataclass
class AscendHiSparseMetadata(AscendSFAMetadata):
    req_id_per_token: torch.Tensor | None = None
    num_reqs: int = 0
    prefill: AscendHiSparsePrefillMetadata | None = None
    prefill_valid_token_mask: torch.Tensor | None = None
    hisparse_for_capture: bool = False


class AscendHiSparseMetadataBuilder(AscendSFAMetadataBuilder):
    def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
        metadata = cast(AscendHiSparseMetadata, super().build_for_cudagraph_capture(common_attn_metadata, **kwargs))
        metadata.hisparse_for_capture = True
        return metadata

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, metadata_cls=AscendHiSparseMetadata, **kwargs)
        _TRITON_SCATTER_MIN_REPRESENTATIVES.register_warmup(vllm_config)
        self._request_row_buffers: dict[int | None, torch.Tensor] = {}
        if self.use_pcp:
            # Core PCP creates a new int64 idx_mapping per batch; the resolver
            # needs a fixed int32 input. Later draft decode uses Core's global map.
            self._pcp_request_state_indices = torch.empty(
                get_cp_max_num_reqs(vllm_config), dtype=torch.int32, device=device
            )
        self._row_capacity = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )

    def _build(
        self,
        common_attn_metadata,
        draft_index=None,
        pcp_context=None,
    ):
        metadata = cast(AscendHiSparseMetadata, super()._build(common_attn_metadata, draft_index, pcp_context))
        metadata.num_reqs = common_attn_metadata.num_reqs
        if draft_index not in self._request_row_buffers:
            self._request_row_buffers[draft_index] = torch.empty(
                self._row_capacity, device=self.device, dtype=torch.int32
            )
        # Use Core's device-boundary mapping with Ascend's padded input extent.
        # Keep separate backing storage for each captured MTP graph owner.
        # Map padding to the last request so prefill staging stays in bounds
        # after subtracting num_decodes. Actual query boundaries stay unchanged.
        metadata.req_id_per_token = compute_token_to_req_indices(
            metadata.query_start_loc,
            self._request_row_buffers[draft_index],
            metadata.num_input_tokens,
            metadata.num_input_tokens,
        )
        if pcp_context is not None:
            local_states = pcp_context.local_request_state_indices
            assert local_states is not None
            write_world_size = (
                get_pcp_group().world_size if needs_pcp_kv_gather(metadata, self.is_pcp_decode_sharded) else 1
            )
            prepare_pcp_query_metadata(metadata, self._pcp_request_state_indices, local_states, write_world_size)
        if metadata.num_prefills:
            # All layers in this metadata batch share the same token extent.
            rows = torch.arange(metadata.num_input_tokens, dtype=torch.int32, device=self.device)
            assert metadata.query_start_loc is not None
            metadata.prefill_valid_token_mask = rows[:, None] < metadata.query_start_loc[-1]
            seq_lens_cpu = metadata.seq_lens_cpu
            if seq_lens_cpu is None:
                # Capacity may use an upper bound; the staging plan receives
                # current device lengths to decide the actual copied rows.
                seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            if seq_lens_cpu is None:
                raise RuntimeError("HiSparse prefill requires scheduler sequence-length bounds on CPU")
            prefill_lens = seq_lens_cpu[metadata.num_decodes :]
            capacity = int(((prefill_lens + metadata.block_size - 1) // metadata.block_size).sum())
            metadata.prefill = AscendHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    metadata.block_table[metadata.num_decodes :],
                    metadata.seq_lens[metadata.num_decodes :],
                    metadata.block_size,
                    capacity,
                    metadata.num_decodes,
                )
            )
        return metadata


class AscendHiSparseImpl(AscendSFAImpl):
    """Keep HiSparse residency decisions on device, with an SFA layout bridge."""

    _enable_fused_prefetch = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.enable_sparse_sfa_turboquant:
            raise ValueError("Ascend HiSparse does not support TurboQuant")
        if self.enable_sparse_sfa_c8:
            if (
                self.c8_cache_dtype not in (torch.int8, torch.float8_e4m3fn)
                or (self.kv_lora_rank, self.qk_rope_head_dim) != (512, 64)
                or self.sfa_qsfa_tile_size != 128
            ):
                raise ValueError("HiSparse C8 requires native INT8/E4M3FN NoPE512/RoPE64 with FP32 scales")
        parallel = self.vllm_config.parallel_config
        if parallel.decode_context_parallel_size > 1:
            raise ValueError("Ascend HiSparse does not support DCP")
        builder = kwargs.get("index_group_builder")
        if builder is None:
            if self.topk_indices_buffer is None:
                raise ValueError("Ascend HiSparse requires a model sparse-index group")
            builder = SparseMLAIndexGroupBuilder(
                self.topk_indices_buffer,
                max_decode_rows=get_sparse_mla_index_group_max_rows(self.vllm_config),
            )
        if self.enable_sparse_sfa_c8:
            row_width = C8_ROW_BYTES
        else:
            row_width = self.kv_lora_rank + self.qk_rope_head_dim
        self.index_group, self.index_group_index = builder.register_layer(
            self.has_indexer and not self.skip_topk,
            self.vllm_config,
            row_width=row_width,
            kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
        )
        if not isinstance(self.index_group, HiSparseMLAIndexGroup):
            raise RuntimeError("Ascend HiSparse was initialized without a HiSparse index group")
        self.hisparse_cache = self.index_group.cache(self.index_group_index)
        spec = self.vllm_config.speculative_config
        self._fused_decode_query_len = 1 if spec is None else 1 + (spec.num_speculative_tokens or 0)
        self._enable_fused_prefetch = (
            self.enable_sparse_sfa_c8
            and self.c8_cache_dtype == torch.float8_e4m3fn
            and (spec is None or spec.method == "mtp")
            and not self.pcp_enabled
        )
        self.topk = self.index_group.logical_topk_indices.shape[-1]
        if self.topk % 128:
            raise ValueError("Ascend HiSparse SFA requires top-k to be divisible by 128")
        max_rows = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        self._kv_staging_capacity = (max_rows + 127) // 128 * 128

    @cached_property
    def _fused_prefetch_op(self):
        # Resolve lazily because cache binding registers the custom op.
        return getattr(torch.ops._C_ascend, "FusedPrefetchSFA", None) if self._enable_fused_prefetch else None

    def _fused_preprocess_type(self):
        # Reuse SFA's supported quantization/weight preparation. The HiSparse
        # handle supplies the final Resident cache and current write mapping.
        if self.enable_sparse_sfa_c8:
            from vllm_ascend.quantization.methods import (
                AscendW8A8DynamicLinearMethod,
                AscendW8A8MXFP8DynamicLinearMethod,
            )

            # Native Prolog ties its C8 payload dtype to the weight scheme.
            # Match the native INT8 or FP8 cache to its projection
            # scheme; other combinations retain SFA's separate quantizer.
            method = self._get_layer_quant_method(self.fused_qkv_a_proj)
            if (self.c8_cache_dtype == torch.int8 and type(method) is AscendW8A8DynamicLinearMethod) or (
                self.c8_cache_dtype == torch.float8_e4m3fn and type(method) is AscendW8A8MXFP8DynamicLinearMethod
            ):
                return super()._fused_preprocess_type()
        return None

    def _compose_sfa_kv_cache(self, kv_cache):
        return (kv_cache,)

    def _workspace(self, dtype):
        key = ("ascend_hisparse_attention", self.topk, self.kv_lora_rank, self.qk_rope_head_dim, dtype)

        def allocate():
            device = self.index_group.logical_topk_indices.device
            shape = (_ATTENTION_CHUNK_ROWS, self.topk, 1)
            return (
                torch.empty((*shape, self.kv_lora_rank), dtype=dtype, device=device),
                torch.empty((*shape, self.qk_rope_head_dim), dtype=dtype, device=device),
                torch.arange(_ATTENTION_CHUNK_ROWS * self.topk // 128, dtype=torch.int32, device=device).view(
                    _ATTENTION_CHUNK_ROWS, self.topk // 128
                ),
                torch.arange(self.topk, dtype=torch.int32, device=device).view(1, 1, self.topk),
                torch.arange(1, _ATTENTION_CHUNK_ROWS + 1, dtype=torch.int32, device=device),
            )

        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _kv_workspace(self, dtype):
        # Non-C8 preprocessing consumes all gathered rank rows.
        capacity = self._kv_staging_capacity * self.vllm_config.parallel_config.prefill_context_parallel_size
        key = (
            "ascend_hisparse_kv_preprocess",
            capacity,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            dtype,
        )

        def allocate():
            device = self.index_group.logical_topk_indices.device
            shape = (capacity // 128, 128, 1)
            return (
                torch.empty((*shape, self.kv_lora_rank), dtype=dtype, device=device),
                torch.empty((*shape, self.qk_rope_head_dim), dtype=dtype, device=device),
                torch.arange(capacity, dtype=torch.int64, device=device),
            )

        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _c8_length_workspace(self):
        def allocate():
            device = self.index_group.logical_topk_indices.device
            return tuple(torch.empty(1, dtype=torch.int32, device=device) for _ in range(2))

        return current_workspace_manager().get_persistent_resource(("ascend_hisparse_c8_lengths",), allocate)

    def _pcp_prolog_workspace(self):
        def allocate():
            device = self.index_group.logical_topk_indices.device
            return (
                torch.empty(
                    (self._kv_staging_capacity // 128, 128, 1, C8_ROW_BYTES),
                    dtype=self.c8_cache_dtype,
                    device=device,
                ),
                torch.arange(self._kv_staging_capacity, dtype=torch.int64, device=device),
            )

        # Layers execute sequentially on the same stream. Share scratch across
        # layers while keeping its address fixed for graph capture/replay.
        key = ("ascend_hisparse_pcp_prolog", self._kv_staging_capacity, self.c8_cache_dtype)
        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _prolog_slot_mapping(self, mapping, num_input_rows):
        context = get_forward_context()
        scope = getattr(context, "_ascend_hisparse_resident_i64", None)
        if scope is None:
            scope = context._ascend_hisparse_resident_i64 = {}
        # Exact slot aliases across layers share one cast. The captured cast
        # reads current slots again on replay, even when the address is stable.
        key = (
            mapping.data_ptr(),
            mapping.numel(),
            num_input_rows,
            mapping.device,
            torch.npu.current_stream().npu_stream,
        )
        cached = scope.get(key)
        if cached is None:
            slots = mapping.to(torch.int64)
            # Core returns the effective write prefix. Prolog computes queries
            # for every input row and skips cache writes at -1 slots. Graph
            # replay's changing padding is already set by the slot producer.
            if mapping.numel() < num_input_rows:
                slots = torch.nn.functional.pad(slots, (0, num_input_rows - mapping.numel()), value=-1)
            cached = (mapping.untyped_storage(), slots)
            scope[key] = cached
        return cached[1]

    def _sfa_preprocess_prolog_v3(self, hidden_states, kv_cache, cos, sin, slot_mapping, *, attn_metadata=None):
        if attn_metadata is None:
            raise ValueError("HiSparse Prolog requires current row-validity metadata")
        rows = hidden_states.shape[0]
        if self.pcp_enabled and needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
            # Prolog writes local rows before the collective. Its cache indices
            # cannot use the rank-major global Resident write mapping yet.
            scratch, local_slots = self._pcp_prolog_workspace()
            return super()._sfa_preprocess_prolog_v3(
                hidden_states,
                (scratch,),
                cos,
                sin,
                local_slots[:rows],
                attn_metadata=attn_metadata,
            )
        cache = self.hisparse_cache
        destination, mapping, _ = hisparse_write_target(cache, attn_metadata, rows, slot_mapping.numel())
        result = super()._sfa_preprocess_prolog_v3(
            hidden_states,
            (destination.unsqueeze(2),),
            cos,
            sin,
            self._prolog_slot_mapping(mapping, rows),
            attn_metadata=attn_metadata,
        )
        finish_hisparse_kv_update(cache, attn_metadata)
        return result

    def _sync_pcp_kv_cache(self, kv_cache, attn_metadata):
        scratch, _ = self._pcp_prolog_workspace()
        rows = attn_metadata.num_input_tokens
        packed = scratch.view(torch.int8).view(-1, scratch.shape[-1])[:rows]
        # Preserve C8 latent, BF16 RoPE and FP32 scales byte-for-byte. The
        # collective has the same rank-major ordering as gathered slot mapping.
        gathered = get_pcp_group().all_gather(packed, dim=0)
        self._scatter_c8_kv(gathered.view(torch.uint8), gathered.shape[0], attn_metadata)

    def _scatter_c8_kv(self, packed, num_slot_rows, attn_metadata):
        cache = self.hisparse_cache
        destination, mapping, count = hisparse_write_target(cache, attn_metadata, packed.shape[0], num_slot_rows)
        payload = packed[:count]
        cache_ops.scatter_packed_kv(
            payload,
            payload[:, :0],
            destination.view(torch.uint8),
            mapping,
            getattr(attn_metadata, "hisparse_num_valid_write_rows", attn_metadata.query_start_loc[-1:]),
        )
        finish_hisparse_kv_update(cache, attn_metadata)

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        if self.enable_sparse_sfa_c8:
            self._c8_length_workspace()
            if self.pcp_enabled:
                self._pcp_prolog_workspace()
        else:
            self._workspace(hidden_states.dtype)
        if self.qk_rope_head_dim and not self.enable_sparse_sfa_c8:
            # Include preprocessing scratch in profiling and allocate it before
            # graph capture, including dummy forwards without attention metadata.
            self._kv_workspace(hidden_states.dtype)
        self.index_group.prepare_for_batch(self.index_group_index, attn_metadata)
        if self.index_group_index == 0:
            prepare_pcp_query_states(self.hisparse_cache, attn_metadata)
        return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata, *, defer_wait=False):
        if not self.pcp_enabled or not needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
            return super().exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata, defer_wait=defer_wait)

        # HiSparse PCP retains rank-major rows, including invalid duplicate
        # decode slots, to match the Resident and Host-mirror write layout.
        if not self.qk_rope_head_dim:
            # The NoPE projection omits padding, while slots retain the rank stride.
            pad = attn_metadata.num_input_tokens - kv_no_split.shape[0]
            if pad < 0:
                raise ValueError("SFA PCP KV exceeds the rank-local padded token count.")
            if pad:
                kv_no_split = torch.nn.functional.pad(kv_no_split, (0, 0, 0, pad))
        inputs = (kv_no_split, cos, sin) if self.qk_rope_head_dim else (kv_no_split,)
        group = get_pcp_group()
        sends = tuple(value.contiguous() for value in inputs)
        pending = tuple(all_gather_async(value, group) for value in sends)
        slots = slots[: group.world_size * kv_no_split.shape[0]]

        def finish():
            # Keep the communication inputs alive until every gather completes.
            _ = sends
            for _, work in pending:
                if work is not None:
                    work.wait()
            if not self.qk_rope_head_dim:
                return self._exec_kv_local(pending[0][0], cos, sin, kv_cache, slots, attn_metadata)
            gathered_kv, gathered_cos, gathered_sin = (value for value, _ in pending)
            return self._exec_kv_local(gathered_kv, gathered_cos, gathered_sin, kv_cache, slots, attn_metadata)

        return finish if defer_wait else finish()

    def _exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        from vllm_ascend.hisparse.cache_ops import scatter_packed_kv

        assert self.kv_a_layernorm is not None
        if self.enable_sparse_sfa_c8:
            from vllm_ascend.hisparse.c8 import pack_c8_components

            rope, latent, scales = super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
            packed = pack_c8_components(latent.contiguous(), rope.contiguous(), scales.contiguous())
            self._scatter_c8_kv(packed, slots.numel(), attn_metadata)
            return rope, latent, scales
        values = kv_no_split.reshape(-1, self.kv_lora_rank + self.qk_rope_head_dim)
        num_tokens = values.shape[0]
        if self.qk_rope_head_dim:
            latent_cache, rope_cache, local_slots = self._kv_workspace(values.dtype)
            if num_tokens > local_slots.numel():
                raise ValueError("HiSparse KV preprocessing exceeds its profiled token capacity")
            # Match ordinary SFA's fused RMSNorm/RoPE rounding. Separate RMSNorm
            # can differ by a BF16 ULP near a rounding midpoint. Local slots
            # isolate padding from the real resident/hot destination below.
            super()._exec_kv_local(
                values, cos, sin, (latent_cache, rope_cache), local_slots[:num_tokens], attn_metadata
            )
            latent = latent_cache.view(-1, self.kv_lora_rank)[:num_tokens]
            rope = rope_cache.view(-1, self.qk_rope_head_dim)[:num_tokens]
        else:
            # The native NoPE path uses the layer's normalization implementation.
            latent = self.kv_a_layernorm(values)
            rope = values[:, self.kv_lora_rank :]
        cache = self.hisparse_cache
        destination, mapping, num_rows = hisparse_write_target(cache, attn_metadata, num_tokens, slots.numel())
        num_valid_rows = getattr(attn_metadata, "hisparse_num_valid_write_rows", attn_metadata.query_start_loc[-1:])
        scatter_packed_kv(latent[:num_rows], rope[:num_rows], destination, mapping, num_valid_rows)
        # The common connector mirrors resident rows after this write. Draft
        # rows are deferred until the next step, and FULL graphs are mirrored
        # by finish_forward after replay.
        finish_hisparse_kv_update(cache, attn_metadata)
        return rope, latent

    def _store_packed_kv_cache(self, k_pe, k_nope, knope_scale, kv_cache, slot_mapping_sfa, attn_metadata) -> None:
        # exec_kv has already written through the current HiSparse destination
        # and row mapping. The ordinary C8 store uses source slots instead,
        # which would duplicate the write and can overwrite unrelated slab rows.
        return

    def _c8_physical_attention(
        self, query, query_rope, cache, indices, *, indices_are_mapped=False, lengths=None, prefetch=None
    ):
        """Adapt native packed rows to the existing quantized SFA operation.

        Keep compaction stable, including duplicates. Decode lengths describe
        binding/graph geometry; Prefill retains current device writes. Neither
        path introduces a Host read or a new stream/event policy.
        """
        from vllm_ascend.hisparse.c8 import compact_c8_indices, map_c8_physical_indices

        query_ends, key_length = self._c8_length_workspace() if lengths is None else lengths
        scale = self.scale
        view, block, stride_rows, capacity = c8_storage_view(cache)
        rows = query.shape[0]
        if query.ndim != 3 or query.dtype != torch.bfloat16 or query.shape[-1] != self.kv_lora_rank or rows <= 0:
            raise ValueError("HiSparse C8 query must be nonempty BF16 [queries, heads, 512]")
        if not _has_matching_query_rope(query, query_rope):
            raise ValueError("HiSparse C8 requires matching BF16 query RoPE")
        if indices.ndim != 2 or indices.shape[0] != rows or indices.shape[1] <= 0 or indices.shape[1] % 128:
            raise ValueError("HiSparse C8 top-k width must be positive and divisible by 128")
        if query.device.type != "npu" or any(
            tensor.device != query.device for tensor in (query_rope, cache, indices, query_ends, key_length)
        ):
            raise ValueError("HiSparse C8 inputs must share one NPU")
        if any(tensor.shape != (1,) or tensor.dtype != torch.int32 for tensor in (query_ends, key_length)):
            raise ValueError("HiSparse C8 lengths must be int32 scalar tensors")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("HiSparse C8 attention scale must be finite and positive")
        mapped = (
            indices
            if indices_are_mapped
            else compact_c8_indices(map_c8_physical_indices(indices, block, stride_rows, capacity))
        )
        packed_query = torch.cat((query, query_rope), dim=-1)
        if lengths is None:
            query_ends.fill_(rows)
            key_length.fill_(view.shape[0])
        if prefetch is not None:
            target, plan = prefetch
            destination = target.cache_ops.prefetch_destination
            host = target.host_cache
            result = self._fused_prefetch_op(
                packed_query,
                view,
                mapped.unsqueeze(1),
                query_ends,
                key_length,
                host,
                destination.byte_view,
                *plan,
                scale,
                target.cache_ops.host_mapping.address_of(host),
                destination.rows,
                destination.block_size,
                destination.stride_bytes,
            )
            # Publish only after the H2D + QSFA kernel is on this stream.
            target.cache_ops.completed_prefetch = cache_ops.CompletedPrefetch(
                (host, destination.cache, *plan), torch.accelerator.current_stream()
            )
            return result
        result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query=packed_query,
            key=view,
            value=view,
            sparse_indices=mapped.unsqueeze(1),
            scale_value=scale,
            sparse_block_size=1,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=key_length,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=0,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=128,
            key_quant_mode=2,
            value_quant_mode=2,
            rope_head_dim=64,
            return_softmax_lse=False,
        )
        if isinstance(result, tuple):
            result = result[0]
        # Native C8 clears empty query/head ranges, including graph padding.
        # Avoid rescanning indices and allocating a second masked output.
        return result

    def _attention_physical(
        self,
        query,
        query_rope,
        packed_cache,
        physical_topk,
        *,
        indices_are_mapped=False,
        lengths=None,
        prefetch=None,
    ):
        if self.enable_sparse_sfa_c8:
            return self._c8_physical_attention(
                query,
                query_rope,
                packed_cache,
                physical_topk,
                indices_are_mapped=indices_are_mapped,
                lengths=lengths,
                prefetch=prefetch,
            )
        from vllm_ascend.hisparse.cache_ops import pack_attention_rows

        latent, rope, block_table, indices, query_ends = self._workspace(query.dtype)
        positions = indices.view(1, -1).to(torch.float32)
        outputs = []
        for start in range(0, query.shape[0], _ATTENTION_CHUNK_ROWS):
            end = min(start + _ATTENTION_CHUNK_ROWS, query.shape[0])
            count = end - start
            # SFA's causal mode derives the valid selection length from KV
            # lengths. Move invalid entries to the tail while preserving the
            # selected order and duplicate multiplicity. Reordering valid KV
            # changes BF16 reductions. Unique FP32 position keys are exact for
            # supported top-k sizes and avoid integer ArgSort on AiCPU.
            physical = physical_topk[start:end]
            keys = positions + (physical < 0).to(torch.float32) * physical.shape[-1]
            physical = physical.gather(1, keys.sort(dim=-1).indices)
            valid = physical >= 0
            valid_lengths = valid.sum(dim=-1, dtype=torch.int32)
            selected_latent, selected_rope = latent[:count], rope[:count]
            pack_attention_rows(packed_cache, physical, selected_latent, selected_rope, self.kv_lora_rank)
            selected_indices = torch.where(valid[:, None, :], indices, -1)
            result = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=query[start:end],
                key=selected_latent.view(-1, 128, 1, self.kv_lora_rank),
                value=selected_latent.view(-1, 128, 1, self.kv_lora_rank),
                sparse_indices=selected_indices,
                scale_value=self.scale,
                sparse_block_size=1,
                block_table=block_table[:count],
                actual_seq_lengths_query=query_ends[:count],
                actual_seq_lengths_kv=valid_lengths.clamp_min(1),
                query_rope=query_rope[start:end] if self.qk_rope_head_dim else None,
                key_rope=selected_rope.view(-1, 128, 1, self.qk_rope_head_dim) if self.qk_rope_head_dim else None,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
                attention_mode=2,
            )
            if isinstance(result, tuple):
                result = result[0]
            result = result.masked_fill((valid_lengths == 0)[:, None, None], 0)
            outputs.append(result)
        return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]

    def _can_use_paged_prefill(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths) -> bool:
        num_prefill_tokens = metadata.num_actual_tokens - metadata.num_decode_tokens
        return (
            query_rope is not None
            and not metadata.hisparse_for_capture
            and num_prefill_tokens > 0
            and metadata.num_reqs == metadata.num_decodes + metadata.num_prefills
            and min(query.shape[0], query_rope.shape[0], logical_topk.shape[0]) >= num_prefill_tokens
            and query_ends.shape == key_lengths.shape == (metadata.num_reqs,)
        )

    def _run_paged_prefill(
        self, query, query_rope, logical_topk, metadata, query_ends, key_lengths, kv_cache, block_table
    ):
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_actual_tokens - num_decode_tokens
        if num_decodes:
            query_ends = query_ends[num_decodes:] - num_decode_tokens
            key_lengths = key_lengths[num_decodes:]
        return super()._execute_sparse_flash_attention_process(
            query[:num_prefill_tokens],
            query_rope[:num_prefill_tokens],
            kv_cache,
            logical_topk[:num_prefill_tokens].unsqueeze(1),
            metadata,
            query_ends,
            key_lengths,
            block_table=block_table,
        )

    def _try_c8_resident_prefill(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths):
        if not self.enable_sparse_sfa_c8 or not self._can_use_paged_prefill(
            query, query_rope, logical_topk, metadata, query_ends, key_lengths
        ):
            return None
        cache = self.hisparse_cache
        view = cache.view
        state_indices = cache.runtime.request_state_indices
        if (
            not cache.all_context_pages_resident
            or cache.dummy_batch
            or cache.draft_layer
            or view is None
            or cache.block_table is None
            or state_indices is None
            or state_indices.numel() < metadata.num_reqs
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
            or torch.npu.is_current_stream_capturing()
        ):
            return None

        # Read the exact layer's live Resident table after the connector updates
        # it. Reinterpret the HMA-strided C8 slab as sub-pages of size
        # gcd(stride_rows, block_size) so PA_BSND reads it directly with 0 copy.
        try:
            flat_view, block, stride_rows, _ = c8_storage_view(view.cache)
        except ValueError:
            return None
        pa_block_size = math.gcd(stride_rows, block)
        if pa_block_size % PA_BLOCK_ALIGNMENT:
            return None
        sub_pages = block // pa_block_size
        page_stride = stride_rows // pa_block_size
        storage = flat_view.view(-1, pa_block_size, 1, C8_ROW_BYTES)

        num_decodes = metadata.num_decodes
        prefill_states = state_indices[num_decodes : metadata.num_reqs].clamp_min(0).to(torch.long)
        table = cache.block_table.index_select(0, prefill_states).clamp_min_(0).mul_(page_stride)
        if sub_pages > 1:
            offsets = torch.arange(sub_pages, device=table.device, dtype=table.dtype)
            table = (table.unsqueeze(-1) + offsets).flatten(1)
        output = self._run_paged_prefill(
            query, query_rope, logical_topk, metadata, query_ends, key_lengths, (storage,), table
        )
        logger.info_once(
            "[hisparse] Resident paged Prefill active: mixed=%s, pa_block_size=%d",
            bool(num_decodes),
            pa_block_size,
            scope="process",
        )
        return output

    def _next_prefetch_target(self, metadata, query, query_rope, logical) -> HiSparseRuntime | None:
        if self._fused_prefetch_op is None:
            return None
        index = self.index_group_index
        if index == 0:
            # A new forward starts a new plan even when Core reuses the same buffers.
            # Normally all tickets were consumed. Order an abandoned producer before
            # allowing this step's copy stream to write the same Hot rows.
            for handle in self.index_group.caches[1:]:
                ops = handle.runtime.cache_ops
                if ops.completed_prefetch is not None:
                    handle.runtime.index_group.copy_stream.wait_stream(ops.completed_prefetch.stream)
                    ops.completed_prefetch = None
        if (
            index + 1 >= len(self.index_group.caches)
            or not _supports_fused_decode(metadata, query, logical, max_query_len=self._fused_decode_query_len)
            or not _has_matching_query_rope(query, query_rope)
        ):
            return None
        if index == 0:
            # Connector metadata can still be dummy during decode graph capture.
            cache = self.hisparse_cache
            if not (cache.prefetch_decode_group or cache.dummy_batch or metadata.hisparse_for_capture):
                return None
            if not group_supported(self.index_group):
                return None
        # Only continue a chain that its leader qualified for this forward.
        elif self.hisparse_cache.runtime.cache_ops.completed_prefetch is None:
            return None
        target = self.index_group.cache(index + 1).runtime
        destination = target.cache_ops.prefetch_destination
        return target if destination is not None and destination.cache is target.hot.cache else None

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        metadata = attn_metadata
        logical = topk_indices.squeeze(1) if topk_indices.ndim == 3 else topk_indices
        assert metadata.req_id_per_token is not None
        assert metadata.query_start_loc is not None
        if metadata.num_prefills:
            assert metadata.prefill_valid_token_mask is not None
            logical = torch.where(metadata.prefill_valid_token_mask[: logical.shape[0]], logical, -1)
        # Decode's resolver already masks graph padding from this same device
        # scalar. Keep that validation at the producer of physical indices.
        self.index_group.set_logical_topk_ready(self.index_group_index)
        outputs = []
        num_decode = metadata.num_decode_tokens
        cache = self.hisparse_cache
        if num_decode:
            assert cache.source_block_table is not None
            # Keep mixed prefill/decode batches on the NPU residency resolver.
            # The generic index-group resident shortcut uses the CUDA sparse
            # index converter when a batch also contains prefill tokens.
            target = self._next_prefetch_target(metadata, ql_nope, q_pe, logical)
            defer_group = target is not None and self.index_group_index == 0
            if defer_group:
                original_prefetch = cache.prefetch_decode_group
                cache.prefetch_decode_group = False
            try:
                physical = cache.swap_in(
                    metadata.req_id_per_token[:num_decode],
                    block_table=cache.source_block_table,
                    logical_topk_indices=logical[:num_decode],
                    block_size=metadata.block_size,
                    num_valid_rows=metadata.query_start_loc[-1:],
                )
            finally:
                if defer_group:
                    cache.prefetch_decode_group = original_prefetch
            plan = compact_plan(physical, cache.runtime.index_group.shared_topk) if target is not None else None
            prefetch = (target, plan) if plan is not None else None
            lengths = None
            if self.enable_sparse_sfa_c8:
                query_lengths, key_length = cache.runtime.cache_ops.attention_lengths
                lengths = query_lengths[num_decode : num_decode + 1], key_length
            outputs.append(
                self._attention_physical(
                    ql_nope[:num_decode],
                    q_pe[:num_decode] if q_pe is not None else None,
                    self.index_group.physical_kv_cache(self.index_group_index),
                    physical,
                    indices_are_mapped=cache.runtime.cache_ops.attention_capacity > 0,
                    lengths=lengths,
                    prefetch=prefetch,
                )
            )
        if metadata.num_prefills:
            query = ql_nope[num_decode:]
            query_rope = q_pe[num_decode:] if q_pe is not None else None
            selected = logical[num_decode:]
            prefill_args = (query, query_rope, selected, metadata, actual_seq_lengths_query, actual_seq_lengths_key)
            prefill_output = self._try_c8_resident_prefill(*prefill_args)
            if prefill_output is None:
                host = cache.runtime.host_cache
                host = host.view(-1, metadata.prefill.host_staging_plan.block_size, host.shape[-1])
                staged, staged_table, req_ids = self.index_group.stage_prefill_rows(
                    self.index_group_index, host, metadata
                )
                if (
                    (self.enable_sparse_sfa_c8 or self.qk_rope_head_dim)
                    and staged.shape[1] % PA_BLOCK_ALIGNMENT == 0
                    and self._can_use_paged_prefill(*prefill_args)
                ):
                    if self.enable_sparse_sfa_c8:
                        staged_kv: tuple[torch.Tensor, ...] = (staged.unsqueeze(2),)
                    else:
                        latent, rope = staged.unsqueeze(2).split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
                        staged_kv = (latent.contiguous(), rope.contiguous())
                    prefill_output = self._run_paged_prefill(*prefill_args, staged_kv, staged_table)
                else:
                    nonnegative = selected.clamp_min(0)
                    block_ids = nonnegative.to(torch.int64) // metadata.block_size
                    request_tables = staged_table[req_ids.to(torch.int64)]
                    physical = torch.gather(request_tables, 1, block_ids) * metadata.block_size
                    physical = physical + nonnegative % metadata.block_size
                    physical = physical.masked_fill(selected < 0, -1).to(torch.int32)
                    prefill_output = self._attention_physical(query, query_rope, staged, physical)
            outputs.append(prefill_output)
        if not outputs:
            return torch.zeros_like(ql_nope)
        result = torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
        if result.shape[0] < ql_nope.shape[0]:
            result = torch.cat((result, torch.zeros_like(ql_nope[result.shape[0] :])), dim=0)
        return result
