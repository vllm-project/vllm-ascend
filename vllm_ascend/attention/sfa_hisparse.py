# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend SFA execution over upstream HiSparse's resident and hot cache pool."""

import math
from dataclasses import dataclass
from typing import Any, cast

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
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan as build_core_prefill_plan
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.attention.utils import is_dcp_enabled
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse.ascend_hisparse_cache_handle import (
    AscendHiSparseCacheHandle,
    get_host_block_table,
    get_residency_resolver,
)
from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT
from vllm_ascend.hisparse.c8 import c8_storage_view
from vllm_ascend.hisparse.fast_residency import build_fast_residency_inputs, supports_fast_residency
from vllm_ascend.hisparse.fused_ops import fused_ops_enabled
from vllm_ascend.hisparse.pcp import hisparse_write_target, prepare_pcp_query_metadata, prepare_pcp_query_states
from vllm_ascend.hisparse.urma.group import (
    register_urma_index_layer,
    resolve_direct,
    select_batch_resolver,
    validate_urma_runtime,
)
from vllm_ascend.hisparse.utils import is_urma_prefetch_enabled
from vllm_ascend.ops.triton.hisparse import _TRITON_SCATTER_MIN_REPRESENTATIVES, scatter_min_representatives
from vllm_ascend.utils import vllm_version_is

# Bound the temporary D2D packing workspace independently of prefill length.
_ATTENTION_CHUNK_ROWS = 32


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
        (
            not cache.dummy_batch
            if vllm_version_is("0.36.0")
            else not cache.forward.dummy_batch and not cache.forward.microbatch
        )
        and metadata.pcp_has_global_prefill
        and cache.submit_layer_mirror is not None
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
    ):
        cache.submit_layer_mirror()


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
    plan = build_core_prefill_plan(
        block_table, seq_lens, block_size, staging_block_capacity, first_request=first_request
    )
    return AscendHiSparsePrefillStagingPlan(
        block_table=plan.block_table,
        row_ids=plan.row_ids,
        dst_rows=plan.dst_rows,
        miss_mask=plan.miss_mask,
        block_size=plan.block_size,
        first_request=first_request,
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
    c8_overlap: bool = False
    # Query rows of the longest decode request; 0 when there is none.
    max_decode_query_len: int = 0


def _max_decode_query_len(common_attn_metadata, num_decodes: int) -> int:
    if num_decodes <= 0:
        return 0
    boundaries = common_attn_metadata.query_start_loc_cpu
    return int(torch.diff(boundaries[: num_decodes + 1].to(torch.int64)).max())


class AscendHiSparseMetadataBuilder(AscendSFAMetadataBuilder):
    def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
        metadata = cast(AscendHiSparseMetadata, super().build_for_cudagraph_capture(common_attn_metadata, **kwargs))
        if metadata.num_prefills:
            metadata.c8_overlap = False
        metadata.hisparse_for_capture = True
        return metadata

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, metadata_cls=AscendHiSparseMetadata, **kwargs)
        _TRITON_SCATTER_MIN_REPRESENTATIVES.register_warmup(vllm_config)
        self._request_row_buffers: dict[int | None, torch.Tensor] = {}
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # Core PCP creates a new int64 idx_mapping per batch; the resolver
            # needs a fixed int32 input. Later draft decode uses Core's global map.
            self._pcp_request_state_indices = torch.empty(
                get_cp_max_num_reqs(vllm_config), dtype=torch.int32, device=device
            )
        self._row_capacity = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        # Only the fused decode planner reads the longest decode request; the
        # default path leaves the field at 0 and skips the read.
        self._fused_decode_rows = fused_ops_enabled()

    def _build(self, common_attn_metadata, draft_index=None):
        metadata = cast(AscendHiSparseMetadata, super()._build(common_attn_metadata, draft_index))
        metadata.num_reqs = common_attn_metadata.num_reqs
        metadata.c8_overlap = metadata.num_decode_tokens > 0 and not self._fused_decode_rows
        # From the scheduler's CPU query boundaries: no device read.
        metadata.max_decode_query_len = (
            _max_decode_query_len(common_attn_metadata, metadata.num_decodes) if self._fused_decode_rows else 0
        )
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
        if metadata.pcp_partitioned:
            local_states = common_attn_metadata.pcp_context.local_request_state_indices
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
            # The remap derives every row's offset from these lengths: one
            # negative row would shift the offsets of all rows after it, so no
            # offset would reach the valid requests.
            staged_lens = metadata.seq_lens[metadata.num_decodes :].clamp_min(0)
            metadata.prefill = AscendHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    metadata.block_table[metadata.num_decodes :],
                    staged_lens,
                    metadata.block_size,
                    capacity,
                    metadata.num_decodes,
                )
            )
        return metadata


class AscendHiSparseImpl(AscendSFAImpl):
    """Keep HiSparse residency decisions on device, with an SFA layout bridge."""

    _use_fast_residency = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.enable_sparse_sfa_turboquant:
            raise ValueError("Ascend HiSparse does not support TurboQuant")
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            raise ValueError("Ascend HiSparse with NoPE requires native C8")
        if self.enable_sparse_sfa_c8:
            if (
                self.c8_cache_dtype not in (torch.int8, torch.float8_e4m3fn)
                or self.kv_lora_rank != 512
                or self.qk_rope_head_dim not in (0, 64)
                or self.sfa_qsfa_tile_size != 128
            ):
                raise ValueError("HiSparse C8 requires native INT8/E4M3FN NoPE512/RoPE0 or RoPE64 with FP32 scales")
        if is_dcp_enabled(self.vllm_config):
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
            row_width = self.sfa_qsfa_packed_kv_head_dim
        else:
            row_width = self.kv_lora_rank + self.qk_rope_head_dim
        if is_urma_prefetch_enabled(self.vllm_config):
            validate_urma_runtime()
            self.index_group, self.index_group_index = register_urma_index_layer(
                builder,
                self.has_indexer and not self.skip_topk,
                self.vllm_config,
                row_width=row_width,
                kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
            )
        else:
            self.index_group, self.index_group_index = builder.register_layer(
                self.has_indexer and not self.skip_topk,
                self.vllm_config,
                row_width=row_width,
                kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
            )
        if not isinstance(self.index_group, HiSparseMLAIndexGroup):
            raise RuntimeError("Ascend HiSparse was initialized without a HiSparse index group")
        self.hisparse_cache = self.index_group.cache(self.index_group_index)
        self.topk = self.index_group.logical_topk_indices.shape[-1]
        runtime = self.hisparse_cache.runtime
        if self.has_indexer and not self.skip_topk and supports_fast_residency(runtime, self.vllm_config, self.topk):
            self._use_fast_residency = True
            # Bind before workspace profiling. Followers reuse the physical
            # mapping and descriptors managed by the group's leader.
            runtime.index_group._ascend_fast_residency = True
        if self.topk % 128:
            raise ValueError("Ascend HiSparse SFA requires top-k to be divisible by 128")
        self.ascend_hisparse_cache_handle = None
        # Without the model shape the fused kernels take, the layer keeps upstream's decode.
        self._fused_enabled = (
            fused_ops_enabled(self.vllm_config)
            and self.enable_sparse_sfa_c8
            and self.topk == 2048
            and self.qk_rope_head_dim == 64
        )
        eligible = (
            not self._fused_enabled
            and self.enable_sparse_sfa_c8
            and self.qk_rope_head_dim == 64
            and self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and self.topk <= 2048
            and self.num_heads <= 64
            and get_current_hardware_profile().supports(HardwareCapability.HISPARSE_C8_OVERLAP)
        )
        if not eligible:
            AscendHiSparseCacheHandle.disable_group(self.hisparse_cache)
        elif (
            self.index_group_index == 0
            or getattr(self.hisparse_cache.runtime.index_group.leader, "_ascend_c8_cache", None) is not None
        ):
            self.ascend_hisparse_cache_handle = AscendHiSparseCacheHandle(self.hisparse_cache)
        self._mtp_last_token_indices: torch.Tensor | None = None
        self._fused_plan: Any | None = None
        self._fused_ops_current: Any | None = None
        max_rows = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        self._kv_staging_capacity = (max_rows + 127) // 128 * 128

    def bind_mtp_topk(self, last_token_indices: torch.Tensor) -> None:
        """Use Core's draft TopK compaction rows across KV rebinds and graph replay."""
        if not self.has_indexer or self.topk_indices_buffer is None:
            raise RuntimeError("HiSparse MTP requires a draft indexer and a shared TopK buffer")
        self.use_index_cache = True
        self._mtp_last_token_indices = last_token_indices

    def _fused_ops(self):
        """This index group's Ascend fused-op state, or ``None`` when disabled."""
        if not self._fused_enabled:
            return None
        if self.hisparse_cache.runtime.cache_ops is None:
            # Memory profiling may run before the KV caches are bound.
            return None
        ops = self.hisparse_cache.runtime.cache_ops.fused
        if ops is None:
            raise RuntimeError("Ascend HiSparse fused ops are missing from the bound cache operations")
        cache = self.hisparse_cache
        host_table = get_host_block_table(cache)
        if cache.block_table is not None and host_table is not None:
            # Fixed table geometry once bound; allocate before graph capture.
            ops.bind_block_tables(
                cache.block_table.shape[1],
                host_table.shape[1],
                cache.runtime.hot_block_table.shape[1],
            )
            # The Copy-SFA kernel argument must be an already-opened, stable
            # tensor by capture time: the IPC open races across ranks and its
            # retry backoff cannot run inside a capture.
            ops.prepare_host_view(cache)
        return ops

    def _fused_leader(self):
        return next(cache for cache in self.hisparse_cache.index_group_caches if cache.runtime.is_group_leader)

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata) -> None:
        # Shared metadata must not carry the previous leader into a follower or draft forward.
        indexer_metadata.topk_selector = None
        if self._fused_plan is not None and not self.skip_topk and self.hisparse_cache.runtime.is_group_leader:
            indexer_metadata.topk_selector = self._lim_select

    def _lim_select(self, query, weights, indexer, indexer_metadata, query_scale=None):
        fused, plan = self._fused_ops_current, self._fused_plan
        assert fused is not None and plan is not None, (
            f"stale LIM selector on layer {getattr(self, 'layer_name', '?')}: "
            f"fused={'bound' if fused is not None else 'None'} "
            f"plan={'set' if plan is not None else 'None (cleared by a finished forward?)'}"
        )
        self.index_group.set_logical_topk_ready(self.index_group_index)
        return fused.lim_select(
            plan,
            self.hisparse_cache,
            query,
            weights,
            indexer,
            indexer_metadata,
            query_scale,
        )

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
                    (self._kv_staging_capacity // 128, 128, 1, self.sfa_qsfa_packed_kv_head_dim),
                    dtype=self.c8_cache_dtype,
                    device=device,
                ),
                torch.arange(self._kv_staging_capacity, dtype=torch.int64, device=device),
            )

        # Layers execute sequentially on the same stream. Share scratch across
        # layers while keeping its address fixed for graph capture/replay.
        key = (
            "ascend_hisparse_pcp_prolog",
            self._kv_staging_capacity,
            self.c8_cache_dtype,
            self.sfa_qsfa_packed_kv_head_dim,
        )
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

    def _sfa_preprocess_prolog_v3(
        self, hidden_states, kv_cache, cos, sin, slot_mapping, *, attn_metadata=None, use_indexer: bool = True
    ):
        if attn_metadata is None:
            raise ValueError("HiSparse Prolog requires current row-validity metadata")
        rows = hidden_states.shape[0]
        if needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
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
                use_indexer=use_indexer,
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
            use_indexer=use_indexer,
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
            if self.use_pcp:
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
            if self.ascend_hisparse_cache_handle is not None:
                self.ascend_hisparse_cache_handle.refresh_c8_overlap(attn_metadata)
            # Core has refreshed every member's prefetch flags. Replace the previous
            # selection even for dummy, mixed and non-captured batches.
            if not self._fused_enabled:
                self.index_group._ascend_resolve_and_wait = select_batch_resolver(self.hisparse_cache, attn_metadata)
        if not self._fused_enabled:
            return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
        fused = self._fused_ops()
        self._fused_ops_current = fused
        try:
            pipeline = getattr(self, "_plan_pipeline", None)
            if pipeline is not None and attn_metadata is not None:
                ctx = get_forward_context()
                if (
                    ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
                    and not ctx.ubatch_slices
                    and not (self.hisparse_cache.draft_layer and self.skip_topk)
                    and not attn_metadata.num_prefills
                    and attn_metadata.num_decode_tokens > 0
                    and attn_metadata.num_decode_tokens == attn_metadata.num_actual_tokens
                ):
                    with pipeline.layer(ctx, layer_name, self.hisparse_cache, attn_metadata) as plan:
                        self._fused_plan = plan
                        return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
                if pipeline.active:
                    raise RuntimeError(f"Cannot change HiSparse planning paths inside a forward at {layer_name}")
            if fused is not None:
                self._fused_plan = fused.plan_for_forward(
                    self.hisparse_cache,
                    self._fused_leader(),
                    attn_metadata,
                    layer_name=layer_name,
                    reuse_topk=self.hisparse_cache.draft_layer and self.skip_topk,
                )
            return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
        finally:
            plan = self._fused_plan
            self._fused_plan = None
            self._fused_ops_current = None
            # Mixed batches may cross graph boundaries.
            if plan is not None and plan.pipeline is None and plan.eviction is not None:
                plan.eviction.join()

    def _execute_fused(self, fused_plan, ql_nope, q_pe, logical):
        """Copy-SFA on the decode rows of a fused forward; ``[T,N,512]``."""
        fused = self._fused_ops_current
        assert fused is not None
        num_decode = fused_plan.num_decode_tokens
        return fused.copy_sfa(
            fused_plan,
            self.hisparse_cache,
            ql_nope[:num_decode],
            q_pe[:num_decode] if q_pe is not None else None,
            self.scale,
            logical_topk=logical if fused_plan.reuse_topk else None,
        )

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata, *, defer_wait=False):
        if not needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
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

    def _native_c8_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        from vllm_ascend.hisparse.c8 import pack_c8_components

        rope, latent, scales = super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        packed = pack_c8_components(
            latent.contiguous(), rope.contiguous(), scales.contiguous(), rope_head_dim=self.qk_rope_head_dim
        )
        return rope, latent, scales, packed

    def _exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        from vllm_ascend.hisparse.cache_ops import scatter_packed_kv

        assert self.kv_a_layernorm is not None
        if self.enable_sparse_sfa_c8:
            rope, latent, scales, packed = self._native_c8_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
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
        self,
        query,
        query_rope,
        cache,
        indices,
        *,
        indices_are_mapped=False,
        lengths=None,
        overlap_inputs=None,
        return_lse=False,
    ):
        """Adapt native packed rows to the existing quantized SFA operation.

        Keep compaction stable, including duplicates. Decode lengths describe
        binding/graph geometry. An overlap plan lets decode read Host rows and
        refill Hot in the attention launch.
        """
        from vllm_ascend.hisparse.c8 import compact_c8_indices, map_c8_physical_indices

        query_ends, key_length = self._c8_length_workspace() if lengths is None else lengths
        scale = self.scale
        view, block, stride_rows, capacity = c8_storage_view(cache)
        if view.shape[-1] != self.sfa_qsfa_packed_kv_head_dim:
            raise ValueError("HiSparse C8 cache row width does not match the MLA layer")
        rows = query.shape[0]
        if query.ndim != 3 or query.dtype != torch.bfloat16 or query.shape[-1] != self.kv_lora_rank or rows <= 0:
            raise ValueError("HiSparse C8 query must be nonempty BF16 [queries, heads, 512]")
        rope_head_dim = self.qk_rope_head_dim
        if query_rope is None:
            if rope_head_dim:
                raise ValueError("HiSparse C8 requires matching BF16 query RoPE")
        elif (
            query_rope.shape != (*query.shape[:-1], rope_head_dim)
            or query_rope.dtype != query.dtype
            or query_rope.device != query.device
        ):
            raise ValueError("HiSparse C8 requires matching BF16 query RoPE")
        if indices.ndim != 2 or indices.shape[0] != rows or indices.shape[1] <= 0 or indices.shape[1] % 128:
            raise ValueError("HiSparse C8 top-k width must be positive and divisible by 128")
        if query.device.type != "npu" or any(
            tensor.device != query.device for tensor in (cache, indices, query_ends, key_length)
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
        if query_rope is not None and rope_head_dim:
            query = torch.cat((query, query_rope), dim=-1)
        packed_query = query.contiguous()
        if lengths is None:
            query_ends.fill_(rows)
            key_length.fill_(view.shape[0])
        if overlap_inputs is not None:
            plan, host = overlap_inputs
            # Residency has advanced. A dispatch failure must not replay the refill.
            return torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
                packed_query, view, mapped.unsqueeze(1), host, plan.unsqueeze(1), query_ends, key_length, scale
            )[0]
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
            rope_head_dim=rope_head_dim,
            return_softmax_lse=return_lse,
        )
        if isinstance(result, tuple) and not return_lse:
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
        overlap_inputs=None,
    ):
        if self.enable_sparse_sfa_c8:
            return self._c8_physical_attention(
                query,
                query_rope,
                packed_cache,
                physical_topk,
                indices_are_mapped=indices_are_mapped,
                lengths=lengths,
                overlap_inputs=overlap_inputs,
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
        if self.qk_rope_head_dim:
            valid_rows = (
                query_rope is not None
                and min(query.shape[0], query_rope.shape[0], logical_topk.shape[0]) >= num_prefill_tokens
            )
        else:
            # The NoPE fast path is qualified only without padded prefill rows.
            valid_rows = query.shape[0] == logical_topk.shape[0] == num_prefill_tokens
        return (
            not metadata.hisparse_for_capture
            and num_prefill_tokens > 0
            and metadata.num_reqs == metadata.num_decodes + metadata.num_prefills
            and valid_rows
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
            query_rope[:num_prefill_tokens] if query_rope is not None else None,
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
        resident = self._c8_resident_prefill_view(metadata)
        if resident is None:
            return None
        storage, table = resident
        num_decodes = metadata.num_decodes
        pa_block_size = storage.shape[1]
        output = self._run_paged_prefill(
            query, query_rope, logical_topk, metadata, query_ends, key_lengths, (storage.unsqueeze(2),), table
        )
        logger.info_once(
            "[hisparse] Resident paged Prefill active: mixed=%s, pa_block_size=%d",
            bool(num_decodes),
            pa_block_size,
            scope="process",
        )
        return output

    def _c8_resident_prefill_view(self, metadata):
        if (
            not self.enable_sparse_sfa_c8
            or metadata.hisparse_for_capture
            or metadata.num_actual_tokens <= metadata.num_decode_tokens
            or metadata.num_reqs != metadata.num_decodes + metadata.num_prefills
        ):
            return None
        cache = self.hisparse_cache
        view = cache.view
        state_indices = cache.runtime.request_state_indices
        all_context_pages_on_device = cache.all_context_pages_on_device
        if (
            not all_context_pages_on_device
            or (cache.dummy_batch if vllm_version_is("0.36.0") else cache.forward.dummy_batch)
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
        if pa_block_size % PA_BLOCK_ALIGNMENT or (not self.qk_rope_head_dim and pa_block_size != block):
            return None
        sub_pages = block // pa_block_size
        page_stride = stride_rows // pa_block_size
        storage = flat_view.view(-1, pa_block_size, self.sfa_qsfa_packed_kv_head_dim)

        num_decodes = metadata.num_decodes
        prefill_states = state_indices[num_decodes : metadata.num_reqs].clamp_min(0).to(torch.long)
        table = cache.block_table.index_select(0, prefill_states).clamp_min_(0).mul_(page_stride)
        if sub_pages > 1:
            offsets = torch.arange(sub_pages, device=table.device, dtype=table.dtype)
            table = (table.unsqueeze(-1) + offsets).flatten(1)
        return storage, table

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
        num_decode = metadata.num_decode_tokens
        cache = self.hisparse_cache
        overlap = self.ascend_hisparse_cache_handle
        if overlap is not None and not overlap.is_active:
            overlap = None
        if overlap is None or metadata.num_prefills:
            self.index_group.set_logical_topk_ready(self.index_group_index)
        fused_plan = self._fused_plan
        if self._fused_enabled and self.hisparse_cache.draft_layer and not self.skip_topk:
            # Step 0 can be all prefill. Save before Core compacts logical
            # sources. Cold copies use only the suffix outside LIM's requests.
            fused = self._fused_ops_current
            if fused is None:
                raise RuntimeError("HiSparse MTP requires bound fused cache operations")
            fused.prepare_mtp_reuse(self.hisparse_cache, metadata, logical, fused_plan)
        outputs = []
        if num_decode and fused_plan is not None:
            # LIM already replaced the decode rows' TopK in _lim_select.
            outputs.append(self._execute_fused(fused_plan, ql_nope, q_pe, logical))
        elif num_decode:
            if self._fused_enabled:
                raise RuntimeError("HiSparse fused decode requires a bound LIM plan")
            request_ids = metadata.req_id_per_token[:num_decode]
            valid_rows = metadata.query_start_loc[-1:]
            decode_query = ql_nope[:num_decode]
            decode_rope = q_pe[:num_decode] if q_pe is not None else None
            physical_cache = self.index_group.physical_kv_cache(self.index_group_index)
            use_fast_residency = (
                self._use_fast_residency
                and cache.runtime.is_group_leader
                and not getattr(cache.runtime.index_group, "_ascend_gather_plan", False)
            )
            lengths = None
            if self.enable_sparse_sfa_c8:
                query_lengths, key_length = cache.runtime.cache_ops.attention_lengths
                lengths = query_lengths[num_decode : num_decode + 1], key_length
            overlap_inputs = None
            resolve_and_wait = getattr(self.index_group, "_ascend_resolve_and_wait", resolve_direct)
            try:
                if use_fast_residency:
                    # Upstream HiSparseRuntime.resolve_residency does not carry decode query_start_loc /
                    # seq_lens / slot_mapping, so stash them on cache_ops for this single call.
                    cache.runtime.cache_ops.fast_residency_inputs = build_fast_residency_inputs(cache, metadata)
                if overlap is not None and cache.runtime.is_group_leader:
                    if metadata.num_prefills:
                        valid_rows = metadata.query_start_loc[metadata.num_decodes : metadata.num_decodes + 1]
                    physical, plan, host = resolve_and_wait(
                        cache,
                        overlap.resolve_residency,
                        request_ids,
                        logical[:num_decode],
                        metadata.block_size,
                        valid_rows,
                        prefetch_followers=bool(cache.runtime.index_group.followers),
                    )
                    overlap_inputs = plan, host
                else:
                    if overlap is not None:
                        staged = (
                            cache.runtime._swap_staged
                            if vllm_version_is("0.36.0")
                            else cache.runtime._swap_staged.get(hisparse_runtime._ubatch_key(), False)
                        )
                        if not staged:
                            raise RuntimeError("HiSparse overlap leader did not prefetch the follower swap")
                    host_block_table = get_host_block_table(cache)
                    assert host_block_table is not None
                    physical = resolve_and_wait(
                        cache,
                        get_residency_resolver(cache),
                        request_ids,
                        block_table=host_block_table,
                        logical_topk_indices=logical[:num_decode],
                        block_size=metadata.block_size,
                        num_valid_rows=valid_rows,
                    )
                    if overlap is not None:
                        overlap_inputs = overlap.all_hit_inputs(num_decode)
            finally:
                if use_fast_residency:
                    cache.runtime.cache_ops.fast_residency_inputs = None
            ops = cache.runtime.cache_ops
            mapped = overlap_inputs is not None or ops.attention_capacity > 0
            if overlap_inputs is None and getattr(ops, "logical_attention_capacity", 0) > 0:
                # Retain Hot's inter-page stride for both QSMLA and native SFA.
                physical_cache = cache.runtime.hot.cache
                mapped = False
            output = self._attention_physical(
                decode_query,
                decode_rope,
                physical_cache,
                physical,
                indices_are_mapped=mapped,
                lengths=lengths,
                overlap_inputs=overlap_inputs,
            )
            outputs.append(output)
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
                    self.qk_rope_head_dim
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
                    if metadata.num_actual_tokens < logical.shape[0]:
                        # Padded rows have masked TopK and may have negative request IDs.
                        req_ids = req_ids.clamp_min(0)
                    request_tables = staged_table[req_ids[: selected.shape[0]].to(torch.int64)]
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
