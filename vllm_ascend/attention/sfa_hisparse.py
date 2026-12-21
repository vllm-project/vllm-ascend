# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend SFA execution over upstream HiSparse's resident and hot cache pool."""

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch.overrides import TorchFunctionMode
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup, SparseMLAIndexGroupBuilder
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan as build_core_prefill_plan
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.hisparse import cache_ops, supports_pooled_hisparse
from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT
from vllm_ascend.hisparse.c8 import c8_storage_view
from vllm_ascend.hisparse.flash_compat import install_flash_layer_view_bounds
from vllm_ascend.hisparse.pcp import hisparse_write_target, prepare_pcp_query_metadata, prepare_pcp_query_states
from vllm_ascend.ops.triton.hisparse import _TRITON_SCATTER_MIN_REPRESENTATIVES, scatter_min_representatives

# Bound the temporary D2D packing workspace independently of prefill length.
_ATTENTION_CHUNK_ROWS = 32


def supports_hisparse_resident_decode_graph(vllm_config: VllmConfig) -> bool:
    return (
        supports_pooled_hisparse(vllm_config)
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )


def _record_row_fetch(cache) -> None:
    """Name the layers whose rows this layer fetches, for a capture that stops early.

    The first layer of an index group fetches the rows of the whole group and
    marks every layer of it before those layers run. The capture writes down the
    group, so that it can clear the mark of the layers that did not run when it
    fails.
    """
    ledger = _EXTRA_CTX.hisparse_offload_graph
    if ledger is None:
        # Not inside a row-fetch capture (for example the warm-up run of the
        # speculative decoder's prefill graph): there is nothing to write down.
        return
    runtime = cache.runtime
    ledger.record(runtime)
    # The leader fetches the rows of these layers too and marks them first.
    for follower in runtime.index_group.followers:
        ledger.record(follower)


def _resident_decode_capture_allowed(draft_layer: bool, draft_capture: bool, hisparse_for_capture: bool) -> bool:
    """Whether a decode capture takes the paged KV path instead of fetching rows.

    The row-fetch decode graph of the target model is captured with the capture
    marker set as well, but it has to keep fetching rows from host memory.
    """
    if draft_layer:
        return draft_capture
    return hisparse_for_capture and not bool(_EXTRA_CTX.hisparse_offload_graph)


def _row_fetch_graph_matches_eager(cache) -> bool:
    """Whether a captured row-fetch step of ``cache`` does what each eager one does.

    The leader of an index group stages the rows of its followers only for a
    decode batch, and it marks each follower on the host. A layer of the same
    forward takes that mark. A follower of another model, such as the draft,
    would be left marked after an eager step, which a replayed graph cannot do.
    """
    if not cache.prefetch_decode_group:
        return False
    own_model = bool(getattr(cache, "draft_layer", False))
    return all(
        bool(getattr(handle, "draft_layer", False)) == own_model
        for handle in getattr(cache, "index_group_caches", None) or (cache,)
    )


def resident_decode_page_table(resident_blocks: torch.Tensor, states: torch.Tensor, page_stride: int) -> torch.Tensor:
    # Capture and padded replay can contain -1 state IDs. Keep their block table
    # entries on the null page and never issue an invalid gather.
    # Every sparse layer of one step reads the same block table / state indices
    # with the same page stride, so build the table once per step instead of
    # once per layer. The build stays inside the forward: ACL graph capture
    # records it once and replay recomputes it from the refreshed input
    # tensors (same per-step memo pattern as _hisparse_kpool_scoring_table).
    scope = get_forward_context().additional_kwargs.setdefault("hisparse_resident_page_tables", {})
    key = (
        resident_blocks.data_ptr(),
        resident_blocks.size(),
        resident_blocks.stride(),
        states.data_ptr(),
        states.numel(),
        page_stride,
        resident_blocks.device,
        torch.npu.current_stream().npu_stream,
    )
    cached = scope.get(key)
    if cached is None:
        table = resident_blocks.index_select(0, states.clamp_min(0).long())
        table.clamp_min_(0).mul_(page_stride)
        table = table.masked_fill_(states[:, None] < 0, 0)
        # Keep the inputs alive so their addresses cannot be reused while
        # the memo lives (same guard as _prolog_slot_mapping).
        cached = (resident_blocks.untyped_storage(), states.untyped_storage(), table)
        scope[key] = cached
    return cached[2]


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
) -> AscendHiSparsePrefillStagingPlan:
    plan = build_core_prefill_plan(block_table, seq_lens, block_size, staging_block_capacity)
    return AscendHiSparsePrefillStagingPlan(
        block_table=plan.block_table,
        row_ids=plan.row_ids,
        dst_rows=plan.dst_rows,
        miss_mask=plan.miss_mask,
        block_size=plan.block_size,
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
                )
            )
        return metadata


class AscendHiSparseImpl(AscendSFAImpl):
    """Keep HiSparse residency decisions on device, with an SFA layout bridge."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.enable_sparse_sfa_turboquant:
            raise ValueError("Ascend HiSparse does not support TurboQuant")
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            raise ValueError("Ascend HiSparse with NoPE requires native C8 for the main MLA KV cache")
        if self.enable_sparse_sfa_c8:
            if (
                self.c8_cache_dtype not in (torch.int8, torch.float8_e4m3fn)
                or self.kv_lora_rank != 512
                or self.qk_rope_head_dim not in (0, 64)
                or self.sfa_qsfa_tile_size != 128
            ):
                raise ValueError("HiSparse C8 requires native INT8/E4M3FN NoPE512/RoPE0 or RoPE64 with FP32 scales")
        parallel = self.vllm_config.parallel_config
        if parallel.decode_context_parallel_size > 1:
            raise ValueError("Ascend HiSparse does not support DCP")
        builder = kwargs.get("index_group_builder")
        if builder is None:
            if self.topk_indices_buffer is None:
                raise ValueError("Ascend HiSparse requires a model sparse-index group")
            builder = SparseMLAIndexGroupBuilder(self.topk_indices_buffer)
        if self.enable_sparse_sfa_c8:
            row_width = self.sfa_qsfa_packed_kv_head_dim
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
        if supports_pooled_hisparse(self.vllm_config):
            install_flash_layer_view_bounds(self.hisparse_cache)
        self.topk = self.index_group.logical_topk_indices.shape[-1]
        if self.topk % 128:
            raise ValueError("Ascend HiSparse SFA requires top-k to be divisible by 128")
        max_rows = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        self._kv_staging_capacity = (max_rows + 127) // 128 * 128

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
            packed = pack_c8_components(
                latent.contiguous(), rope.contiguous(), scales.contiguous(), rope_head_dim=self.qk_rope_head_dim
            )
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

    def _c8_physical_attention(self, query, query_rope, cache, indices, *, indices_are_mapped=False, lengths=None):
        """Adapt native packed rows to the existing quantized SFA operation.

        Keep compaction stable, including duplicates. Decode lengths describe
        binding/graph geometry; Prefill retains current device writes. Neither
        path introduces a Host read or a new stream/event policy.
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
        if lengths is None:
            query_ends.fill_(rows)
            key_length.fill_(view.shape[0])
        result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query=query.contiguous(),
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
    ):
        if self.enable_sparse_sfa_c8:
            return self._c8_physical_attention(
                query,
                query_rope,
                packed_cache,
                physical_topk,
                indices_are_mapped=indices_are_mapped,
                lengths=lengths,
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

    def _resident_c8_paged_view(self) -> tuple[torch.Tensor, int] | None:
        view = self.hisparse_cache.view
        if view is None:
            return None
        # The dense HMA alias includes gaps. Convert real page IDs to indices
        # in that alias only when each physical stride covers whole pages.
        page_stride, remainder = divmod(view.attention_block_stride, view.block_size)
        storage = view.attention_cache
        if (
            remainder
            or page_stride < 1
            or not storage.is_contiguous()
            or view.cache.stride(0) != view.attention_block_stride * view.cache.stride(1)
            or storage.size(0) <= (view.cache.size(0) - 1) * page_stride
        ):
            return None
        return storage, page_stride

    def _try_c8_resident_decode_capture(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths):
        cache = self.hisparse_cache
        states = cache.runtime.request_state_indices
        # The merged Q1 graph builds ordinary metadata for each internal step.
        # Its dedicated capture marker qualifies the draft path in that case.
        draft_capture = cache.draft_layer and getattr(cache, "_ascend_resident_draft_paged", False)
        if (
            not _resident_decode_capture_allowed(cache.draft_layer, draft_capture, metadata.hisparse_for_capture)
            or not self.enable_sparse_sfa_c8
            or self.c8_cache_dtype not in (torch.int8, torch.float8_e4m3fn)
            or self.qk_rope_head_dim != 0
            or metadata.num_prefills
            or metadata.num_decode_tokens != query.shape[0]
            or states is None
            or metadata.num_reqs > states.numel()
            or cache.block_table is None
            or query_ends.shape != (metadata.num_reqs,)
            or key_lengths.shape != (metadata.num_reqs,)
            or not supports_hisparse_resident_decode_graph(self.vllm_config)
        ):
            return None
        config = self.vllm_config.model_config.hf_text_config
        topk = config.index_topk + config.index_kpool - 1
        paged = self._resident_c8_paged_view()
        if paged is None:
            return None
        storage, page_stride = paged
        # The connector refreshes both captured input tensors before replay.
        # The selected table and top-k copy use fixed graph-pool allocations.
        table = resident_decode_page_table(cache.block_table, states[: metadata.num_reqs], page_stride)
        logger.info_once(
            "[hisparse] Resident paged %s decode graph captured",
            "draft" if cache.draft_layer else "target",
            scope="process",
        )
        return super()._execute_sparse_flash_attention_process(
            query,
            query_rope,
            (storage.unsqueeze(2),),
            logical_topk[:, :topk].contiguous().unsqueeze(1),
            metadata,
            query_ends,
            key_lengths,
            block_table=table,
        )

    def _try_c8_resident_mixed(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths):
        cache = self.hisparse_cache
        if (
            not self.enable_sparse_sfa_c8
            or self.qk_rope_head_dim != 0
            or self.c8_cache_dtype not in (torch.int8, torch.float8_e4m3fn)
            or metadata.hisparse_for_capture
            or not cache.all_context_pages_resident
            or cache.dummy_batch
            or cache.draft_layer
            or metadata.num_reqs != metadata.num_decodes + metadata.num_prefills
            or not (metadata.num_actual_tokens == metadata.num_input_tokens == query.shape[0] == logical_topk.shape[0])
            or query_ends.shape != (metadata.num_reqs,)
            or key_lengths.shape != (metadata.num_reqs,)
            or not supports_hisparse_resident_decode_graph(self.vllm_config)
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
            or torch.npu.is_current_stream_capturing()
        ):
            return None

        states = cache.runtime.request_state_indices
        if (
            cache.view is None
            or cache.view.block_size != metadata.block_size
            or cache.block_table is None
            or states is None
            or states.numel() < metadata.num_reqs
        ):
            return None
        paged = self._resident_c8_paged_view()
        if paged is None:
            return None
        storage, page_stride = paged
        table = resident_decode_page_table(cache.block_table, states[: metadata.num_reqs], page_stride)
        config = self.vllm_config.model_config.hf_text_config
        topk = config.index_topk + config.index_kpool - 1
        self.index_group.set_logical_topk_ready(self.index_group_index)
        logger.info_once("[hisparse] Resident paged target mixed batch active", scope="process")
        return super()._execute_sparse_flash_attention_process(
            query,
            query_rope,
            (storage.unsqueeze(2),),
            logical_topk[:, :topk].contiguous().unsqueeze(1),
            metadata,
            query_ends,
            key_lengths,
            block_table=table,
        )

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
        if pa_block_size % PA_BLOCK_ALIGNMENT or (not self.qk_rope_head_dim and pa_block_size != block):
            return None
        sub_pages = block // pa_block_size
        page_stride = stride_rows // pa_block_size
        storage = flat_view.view(-1, pa_block_size, 1, self.sfa_qsfa_packed_kv_head_dim)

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
        if metadata.num_decodes and metadata.num_prefills:
            resident_output = self._try_c8_resident_mixed(
                ql_nope, q_pe, logical, metadata, actual_seq_lengths_query, actual_seq_lengths_key
            )
            if resident_output is not None:
                return resident_output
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
            resident_output = self._try_c8_resident_decode_capture(
                ql_nope, q_pe, logical, metadata, actual_seq_lengths_query, actual_seq_lengths_key
            )
            if resident_output is not None:
                return resident_output
            assert cache.source_block_table is not None
            # Keep mixed prefill/decode batches on the NPU residency resolver.
            # The generic index-group resident shortcut uses the CUDA sparse
            # index converter when a batch also contains prefill tokens.
            if _EXTRA_CTX.hisparse_offload_graph and not _row_fetch_graph_matches_eager(cache):
                # Fails the capture of the row-fetch graphs; they are dropped.
                raise RuntimeError(
                    "HiSparse row-fetch decode graph: the capture batch is not a decode batch "
                    "for the index group, or the group mixes target and draft layers, so a "
                    "replayed step would not fetch the rows of every layer as an eager step does."
                )
            _record_row_fetch(cache)
            physical = cache.swap_in(
                metadata.req_id_per_token[:num_decode],
                block_table=cache.source_block_table,
                logical_topk_indices=logical[:num_decode],
                block_size=metadata.block_size,
                num_valid_rows=metadata.query_start_loc[-1:],
            )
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
