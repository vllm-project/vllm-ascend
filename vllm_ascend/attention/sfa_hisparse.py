# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend SFA execution over upstream HiSparse's resident and hot cache pool."""

import math
import os
from dataclasses import dataclass
from typing import cast

import torch
from torch.overrides import TorchFunctionMode
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import current_stream
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup, SparseMLAIndexGroupBuilder
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan as build_core_prefill_plan
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs
from vllm_ascend.attention.indexer import INDEXER_K_CACHE_SLOT, INDEXER_SCALE_CACHE_SLOT
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.hisparse import cache_ops, lim_ops
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.lim_ops import LIM_CACHE_BLOCK_SIZE, LIM_TAIL_TOKENS, LIM_TOPK, LIMStepMetadata, LIMWorkspace
from vllm_ascend.hisparse.pcp import hisparse_write_target, prepare_pcp_query_metadata, prepare_pcp_query_states
from vllm_ascend.ops.triton.hisparse import _TRITON_SCATTER_MIN_REPRESENTATIVES, scatter_min_representatives

# Bound the temporary D2D packing workspace independently of prefill length.
_ATTENTION_CHUNK_ROWS = 32
# Temporary eager-only cross-check of LIM's Top-K against the regular QLI op.
_LIM_DEBUG_CHECK = os.environ.get("VLLM_ASCEND_LIM_DEBUG_CHECK", "0") == "1"
_LIM_DUMP = os.environ.get("VLLM_ASCEND_LIM_DUMP", "")
_LIM_DEBUG_PHYS = os.environ.get("VLLM_ASCEND_LIM_DEBUG_PHYS", "0") == "1"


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
    has_prefill = getattr(metadata, "hisparse_write_has_prefill", None)
    if has_prefill is None:
        cache.finish_kv_update()
    elif (
        not cache.dummy_batch
        and has_prefill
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
    # Fused LIM decode step; ``None`` keeps the regular Top-K + resolver path.
    lim: LIMStepMetadata | None = None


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
        # Fused LIM step vectors live per captured draft owner, like the
        # request-row buffers above.
        self._lim_fused = get_ascend_config().hisparse_fused_lim
        self._lim_steps: dict[int | None, dict[str, torch.Tensor]] = {}
        self._lim_request_capacity = vllm_config.scheduler_config.max_num_seqs
        self._lim_arange: torch.Tensor | None = None
        self._lim_context = vllm_config.compilation_config.static_forward_context

    def _lim_workspace(self) -> LIMWorkspace | None:
        if not self._lim_fused:
            return None
        missing = []
        for name in self.layer_names:
            try:
                layer = self._lim_context[name]
            except (KeyError, TypeError) as error:
                missing.append(f"{name}: no forward-context entry ({type(error).__name__})")
                continue
            cache = getattr(layer, "hisparse_cache", None)
            group = getattr(getattr(cache, "runtime", None), "index_group", None)
            workspace = getattr(group, "_ascend_lim_workspace", None)
            if workspace is not None:
                return workspace
            missing.append(
                f"{name}: layer={type(layer).__name__} cache={cache is not None} "
                f"group={group is not None} workspace={workspace is not None}"
            )
        logger.info_once("[hisparse] fused LIM workspace missing: %s", "; ".join(missing[:3]), scope="process")
        return None

    def _lim_step_buffers(self, draft_index: int | None, workspace: LIMWorkspace) -> dict[str, torch.Tensor]:
        buffers = self._lim_steps.get(draft_index)
        if buffers is None:
            device = self.device
            requests, tokens = self._lim_request_capacity, self._row_capacity
            vectors = {
                name: torch.empty(requests, dtype=torch.int32, device=device)
                for name in (
                    "query_ends",
                    "seq_lens",
                    "prefix",
                    "cache",
                    "state",
                    "pools",
                    "resolver_states",
                    "long_rows",
                )
            }
            # Per-token rows and per-request row masks stay int32: the Triton
            # translators never load int1, and where() casts on demand.
            vectors.update(
                {
                    name: torch.empty(tokens, dtype=torch.int32, device=device)
                    for name in ("token_requests", "token_long", "token_visible", "token_prefix")
                }
            )
            buffers = vectors
            self._lim_steps[draft_index] = buffers
        return buffers

    def _build_lim_step(
        self,
        metadata: AscendHiSparseMetadata,
        common_attn_metadata,
        draft_index: int | None,
        count: int,
    ) -> LIMStepMetadata | None:
        """Derive LIM's device vectors for a decode-only batch.

        Mixed batches keep ``None`` and reset the request history so the next
        decode batch re-fills instead of trusting a stale slot map. Every value
        LIM or the attention path reads is written into persistent storage so
        ACL graph replay only refreshes contents.
        """
        workspace = self._lim_workspace()
        if workspace is None:
            return None
        layout = workspace.layout
        runtime = self._lim_context[self.layer_names[0]].hisparse_cache.runtime
        state_indices = runtime.request_state_indices
        if state_indices is None or state_indices.numel() > layout.state_rows:
            raise RuntimeError(
                "HiSparse fused LIM request state rows do not match the prepared slot map: "
                f"{state_indices.numel() if state_indices is not None else None} > {layout.state_rows}"
            )
        if metadata.num_prefills:
            workspace.reset()
            logger.info_once("[hisparse] fused LIM step skipped: mixed prefill/decode batch", scope="process")
            return None
        tokens = metadata.num_decode_tokens
        if tokens != metadata.num_input_tokens or metadata.req_id_per_token is None:
            # Only pure decode batches carry the one-request-per-row layout LIM
            # and the HiSparse decode attention path assume.
            workspace.reset()
            logger.info_once("[hisparse] fused LIM step skipped: padded or token-mapped decode batch", scope="process")
            return None
        if self._lim_arange is None:
            self._lim_arange = torch.arange(self._row_capacity, dtype=torch.int32, device=self.device)
        buffers = self._lim_step_buffers(draft_index, workspace)
        if buffers["token_requests"].shape[0] < tokens or buffers["seq_lens"].shape[0] < count:
            raise RuntimeError("HiSparse fused LIM step exceeds its prepared metadata buffers")
        query_ends = metadata.query_start_loc[1 : count + 1]
        widths = query_ends - metadata.query_start_loc[:count]
        seq_lens = metadata.seq_lens[:count]
        prefix, cache, long_rows = lim_ops.lim_request_geometry(seq_lens, widths, layout.cache_limit)
        pools = lim_ops.lim_pool_entries(state_indices[:count], layout.scratch_row)
        state = lim_ops.lim_request_states(long_rows, cache, prefix, pools, workspace.last_cache, workspace.last_prefix)
        requests = metadata.req_id_per_token[:tokens]
        rows = requests.clamp_min(0).long()
        offsets = self._lim_arange[:tokens] - metadata.query_start_loc[rows]
        visible = seq_lens[rows] - (widths[rows] - 1 - offsets)
        token_long = long_rows[rows] & (requests >= 0)
        resolver_states = torch.where(long_rows, -1, state_indices[:count])
        # Row masks are int32 so the Triton translators never load int1.
        for name, value in (
            ("query_ends", query_ends),
            ("seq_lens", seq_lens),
            ("prefix", prefix),
            ("cache", cache),
            ("state", state),
            ("pools", pools),
            ("long_rows", long_rows.to(torch.int32)),
            ("resolver_states", resolver_states),
        ):
            buffers[name][:count].copy_(value)
        for name, value in (
            ("token_requests", requests),
            ("token_long", token_long.to(torch.int32)),
            ("token_visible", visible),
            ("token_prefix", prefix[rows]),
        ):
            buffers[name][:tokens].copy_(value)
        views = {name: tensor[:count] for name, tensor in buffers.items() if not name.startswith("token_")}
        views.update({name: tensor[:tokens] for name, tensor in buffers.items() if name.startswith("token_")})
        # Host-only decision: the masked resolver launch costs a full-width
        # publish of every long row (~3 ms per call) whose output LIM discards.
        # Skip it when the CPU sequence-length bound proves all rows long.
        resolver_short_rows = lim_ops.lim_resolver_short_rows(
            getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None),
            count,
            max_decode_query_len(self.vllm_config),
        )
        return LIMStepMetadata(count=count, tokens=tokens, resolver_short_rows=resolver_short_rows, **views)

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
        metadata.lim = self._build_lim_step(metadata, common_attn_metadata, draft_index, metadata.num_reqs)
        return metadata


class AscendHiSparseImpl(AscendSFAImpl):
    """Keep HiSparse residency decisions on device, with an SFA layout bridge."""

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
            builder = SparseMLAIndexGroupBuilder(self.topk_indices_buffer)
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
        self.topk = self.index_group.logical_topk_indices.shape[-1]
        if self.topk % 128:
            raise ValueError("Ascend HiSparse SFA requires top-k to be divisible by 128")
        max_rows = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        self._kv_staging_capacity = (max_rows + 127) // 128 * 128
        self.use_fused_lim = False
        self.lim_quantized = False
        self.lim_workspace: LIMWorkspace | None = None
        self._lim_metadata: AscendHiSparseMetadata | None = None
        self._lim_debug_calls = 0
        self._lim_debug_ref = None
        self._lim_phys_done = False
        if get_ascend_config().hisparse_fused_lim:
            self._init_fused_lim()

    def _init_fused_lim(self) -> None:
        """Bind the leader layer to the LIM operator for its indexer format.

        LIM fuses the indexer Top-K with the per-request hot-slot map and its
        miss lists. Only the group leader owns the indexer result that the
        followers reuse, so only it allocates the slot map; followers keep the
        regular resolver for their own Hot slab. BF16/FP16 index caches run
        ``npu_fused_lightning_indexer_manage``; INT8 (C8) caches run the
        quantized variant with the indexer's real dequant scales.
        """
        if self.index_group_index != 0 or not self.has_indexer or self.skip_topk:
            return
        assert self.indexer is not None
        query_width = max_decode_query_len(self.vllm_config)
        quantized = bool(self.indexer.enable_sparse_li_c8)
        # The C8 cache dtype derives from indexer_kv_dtype exactly like the
        # indexer backend does; not every indexer wrapper carries the attr.
        indexer_kv = "int8"
        if quantized:
            from vllm.config import get_current_vllm_config

            indexer_kv = getattr(get_current_vllm_config().attention_config, "indexer_kv_dtype", "int8")
        reason = lim_ops.fused_lim_disable_reason(
            topk=self.topk,
            query_width=query_width,
            n_head=self.indexer.n_head,
            quantized_indexer=quantized,
            pcp_enabled=self.pcp_enabled,
            c4_indexer=bool(getattr(self.indexer, "enable_sparse_li_c4", get_ascend_config().enable_sparse_li_c4)),
            fp8_indexer=indexer_kv == "fp8",
        )
        if reason is not None:
            raise ValueError(f"hisparse_fused_lim is enabled but unsupported for {self.layer_name}: {reason}")
        lim_ops.lim_operator(quantized=quantized)
        self.lim_quantized = quantized
        runtime = self.hisparse_cache.runtime
        state_rows = (
            runtime.request_state_indices.numel()
            if runtime.request_state_indices is not None
            else self.vllm_config.scheduler_config.max_num_seqs
        )
        layout = lim_ops.resolve_lim_layout(
            region_stride=runtime.region_stride,
            max_model_len=self.vllm_config.model_config.max_model_len,
            state_rows=state_rows,
            query_width=query_width,
            topk=self.topk,
        )
        # LIM only ever runs on decode-only batches; its per-token mirrors are
        # sized by the padded decode row bound rather than the prefill token
        # capacity (which would reserve ~340 MiB of dead rows per leader layer).
        lim_rows = lim_ops.lim_row_bound(
            max_num_seqs=self.vllm_config.scheduler_config.max_num_seqs,
            capture_size=self.vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            query_width=query_width,
        )
        self.lim_workspace = LIMWorkspace(
            layout,
            max_rows=lim_rows,
            max_requests=self.vllm_config.scheduler_config.max_num_seqs,
            device=self.index_group.logical_topk_indices.device,
        )
        # Core's worker and the metadata builder look the workspace up through
        # ``runtime.index_group`` (the runtime-side HiSparseIndexGroup that owns
        # copy_stream/shared_topk), not through the builder-side
        # HiSparseMLAIndexGroup in ``self.index_group``; the two are distinct
        # objects, so hang it where the readers look.
        runtime.index_group._ascend_lim_workspace = self.lim_workspace
        self.use_fused_lim = True
        logger.info_once(
            "[hisparse] Layer %s uses fused LIM (%s): cache_limit=%d tail=%d source_capacity=%d state_rows=%d",
            self.layer_name,
            "INT8 C8, npu_fused_quant_lightning_indexer_manage"
            if quantized
            else "BF16/FP16, npu_fused_lightning_indexer_manage",
            layout.cache_limit,
            LIM_TAIL_TOKENS,
            layout.source_capacity,
            layout.state_rows,
            scope="process",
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

    def _workspace(self, dtype, width: int | None = None):
        # The fused LIM path attends to Top-K plus the tail ring.
        width = self.topk if width is None else width
        key = ("ascend_hisparse_attention", width, self.kv_lora_rank, self.qk_rope_head_dim, dtype)

        def allocate():
            device = self.index_group.logical_topk_indices.device
            shape = (_ATTENTION_CHUNK_ROWS, width, 1)
            return (
                torch.empty((*shape, self.kv_lora_rank), dtype=dtype, device=device),
                torch.empty((*shape, self.qk_rope_head_dim), dtype=dtype, device=device),
                torch.arange(_ATTENTION_CHUNK_ROWS * width // 128, dtype=torch.int32, device=device).view(
                    _ATTENTION_CHUNK_ROWS, width // 128
                ),
                torch.arange(width, dtype=torch.int32, device=device).view(1, 1, width),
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
        self._lim_metadata = cast(AscendHiSparseMetadata, attn_metadata) if self.use_fused_lim else None
        try:
            return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
        finally:
            self._lim_metadata = None

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata) -> None:
        """Route the indexer Top-K through LIM for decode-only fused steps."""
        if not self.use_fused_lim:
            return
        metadata = self._lim_metadata
        step = metadata.lim if metadata is not None else None
        indexer_metadata.topk_selector = self._lim_select if step is not None else None

    def _lim_select(self, query, weights, indexer, indexer_metadata, query_scale=None):
        metadata = self._lim_metadata
        assert metadata is not None and metadata.lim is not None
        workspace = self.lim_workspace
        assert workspace is not None
        # The indexer hands over its raw q_li, which may be flat [T*N, 128]; the
        # kernel wants [T, N, 128] exactly like the Copy-SFA offload path.
        query = query.view(-1, indexer.n_head, LIM_CACHE_BLOCK_SIZE)
        index_cache = indexer.k_cache.kv_cache[INDEXER_K_CACHE_SLOT]
        if index_cache.is_contiguous():
            index_cache = index_cache.view(-1, LIM_CACHE_BLOCK_SIZE, 1, 128)
        # HiSparse's shared slab hands over page-strided views; run_lim stages
        # the batch's pages densely for the LIM kernel in that case.
        elif index_cache.shape[1:] != (LIM_CACHE_BLOCK_SIZE, 1, 128):
            raise RuntimeError(
                f"HiSparse fused LIM index cache must be [blocks, 128, 1, 128], got {tuple(index_cache.shape)}"
            )
        key_scale = None
        if self.lim_quantized:
            # Same scale plumbing as the Copy-SFA offload path: the indexer
            # hands over the per-(token, head) query scale of its quantized
            # query, and the key scale lives in the indexer scale cache slot.
            assert query_scale is not None, "C8 LIM requires query_dequant_scale from the indexer"
            query_scale = query_scale.view(-1, indexer.n_head)
            key_scale = indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT]
            if key_scale.dim() == 4:
                key_scale = key_scale.squeeze(2)
            if key_scale.is_contiguous():
                key_scale = key_scale.reshape(index_cache.shape[0], LIM_CACHE_BLOCK_SIZE, 1)
        pre_slotmap = workspace.slot_map.clone() if (_LIM_DUMP and self._lim_debug_calls == 0) else None
        result = lim_ops.run_lim(
            workspace,
            weights=weights,
            query=query,
            index_cache=index_cache,
            index_block_table=indexer_metadata.block_table,
            step=metadata.lim,
            quantized=self.lim_quantized,
            query_scale=query_scale,
            key_scale=key_scale,
        )
        if (
            _LIM_DEBUG_CHECK
            and not _EXTRA_CTX.capturing
            and self._lim_debug_calls < 12
            and metadata.lim is not None
            and bool((metadata.lim.state[: metadata.lim.count] >= lim_ops.LIM_STATE_FIRST_DECODE).any())
        ):
            self._lim_debug_check(
                result,
                query,
                weights,
                query_scale,
                indexer,
                indexer_metadata,
                metadata.lim,
                index_cache,
                key_scale,
                pre_slotmap,
            )
        return result

    def _lim_debug_check(
        self, result, query, weights, query_scale, indexer, indexer_metadata, step, index_cache, key_scale, pre_slotmap
    ):
        """Eager-only: compare LIM's per-route Top-K with the regular QLI op."""
        import torch_npu

        tokens = step.tokens

        self._lim_debug_calls += 1
        try:
            ref = torch_npu.npu_quant_lightning_indexer(
                query=query.view(tokens, indexer.n_head, LIM_CACHE_BLOCK_SIZE),
                key=indexer.k_cache.kv_cache[INDEXER_K_CACHE_SLOT],
                weights=weights[:tokens].to(torch.float16),
                query_dequant_scale=query_scale.view(tokens, indexer.n_head),
                key_dequant_scale=indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT].squeeze(2),
                actual_seq_lengths_query=indexer_metadata.actual_seq_lengths_query,
                actual_seq_lengths_key=indexer_metadata.actual_seq_lengths_key,
                block_table=indexer_metadata.block_table,
                query_quant_mode=0,
                key_quant_mode=0,
                layout_query="TND",
                layout_key="PA_BSND",
                sparse_count=LIM_TOPK,
                sparse_mode=3,
                pre_tokens=torch.iinfo(torch.int64).max,
                next_tokens=torch.iinfo(torch.int64).max,
            )
            got = torch.where(
                result.reshape(tokens, -1) >= 0,
                result.reshape(tokens, -1),
                torch.zeros_like(result.reshape(tokens, -1)),
            ).to(torch.int64)
            ref = torch.where(
                ref.reshape(tokens, -1) >= 0, ref.reshape(tokens, -1), torch.zeros_like(ref.reshape(tokens, -1))
            ).to(torch.int64)
            sg = torch.sort(got, dim=1, descending=True).values
            sr = torch.sort(ref, dim=1, descending=True).values
            overlap = (sg == sr).float().mean(dim=1)
            reqs = step.token_requests[:tokens].to(torch.int64).clamp_min(0)
            first = step.state[reqs] == lim_ops.LIM_STATE_FIRST_DECODE
            ws = self.lim_workspace
            dst = ws.topk_dst[:tokens, 0].to(torch.int64)
            src = ws.topk_src[:tokens, 0].to(torch.int64)
            logger.warning(
                "[LIM-DBG] call=%d layer=%s tokens=%d count=%d first_rows=%d overlap_first=%.3f overlap_other=%.3f "
                "prefix=%s cache=%s state=%s seq=%s src[min,max]=[%d,%d] dst[min,max]=[%d,%d] misses=%d miss_counts=%s",
                self._lim_debug_calls,
                self.layer_name,
                tokens,
                step.count,
                int(first.sum()),
                float(overlap[first].mean()) if bool(first.any()) else -1.0,
                float(overlap[~first].mean()) if bool((~first).any()) else -1.0,
                step.prefix[: step.count].tolist(),
                step.cache[: step.count].tolist(),
                step.state[: step.count].tolist(),
                step.seq_lens[: step.count].tolist(),
                int(src.min()),
                int(src.max()),
                int(dst.min()),
                int(dst.max()),
                int(ws.topk_misses[:tokens].sum()),
                ws.miss_counts[: step.count].tolist(),
            )
            row = int(first.nonzero()[0]) if bool(first.any()) else 0
            logger.warning(
                "[LIM-DBG] row=%d got[:12]=%s ref[:12]=%s src[:12]=%s dst[:12]=%s",
                row,
                sg[row, :12].tolist(),
                sr[row, :12].tolist(),
                src[row, :12].tolist(),
                dst[row, :12].tolist(),
            )
        except Exception as error:  # noqa: BLE001
            logger.warning("[LIM-DBG] check failed: %r", error)
            return
        self._lim_debug_ref = ref.reshape(tokens, -1).cpu()
        if _LIM_DUMP and self._lim_debug_calls == 1 and self.layer_name.startswith("model.layers.0."):
            try:
                ws = self.lim_workspace
                staged_key, staged_scale, table = lim_ops.stage_lim_pages(
                    ws, index_cache, key_scale, indexer_metadata.block_table, step.count
                )
                torch.npu.synchronize()
                dump = dict(
                    query=query.cpu(),
                    weights=weights[:tokens].cpu(),
                    query_scale=query_scale[:tokens].cpu(),
                    block_table=indexer_metadata.block_table[: step.count].cpu(),
                    table=table.cpu(),
                    staged_key=staged_key.cpu(),
                    staged_scale=staged_scale.cpu(),
                    query_ends=step.query_ends.cpu(),
                    seq_lens=step.seq_lens.cpu(),
                    prefix=step.prefix.cpu(),
                    cache=step.cache.cpu(),
                    state=step.state.cpu(),
                    pools=step.pools.cpu(),
                    cache_limit=ws.layout.cache_limit,
                    source_capacity=ws.layout.source_capacity,
                    pre_slotmap=pre_slotmap.cpu(),
                    post_slotmap=ws.slot_map.cpu(),
                    lim_src=result.cpu(),
                    lim_dst=ws.topk_dst[:tokens].cpu(),
                    lim_misses=ws.topk_misses[:tokens].cpu(),
                    lim_msrc=ws.miss_src[: step.count].cpu(),
                    lim_mdst=ws.miss_dst[: step.count].cpu(),
                    lim_mcnt=ws.miss_counts[: step.count].cpu(),
                    ref=ref.cpu(),
                    asq=indexer_metadata.actual_seq_lengths_query.cpu(),
                    ask=indexer_metadata.actual_seq_lengths_key.cpu(),
                    layer=self.layer_name,
                    tokens=tokens,
                    count=step.count,
                )
                path = f"/tmp/lim_dump_{os.getpid()}.pt"
                torch.save(dump, path)
                logger.warning("[LIM-DBG] dumped %s", path)
            except Exception as error:  # noqa: BLE001
                logger.warning("[LIM-DBG] dump failed: %r", error)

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

    def _c8_physical_attention(self, query, query_rope, cache, indices, *, indices_are_mapped=False, lengths=None):
        """Adapt native packed rows to the existing quantized SFA operation.

        Keep compaction stable, including duplicates. Decode lengths describe
        binding/graph geometry; Prefill retains current device writes. Neither
        path introduces a Host read or a new stream/event policy.
        """
        from vllm_ascend.hisparse.c8 import c8_storage_view, compact_c8_indices, map_c8_physical_indices

        query_ends, key_length = self._c8_length_workspace() if lengths is None else lengths
        scale = self.scale
        view, block, stride_rows, capacity = c8_storage_view(cache)
        rows = query.shape[0]
        if query.ndim != 3 or query.dtype != torch.bfloat16 or query.shape[-1] != self.kv_lora_rank or rows <= 0:
            raise ValueError("HiSparse C8 query must be nonempty BF16 [queries, heads, 512]")
        if query_rope.shape != (*query.shape[:-1], 64) or query_rope.dtype != query.dtype:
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

        latent, rope, block_table, indices, query_ends = self._workspace(query.dtype, physical_topk.shape[-1])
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

    def _execute_lim_attention_process(self, ql_nope, q_pe, topk_indices, metadata):
        """Consume LIM's outputs for one decode step.

        Long rows: LIM already resolved residency, so its per-route misses and
        the tail ring are gathered Host -> Hot directly. Short rows keep the
        regular resolver, which skips the long rows through a masked copy of
        the request state rows. Both results merge into one physical selection
        of Top-K + tail rows per query.
        """
        step = metadata.lim
        workspace = self.lim_workspace
        cache = self.hisparse_cache
        runtime = cache.runtime
        ops = runtime.cache_ops
        assert step is not None and workspace is not None
        tokens, count = step.tokens, step.count
        assert cache.source_block_table is not None and metadata.req_id_per_token is not None
        assert metadata.query_start_loc is not None
        logical = topk_indices.squeeze(1) if topk_indices.ndim == 3 else topk_indices
        if logical.shape != (tokens, LIM_TOPK):
            raise RuntimeError(f"HiSparse fused LIM selection must be [T, {LIM_TOPK}], got {tuple(logical.shape)}")
        self.index_group.set_logical_topk_ready(self.index_group_index)
        # LIM wrote logical slots; translate them on the compute stream so the
        # copy stream depends on a single point of the compute stream.
        cache_ops.map_lim_topk_rows(
            workspace,
            topk_dst=workspace.topk_dst[:tokens, 0],
            topk_src=workspace.topk_src[:tokens, 0],
            request_rows=step.token_requests,
            long_rows=step.long_rows,
            visible=step.token_visible,
            prefix=step.token_prefix,
            hot_block_table=runtime.hot_block_table,
            source_block_table=cache.source_block_table,
            block_size=metadata.block_size,
            rows=tokens,
        )
        cache_ops.map_lim_fill_rows(
            workspace,
            miss_src=workspace.miss_src[:count],
            miss_dst=workspace.miss_dst[:count],
            hot_block_table=runtime.hot_block_table,
            source_block_table=cache.source_block_table,
            block_size=metadata.block_size,
            count=count,
        )
        cache_ops.build_lim_tail_plan(
            workspace,
            long_rows=step.long_rows,
            prefix=step.prefix,
            seq_lens=step.seq_lens,
            hot_block_table=runtime.hot_block_table,
            source_block_table=cache.source_block_table,
            block_size=metadata.block_size,
            count=count,
        )
        # Pages that are still GPU-resident (every page a decode step has just
        # written, and all pages of a request without a Hot region) are read
        # from their Resident page; the Host mirror of such a page is not
        # complete when this layer's attention runs.
        hot_block = runtime.hot.block_size
        residency, resident_stride_rows = None, hot_block
        view = cache.view
        if cache.block_table is not None and view is not None:
            page_stride, remainder = divmod(view.attention_block_stride, view.block_size)
            if remainder == 0 and page_stride >= 1 and cache.block_table.size(1) > 0:
                residency = cache.block_table
                resident_stride_rows = page_stride * metadata.block_size
        cache_ops.map_lim_attention_rows(
            workspace,
            hot_rows=workspace.dst_physical[:tokens],
            sources=workspace.topk_src[:tokens, 0],
            tail_rows=workspace.tail_physical[:tokens],
            request_rows=step.token_requests,
            pools=step.pools,
            residency=residency,
            long_rows=step.long_rows,
            visible=step.token_visible,
            prefix=step.token_prefix,
            hot_block=hot_block,
            attention_block_stride=runtime.hot.attention_block_stride,
            resident_stride_rows=resident_stride_rows,
            rows=tokens,
        )
        group = runtime.index_group
        group.copy_stream.wait_stream(current_stream())
        with group.copy_stream:
            for name, src, dst, cnt in (
                (
                    "route",
                    workspace.src_physical[:tokens],
                    workspace.dst_physical[:tokens],
                    workspace.topk_misses[:tokens],
                ),
                ("fill", workspace.fill_src[:count], workspace.fill_dst[:count], workspace.miss_counts[:count]),
                ("tail", workspace.tail_src[:count], workspace.tail_dst[:count], workspace.tail_counts[:count]),
            ):
                ops.hisparse_gather_compact(runtime.host_cache, runtime.hot.cache, src, dst, cnt)
            if workspace.copy_ready_event is None:
                workspace.copy_ready_event = torch.Event()
            workspace.copy_ready_event.record(group.copy_stream)
        current_stream().wait_event(workspace.copy_ready_event)
        long_tokens = step.token_long[:, None] != 0
        if step.resolver_short_rows:
            # Short rows only: the masked state table hides long rows from the
            # resolver so it never touches LIM's slot map or LRU entries.
            saved_states = runtime.request_state_indices
            runtime.request_state_indices = step.resolver_states
            try:
                resolved = cache.swap_in(
                    metadata.req_id_per_token[:tokens],
                    block_table=cache.source_block_table,
                    logical_topk_indices=logical,
                    block_size=metadata.block_size,
                    num_valid_rows=metadata.query_start_loc[-1:],
                )
            finally:
                runtime.request_state_indices = saved_states
            workspace.physical[:tokens, :LIM_TOPK].copy_(
                torch.where(long_tokens, workspace.attn_topk[:tokens], resolved)
            )
        else:
            # Every row is long: LIM owns the whole selection. Publish the same
            # invalid markers the masked resolver would have written for the
            # group's shared rows so followers never read a stale step, and
            # leave the swap plan empty so their staging gathers nothing.
            shared_rows = runtime._step_rows(tokens)
            shared = runtime.index_group.shared_topk
            shared.physical_topk_indices[shared_rows].fill_(-1)
            shared.swap_counts[shared_rows].zero_()
            workspace.physical[:tokens, :LIM_TOPK].copy_(workspace.attn_topk[:tokens])
        workspace.physical[:tokens, LIM_TOPK:].copy_(torch.where(long_tokens, workspace.attn_tail[:tokens], -1))
        lengths = None
        if self.enable_sparse_sfa_c8:
            query_lengths, key_length = ops.attention_lengths
            lengths = query_lengths[:1], key_length
        if (
            _LIM_DEBUG_PHYS
            and not self._lim_phys_done
            and self.layer_name.startswith("model.layers.0.")
            and not _EXTRA_CTX.capturing
            and bool((step.state[:count] >= lim_ops.LIM_STATE_FIRST_DECODE).any())
        ):
            self._lim_phys_done = True
            self._lim_debug_physical(step, metadata, workspace, tokens, count)
        return self._attention_physical(
            ql_nope[:tokens],
            q_pe[:tokens] if q_pe is not None else None,
            self.index_group.physical_kv_cache(self.index_group_index),
            workspace.physical[:tokens],
            indices_are_mapped=ops.attention_capacity > 0,
            lengths=lengths,
        )

    def _lim_debug_physical(self, step, metadata, workspace, tokens, count):
        """Eager-only: verify Host->Hot payload of LIM's fill/tail and the attention selection."""
        try:
            cache = self.hisparse_cache
            runtime = cache.runtime
            group = runtime.index_group
            current_stream().wait_stream(group.copy_stream)
            torch.npu.synchronize()
            dev = workspace.dst_physical.device
            hot = runtime.hot.cache
            host = runtime.host_cache
            width = hot.shape[2]
            hot_rows = hot.contiguous().reshape(-1, width)
            host_rows = host.contiguous()
            req = step.token_requests[:tokens].long().cpu()
            bs = int(metadata.block_size)
            sbt = cache.source_block_table.long().cpu()
            dst = workspace.dst_physical[:tokens].long().cpu()
            src = workspace.src_physical[:tokens].long().cpu()
            phys = workspace.physical[:tokens].long().cpu()
            tail_dst = workspace.tail_physical[:tokens].long().cpu()
            tail_counts = workspace.tail_counts[:count].long().cpu()

            def hot_keys(rows):
                idx = rows.to(dev)
                return {row.tobytes() for row in hot_rows[idx].view(torch.uint8).cpu().numpy()}

            def host_keys(rows):
                return {row.tobytes() for row in host_rows[rows].view(torch.uint8).numpy()}

            ref = self._lim_debug_ref
            for r in list(range(4)) + list(range(tokens // 2, tokens // 2 + 2)):
                rr = int(req[r])
                valid = (dst[r] >= 0) & (src[r] >= 0)
                fill_bad = len(hot_keys(dst[r][valid]) ^ host_keys(src[r][valid])) // 2
                td = tail_dst[r]
                tv = td >= 0
                tail_src = workspace.tail_src[rr][: int(tv.sum())].long().cpu()
                tail_bad = len(hot_keys(td[tv]) ^ host_keys(tail_src)) // 2
                topk_set = hot_keys(dst[r][valid])
                phys_topk = phys[r, :LIM_TOPK]
                phys_topk = phys_topk[phys_topk >= 0]
                phys_set = hot_keys(phys_topk)
                phys_tail = phys[r, LIM_TOPK:]
                phys_tail = phys_tail[phys_tail >= 0]
                tail_set = hot_keys(phys_tail)
                msg = (
                    f"[LIM-PHYS] row={r} req={rr} fill_valid={int(valid.sum())} fill_mismatch={fill_bad} "
                    f"tail_count={int(tv.sum())} tail_plan_count={int(tail_counts[rr])} tail_mismatch={tail_bad} "
                    f"phys_topk={phys_topk.numel()} phys_topk_in_dst={len(phys_set & topk_set)}/{len(phys_set)} "
                    f"phys_tail={phys_tail.numel()} phys_tail_in_ring={len(tail_set & tail_set)} "
                    f"dst_range=[{int(dst[r].min())},{int(dst[r].max())}] src_range=[{int(src[r].min())},{int(src[r].max())}] "
                    f"uniq_topk_rows={len(topk_set)} uniq_phys_rows={len(phys_set | tail_set)}"
                )
                if ref is not None and r < ref.shape[0]:
                    pos = ref[r].long()
                    pos = pos[pos >= 0]
                    blocks = sbt[rr].clamp_min(0)
                    hrows = blocks[pos // bs] * bs + pos % bs
                    ref_set = host_keys(hrows)
                    lim_all = phys_set | tail_set
                    msg += (
                        f" ref_rows={len(ref_set)} ref_in_lim_attention={len(ref_set & lim_all)} "
                        f"ref_only={len(ref_set - lim_all)} host_dup_rows={len(hrows) - len(ref_set)}"
                    )
                logger.warning(msg)
            rr = int(req[0])
            tc = int(tail_counts[rr])
            ts = workspace.tail_src[rr][:tc].long().cpu().tolist()
            tdd = workspace.tail_dst[rr][:tc].long().cpu().tolist()
            bad = [
                i
                for i, (a, b) in enumerate(zip(ts, tdd))
                if hot_keys(torch.tensor([b])) != host_keys(torch.tensor([a]))
            ]
            logger.warning(
                "[LIM-PHYS] req0 tail plan: src[:5]=%s dst[:5]=%s mismatch_idx[:8]=%s hot_block_table[req0,:6]=%s "
                "source_block_table[req0,:6]=%s",
                ts[:5],
                tdd[:5],
                bad[:8],
                runtime.hot_block_table[rr][:6].tolist(),
                sbt[rr][:6].tolist(),
            )
        except Exception as error:  # noqa: BLE001
            logger.warning("[LIM-PHYS] check failed: %r", error)

    def _try_c8_resident_prefill(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths):
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_actual_tokens - num_decode_tokens
        if (
            not self.enable_sparse_sfa_c8
            or metadata.hisparse_for_capture
            or query_rope is None
            or num_prefill_tokens <= 0
            or metadata.num_reqs != num_decodes + metadata.num_prefills
            or not (query.shape[0] == logical_topk.shape[0] == num_prefill_tokens)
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
            or query_ends.shape != (metadata.num_reqs,)
            or key_lengths.shape != (metadata.num_reqs,)
        ):
            return None
        if (
            get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
            or torch.npu.is_current_stream_capturing()
        ):
            return None

        # Read the exact layer's live Resident table after the connector updates
        # it. The dense HMA alias includes gaps, so scale only its physical pages.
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
        table = cache.block_table.index_select(0, state_indices[num_decodes : metadata.num_reqs].to(torch.long))
        table.clamp_min_(0).mul_(page_stride)
        if num_decodes:
            query_ends = query_ends[num_decodes:] - num_decode_tokens
            key_lengths = key_lengths[num_decodes:]
        output = super()._execute_sparse_flash_attention_process(
            query,
            query_rope,
            (storage.unsqueeze(2),),
            logical_topk.unsqueeze(1),
            metadata,
            query_ends,
            key_lengths,
            block_table=table,
        )
        logger.info_once("[hisparse] Resident paged Prefill active: mixed=%s", bool(num_decodes), scope="process")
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
        metadata = cast(AscendHiSparseMetadata, attn_metadata)
        if self.use_fused_lim and metadata.lim is not None:
            # LIM only accepts pure decode batches (``_build_lim_step`` returns
            # ``None`` otherwise), so the prefill/decode split below never applies.
            return self._execute_lim_attention_process(ql_nope, q_pe, topk_indices, metadata)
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
            prefill_output = self._try_c8_resident_prefill(
                query, query_rope, logical[num_decode:], metadata, actual_seq_lengths_query, actual_seq_lengths_key
            )
            if prefill_output is None:
                host = cache.runtime.host_cache
                host = host.view(-1, metadata.prefill.host_staging_plan.block_size, host.shape[-1])
                staged, staged_table, req_ids = self.index_group.stage_prefill_rows(
                    self.index_group_index, host, metadata
                )
                selected = logical[num_decode:]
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
