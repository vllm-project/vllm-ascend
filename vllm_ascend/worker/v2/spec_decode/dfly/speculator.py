# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy
from typing import Any, NamedTuple, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import get_draft_load_config, process_weights_after_loading
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.common.dfly_inputs import prepare_dfly_inputs
from vllm.models.hy_v4.common.dfly_speculator import DFlyProposeInputs
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.hy_v4_flash.dfly import CHECKPOINT_PREFIX, MODEL_PREFIX, FlashDFlyDraft, target_attention_layers
from vllm_ascend.ops.triton.hy_v4_flash.dfly import ATTENTION_BATCH_CHUNK
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin

from .aclgraph import DFlyAclGraphManager

logger = init_logger_ascend(__name__)


def _get_kv_cache_pool_bytes_per_block(vllm_config, kv_cache_groups) -> int | None:
    """Read the planner's block cost when the upstream builder API exposes it."""
    try:
        from vllm.v1.core import kv_cache_planning
        from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    except ImportError:
        return None

    get_pool_bytes = getattr(kv_cache_planning, "_pool_bytes_per_block_from_builder", None)
    if not callable(get_pool_bytes):
        return None
    builder = get_kv_cache_config_builder(vllm_config)
    return get_pool_bytes(builder, vllm_config, kv_cache_groups)


PREPARE_BLOCK = 256


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_c8_metadata_kernel(
    output,
    table_out,
    snapshot,
    table_in,
    active_ptr,
    sources,
    anchors,
    num_reqs,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    SNAPSHOT_STRIDE: tl.constexpr,
    SNAPSHOT_COL_STRIDE: tl.constexpr,
    TABLE_IN_STRIDE: tl.constexpr,
    TABLE_IN_COL_STRIDE: tl.constexpr,
    TABLE_OUT_STRIDE: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    query_offset = tl.program_id(1)
    real = req < num_reqs
    active = tl.load(active_ptr + req).to(tl.int1)
    source = tl.load(sources + req).to(tl.int64)
    anchor = tl.load(anchors + req)
    start = anchor - WINDOW
    # Each query writes its own complete index row. No fill/cat/copy staging.
    for first in range(0, OUT_WIDTH, BLOCK):
        col = first + tl.arange(0, BLOCK)
        history = tl.load(
            snapshot + source * SNAPSHOT_STRIDE + col * SNAPSHOT_COL_STRIDE,
            active & (col < TOPK),
            -1,
        )
        history = tl.where((history >= 0) & (history < start), history, -1)
        local_col = col - TOPK
        local = tl.maximum(start + local_col, -1)
        causal_col = local_col - WINDOW
        value = tl.where(
            col < TOPK,
            history,
            tl.where(local_col < WINDOW, local, tl.where(causal_col <= query_offset, anchor + causal_col, -1)),
        )
        value = tl.where(active, value, -1)
        tl.store(output + (req * WIDTH + query_offset) * OUT_WIDTH + col, value, col < OUT_WIDTH)
    if query_offset == 0:
        for first in range(0, TABLE_COLS, BLOCK):
            col = first + tl.arange(0, BLOCK)
            value = tl.load(
                table_in + req * TABLE_IN_STRIDE + col * TABLE_IN_COL_STRIDE,
                real & (col < TABLE_COLS),
                0,
            )
            tl.store(table_out + req * TABLE_OUT_STRIDE + col, value, col < TABLE_COLS)


def try_prepare_c8_metadata(snapshot, current, table, indices, active, sources, anchors, num_reqs, batch, window):
    if not HAS_TRITON or indices.device.type != "npu":
        return False
    if (
        indices.ndim != 3
        or not indices.is_contiguous()
        or snapshot.ndim != 2
        or current.ndim != 2
        or table.ndim != 2
        or not table.is_contiguous()
        or current.shape[0] < num_reqs
        or current.shape[1] < table.shape[1]
        or any(t.device != indices.device for t in (snapshot, current, table, active, sources, anchors))
        or any(t.ndim != 1 or not t.is_contiguous() for t in (active, sources, anchors))
        or indices.shape[-1] != snapshot.shape[1] + window + indices.shape[1]
    ):
        return False
    _prepare_c8_metadata_kernel[(batch, indices.shape[1])](
        indices,
        table,
        snapshot,
        current,
        active,
        sources,
        anchors,
        num_reqs,
        indices.shape[1],
        snapshot.shape[1],
        window,
        snapshot.stride(0),
        snapshot.stride(1),
        current.stride(0),
        current.stride(1),
        table.stride(0),
        table.shape[1],
        indices.shape[-1],
        PREPARE_BLOCK,
        num_warps=1,
    )
    return True


def draft_quant_config(config):
    """Load checkpoint quantization metadata before mapping the draft namespace."""
    quant = VllmConfig.get_quantization_config(config.model_config, config.load_config)
    if quant is not None:
        overrides = {
            f"{CHECKPOINT_PREFIX}{i}.": f"{MODEL_PREFIX}.layers.{i}."
            for i in range(config.model_config.hf_text_config.num_hidden_layers)
        }
        overrides[CHECKPOINT_PREFIX] = f"{MODEL_PREFIX}."
        quant.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix=overrides))
        quant.packed_modules_mapping = FlashDFlyDraft.packed_modules_mapping.copy()
    return quant


class DFlyAttentionMetadata(NamedTuple):
    """C8 gather state; query K/V stay temporary instead of writing target KV."""

    block_size: int
    block_table: torch.Tensor
    indices: torch.Tensor
    query_positions: torch.Tensor


def build_reuse_indices(target_rows, anchor, width, window, active):
    """Combine the target's recalled history with the causal draft block."""
    starts = anchor[:, None] - window
    history = target_rows.masked_fill((target_rows < 0) | (target_rows >= starts), -1)
    batch = target_rows.shape[0]
    local = starts + torch.arange(window, device=anchor.device)
    offsets = torch.arange(width, device=anchor.device)
    positions = anchor[:, None] + offsets
    query = positions[:, None, :].expand(batch, width, width)
    query = query.masked_fill(offsets[None, :] > offsets[:, None], -1)
    result = torch.cat(
        (
            history[:, None, :].expand(-1, width, -1),
            local.clamp_min(-1)[:, None, :].expand(-1, width, -1),
            query,
        ),
        dim=-1,
    )
    return result.masked_fill(~active[:, None, None], -1)


class AscendFlashDFlySpeculator(LmheadTPDraftSamplingMixin, DraftModelSpeculator):
    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self._lmhead_tp_validate_draft_sampling()
        self.num_query_per_req = self.num_speculative_steps + 1
        self.offsets = torch.arange(self.num_query_per_req, device=device)
        self._step_cols = self.offsets[:-1].to(torch.int32)
        self.cudagraph_manager = None
        self._draft_vllm_config = copy(vllm_config)
        self._draft_vllm_config.model_config = self.draft_model_config
        self._draft_vllm_config.parallel_config = copy(self.speculative_config.draft_parallel_config)
        self._draft_vllm_config.parallel_config.enable_expert_parallel = False
        self._draft_vllm_config.parallel_config.is_moe_model = False
        self._init_query_buffers()

    def _init_query_buffers(self):
        self.query_capacity = min(self.max_num_reqs, self.max_num_tokens // self.num_query_per_req)
        self.target_hidden_states = torch.zeros(
            (self.query_capacity, self.hidden_size), dtype=self.dtype, device=self.device
        )
        self.active_requests = torch.zeros(self.query_capacity, dtype=torch.bool, device=self.device)
        self.source_rows = torch.zeros(self.query_capacity, dtype=torch.long, device=self.device)
        self.anchors = torch.zeros_like(self.source_rows)
        self.mrope_positions = None
        self.query_block_tables = None
        self.query_indices = None

    def load_draft_model(self, target_model, target_attn_layer_names):
        config = copy(self._draft_vllm_config)
        config.load_config = get_draft_load_config(config)
        # The target loader has already mapped checkpoint prefixes into the
        # language-model wrapper. Resolve the draft's exclusions from HF again.
        config.quant_config = draft_quant_config(config)

        if config.load_config.load_format not in ("auto", "safetensors", "fastsafetensors"):
            raise ValueError("DFly draft loading requires safetensors")
        loader = DefaultModelLoader(config.load_config)
        with set_current_vllm_config(config), set_default_torch_dtype(self.dtype):
            with torch.device(self.device):
                draft = FlashDFlyDraft(config)
            loader.load_weights(draft, self.draft_model_config)
            process_weights_after_loading(draft, self.draft_model_config, self.device)
        self._draft_vllm_config = config
        self.target, self.index_layers, self.kv_layers = target_attention_layers(target_model, draft.config)
        draft.bind_lm_head(self.target.lm_head)
        for attn in set(self.index_layers):
            if attn.indexer is None:
                raise ValueError("DFly target index must be produced by a sparse attention layer")
            attn.topk_snapshot = torch.empty(
                (self.max_num_tokens, draft.config.target_index_topk), dtype=torch.int64, device=self.device
            )
        for layer, source in zip(draft.layers, self.kv_layers, strict=True):
            layer.self_attn.bind_target(source)
        logger.info(
            "HYV4 Flash DFly loaded %d layers (FFN width %d), proposing %d tokens per step.",
            len(draft.layers),
            draft.ffn_width,
            self.num_speculative_steps,
        )
        return draft

    def reserve_kv_cache_memory(self, available_memory, kv_cache_groups):
        """Share the KV memory budget with the compact pages used by draft QSFA."""
        sources = set(self.kv_layers)
        budget, scratch_pages = self._plan_paged_c8_cache(available_memory, kv_cache_groups, sources)
        for source in sources:
            if hasattr(source, "dfly_c8_scratch_pages"):
                source.dfly_c8_scratch_pages = scratch_pages
        return budget

    def _plan_paged_c8_cache(self, available_memory, kv_cache_groups, sources):
        cache_config = self.vllm_config.cache_config
        # Imported KV bypasses the target write that maintains the compact pages.
        # Layerwise reuse also requires KV transfer, so it cannot reserve these pages.
        if self.vllm_config.kv_transfer_config is not None:
            reason = "KV transfer is enabled. Use local KV to enable direct reads"
        elif self.vllm_config.attention_config.hisparse_config is not None:
            reason = "HiSparse uses a separate KV allocator"
        elif cache_config.cache_dtype != "fp8":
            reason = f"cache dtype is {cache_config.cache_dtype}. Direct reads require FP8 KV"
        elif not is_950():
            reason = "direct reads require Ascend 950"
        elif not HAS_TRITON or not hasattr(torch.ops._C_ascend, "npu_kv_quant_sparse_flash_attention_vllm"):
            reason = "Triton or the QSFA custom operator is unavailable. Check the Ascend runtime build"
        else:
            reason = None
        if reason:
            logger.info_once("HY4 DFly paged C8 unavailable. %s. Falling back to gathered KV.", reason)
            return available_memory, 0

        layout = cache_config.get_resolved_kv_cache_layout()
        specs = {name: spec for group in kv_cache_groups for name, spec in get_group_layer_layouts(group).items()}
        if (
            not sources
            or not all(source.layer_name in specs for source in sources)
            or not layout.is_layer_compact
            or not layout.is_block_compact
            or not all(getattr(spec, "cache_dtype_str", None) == "hy4_packed" for spec in specs.values())
            or KVPPConfig.from_vllm_config(self.vllm_config).size != 1
            or not all(
                source.kv_storage_width == C8_ROW_BYTES
                and hasattr(source, "dfly_c8_scratch_pages")
                and callable(getattr(source, "allocate_dfly_c8_cache", None))
                and callable(getattr(source, "write_dfly_c8_cache", None))
                for source in sources
            )
        ):
            logger.info_once(
                "HY4 DFly paged C8 cannot allocate compact HY4 pages with this KV layout. "
                "Falling back to gathered KV. Direct reads require packed HY4 KV without KVPP."
            )
            return available_memory, 0

        bytes_per_block = _get_kv_cache_pool_bytes_per_block(self.vllm_config, kv_cache_groups)
        extra_page_bytes = sum(specs[source.layer_name].block_size * source.kv_storage_width for source in sources)
        if bytes_per_block is None or bytes_per_block <= 0 or extra_page_bytes <= 0:
            logger.warning_once(
                "HY4 DFly paged C8 cannot determine the KV page cost. Falling back to gathered KV. "
                "Check the vLLM KV planner and HY4 cache layout."
            )
            return available_memory, 0

        scratch_pages = min(self.query_capacity, ATTENTION_BATCH_CHUNK)
        if scratch_pages <= 0:
            logger.info_once("HY4 DFly paged C8 has no draft query capacity. Falling back to gathered KV.")
            return available_memory, 0
        scratch_bytes = scratch_pages * extra_page_bytes
        num_blocks = max(0, (available_memory - scratch_bytes) // (bytes_per_block + extra_page_bytes))

        override = cache_config.num_gpu_blocks_override
        # Preserve the requested context limit and the planner's reserved null block.
        required = override if override is not None else 2
        if override is None and self.vllm_config.model_config.original_max_model_len != -1:
            required = 1 + sum(group.max_allocated_blocks_per_request(self.vllm_config) for group in kv_cache_groups)
        if num_blocks < required:
            logger.warning_once(
                "HY4 DFly paged C8 can fit %d KV blocks but needs %d. Falling back to gathered KV. "
                "Increase the KV cache budget or reduce the configured context or block override.",
                num_blocks,
                required,
            )
            return available_memory, 0
        budget = available_memory if override is not None else num_blocks * bytes_per_block
        logger.info_once(
            "HY4 DFly paged C8 reserved compact KV for %d layers with %d scratch pages per layer.",
            len(sources),
            scratch_pages,
        )
        return budget, scratch_pages

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes=None,
    ):
        # Each draft layer reads its bound target's physical KV tensor and uses
        # that tensor's page size in _query_attention_state.

        self.model_state = model_state
        rope = getattr(model_state, "rope_state", None)
        if rope is not None:
            if rope.num_dims <= 0 or rope.prefill_delta.gpu.ndim != 1:
                raise ValueError("HYV4 DFly requires a one-dimensional per-request RoPE delta")
            self.mrope_positions = torch.zeros(
                (rope.num_dims, self.max_num_tokens), dtype=torch.long, device=self.device
            )

    def init_cudagraph_manager(self, cudagraph_mode):
        if not cudagraph_mode.has_full_cudagraphs() or self.speculative_config.enforce_eager:
            return
        if self.dp_size > 1 and not self._supports_dp_graph():
            logger.warning_once(
                "HYV4 DFly DP ACLGraph requires a local TP1 draft; keeping eager drafting for this layout."
            )
            return
        compilation = self.vllm_config.compilation_config
        width = self.num_query_per_req
        max_reqs = self.query_capacity
        graph_batches = sorted(
            {size for size in compilation.decode_cudagraph_capture_request_sizes or () if 0 < size <= max_reqs}
        )
        if not graph_batches:
            return
        self.cudagraph_manager = DFlyAclGraphManager(
            self._draft_vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {width: max_reqs},
            self,
            decode_request_sizes=graph_batches,
        )
        if self.dp_size > 1:
            logger.info(
                "HYV4 DFly DP ACLGraph enabled for %d replicas; capture request sizes: %s.",
                self.dp_size,
                graph_batches,
            )

    def _supports_dp_graph(self):
        for parallel in (self.vllm_config.parallel_config, self.speculative_config.draft_parallel_config):
            if any(
                getattr(parallel, field) != 1
                for field in (
                    "tensor_parallel_size",
                    "pipeline_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            ):
                return False
        embedding = self.target.model.embed_tokens
        head = self.target.lm_head
        if head.tp_size > 1 and getattr(head, "parallel_mode", None) is not VocabParallelMode.FINE_GRAINED:
            return False
        if embedding.tp_size > 1 and getattr(embedding, "token_exchange_group", None) is None:
            return False
        reduce_group = getattr(embedding, "output_reduce_group", None)
        if reduce_group is not None and reduce_group.world_size > 1:
            return False
        return all(getattr(module, "tp_size", 1) == 1 for module in self.model.modules())

    def _requires_dp_vocab_sync(self):
        """Inspect the shared target modules, rather than global TP settings."""
        if self.dp_size <= 1:
            return False
        head = self.target.lm_head
        exchange = getattr(self.target.model.embed_tokens, "token_exchange_group", None)
        return (getattr(head, "parallel_mode", None) is VocabParallelMode.FINE_GRAINED and head.tp_size > 1) or (
            exchange is not None and exchange.world_size > 1
        )

    @torch.inference_mode()
    def capture(self):
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return

        def create_forward_fn(desc):
            batch = desc.num_tokens // self.num_query_per_req
            # Follow upstream HYV4 DFly: prepare an all-padding query and its
            # attention state OUTSIDE the graph. Only the query model is captured.
            self._prepare_query(None, 0, batch)
            metadata = self._query_attention_state(desc, 0, None)
            return lambda mode: self._run_query_model(desc.num_tokens, metadata, mode)

        manager.capture(create_forward_fn)

    def _prepare_query(self, inputs: DFlyProposeInputs | None, num_reqs: int, padded_batch: int) -> None:
        buffers = self.input_buffers
        if inputs is None:
            # Capture and idle ranks use a masked query block without target rows.
            inputs = DFlyProposeInputs(
                buffers.query_start_loc,
                buffers.positions,
                self.idx_mapping,
                self.source_rows,
                self.source_rows,
                self.draft_tokens,
                self.target_hidden_states,
                self.temperature,
                self.seeds,
            )
        rope = getattr(self.model_state, "rope_state", None)
        prepare_dfly_inputs(
            input_ids=buffers.input_ids,
            positions=buffers.positions,
            is_padding=buffers.is_padding,
            query_start_loc=buffers.query_start_loc,
            seq_lens=buffers.seq_lens,
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            target_hidden_out=self.target_hidden_states,
            mrope_positions=self.mrope_positions,
            draft_idx_mapping=self.idx_mapping,
            out_temperature=self.temperature,
            out_seeds=self.seeds,
            target_query_start_loc=inputs.query_start_loc,
            target_positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            target_hidden=inputs.last_hidden_states,
            mrope_delta=rope.prefill_delta.gpu if rope is not None else None,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
            max_model_len=self.max_model_len_gpu,
            mask_token_id=self.model.config.mask_token_id,
            query_width=self.num_query_per_req,
            num_reqs=num_reqs,
            padded_batch=padded_batch,
        )

    def _init_attention_buffers(self):
        if self.query_block_tables is not None:
            return
        self.query_block_tables = tuple(
            torch.zeros(
                (self.query_capacity, cdiv(self.max_model_len, source.kv_cache.shape[2])),
                dtype=torch.int32,
                device=self.device,
            )
            for source in self.kv_layers
        )
        candidates = self.model.config.target_index_topk + (self.model.config.context_local_window or 0)
        self.query_indices = tuple(
            torch.full(
                (self.query_capacity, self.num_query_per_req, candidates + self.num_query_per_req),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            for _ in self.kv_layers
        )

    def _query_attention_state(self, desc, num_reqs, target_metadata):
        """Update persistent C8 metadata before either eager execution or replay.

        Unlike upstream MLA, DFlyAttention gathers history and concatenates
        temporary query K/V. It must not create writable slots into target KV.
        Native attention lengths are bounded by the fixed candidate width and
        are computed from these indices, not by a captured host max_seq_len.
        """
        self._init_attention_buffers()
        batch = desc.num_tokens // self.num_query_per_req
        positions = self.input_buffers.positions[: desc.num_tokens].view(batch, self.num_query_per_req)
        metadata = {}
        for layer, index, source, table, indices in zip(
            self.model.layers,
            self.index_layers,
            self.kv_layers,
            cast(list[torch.Tensor], self.query_block_tables),
            cast(list[torch.Tensor], self.query_indices),
            strict=True,
        ):
            current = None
            if num_reqs:
                target = target_metadata[source.layer_name]
                current = getattr(target, "block_table_tensor", None)
                if current is None:
                    current = target.block_table
            self._prepare_layer_metadata(index.topk_snapshot, current, table, indices, num_reqs, batch)
            metadata[layer.self_attn.layer_name] = DFlyAttentionMetadata(
                source.kv_cache.shape[2], table[:batch], indices[:batch], positions
            )
        return metadata

    def _prepare_layer_metadata(self, snapshot, current, table, indices, num_reqs, batch):
        window = self.model.config.context_local_window or 0
        if num_reqs and self.device.type == "npu":
            if try_prepare_c8_metadata(
                snapshot,
                current,
                table,
                indices,
                self.active_requests,
                self.source_rows,
                self.anchors,
                num_reqs,
                batch,
                window,
            ):
                return

        # Active request slots are overwritten below. Clear only replay padding
        # so stale rows from a larger preceding batch cannot enter the graph.
        if num_reqs < batch:
            table[num_reqs:batch].zero_()
            indices[num_reqs:batch].fill_(-1)
        if num_reqs:
            table[:num_reqs].copy_(current[:num_reqs, : table.shape[1]])
            selected = build_reuse_indices(
                snapshot[self.source_rows[:num_reqs]],
                self.anchors[:num_reqs],
                self.num_query_per_req,
                window,
                self.active_requests[:num_reqs],
            )
            indices[:num_reqs].copy_(selected)

    def _run_query_model(self, count, metadata, cg_mode):
        batch = count // self.num_query_per_req
        ids = self.input_buffers.input_ids[:count].view(batch, self.num_query_per_req)
        positions = (
            self.input_buffers.positions[:count] if self.mrope_positions is None else self.mrope_positions[:, :count]
        )
        saved_pad_size = getattr(self, "_lmhead_pad_size", None)
        self._lmhead_pad_size = batch
        try:
            for layer in self.model.layers:
                layer.self_attn.context = metadata[layer.self_attn.layer_name]
            # C8 metadata is passed explicitly to DFlyAttention.context. It is
            # not metadata for the generic Ascend attention backend.
            with set_forward_context(
                None,
                self._draft_vllm_config,
                num_tokens=count,
                cudagraph_runtime_mode=cg_mode,
                is_padding=self.input_buffers.is_padding[:count],
            ):
                self._draft_tokens(
                    ids,
                    positions,
                    self.target_hidden_states[:batch],
                    self.active_requests[:batch],
                    self.draft_tokens[:batch],
                )
        finally:
            self._lmhead_pad_size = saved_pad_size
            for layer in self.model.layers:
                layer.self_attn.context = None

    def _draft_tokens(self, ids, positions, target_hidden, active, result):
        embeddings = self.target.embed_input_ids(ids.flatten())
        anchor_embeddings = embeddings[:: self.num_query_per_req]
        anchor_embeddings.copy_(self.model.mtp_fusion(anchor_embeddings, target_hidden))
        hidden = self.model(embeddings, positions).view(ids.shape[0], self.num_query_per_req, -1)
        previous = ids[:, 0].contiguous()
        for step in range(self.num_speculative_steps):
            corrected = self.model.hidden_correction(hidden[:, step + 1], self.target.embed_input_ids(previous))
            previous = self.sample_draft(
                corrected,
                self.anchors[: ids.shape[0]] + step,
                self.idx_mapping[: ids.shape[0]],
                self.temperature,
                self.seeds,
                self._step_cols[step],
                self.draft_logits,
                spec_step_idx=step,
            )
            result[:, step] = previous.masked_fill(~active, -1)

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        batch = input_batch.num_reqs
        result = self.draft_tokens[:batch]
        sync_vocab = self._requires_dp_vocab_sync()
        num_reqs = batch
        padded_batch = batch
        if sync_vocab:
            # The target agreement carries the largest REAL request count,
            # even for mixed prefill/decode batches. Its token count describes
            # the target and cannot be reused for the DFly query block.
            if dp_sync_state is not None and dp_sync_state.skip_drafts:
                return result.fill_(-1)
            padded_batch = self.query_capacity if dp_sync_state is None else dp_sync_state.num_reqs
            # Idle dummy batches can be larger than the real DP request bound.
            # They must join the same collectives without reading target data.
            if dummy_run or num_speculative_tokens == 0:
                num_reqs = 0
        count = padded_batch * self.num_query_per_req
        if padded_batch > self.query_capacity:
            raise ValueError("DFly query block exceeds max_num_batched_tokens")
        if padded_batch == 0 or (not sync_vocab and num_speculative_tokens == 0):
            return result.fill_(-1)
        if dummy_run:
            # Memory profiling precedes KV allocation; keep its no-cache path.
            if is_profile:
                positions = self.offsets.repeat(padded_batch)
                embeddings = self.target.embed_input_ids(positions)
                target_config = self.vllm_config.model_config
                if target_config.uses_mrope:
                    positions = positions.expand(target_config.mrope_num_dims, count)
                self.model(embeddings, positions)
            if is_profile or not sync_vocab:
                return result.fill_(-1)

        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, padded_batch)
        manager = self.cudagraph_manager
        if manager is not None and (not sync_vocab or dp_sync_state is not None):
            # Every vocab-TP participant must replay the same bucket, including
            # idle ranks. The target agreement provides their common bound.
            desc = manager.dispatch(padded_batch, count, self.num_query_per_req, 0)
        padded_batch = desc.num_tokens // self.num_query_per_req
        inputs = (
            DFlyProposeInputs(
                input_batch.query_start_loc,
                input_batch.positions,
                input_batch.idx_mapping,
                num_sampled,
                num_rejected,
                last_sampled,
                last_hidden_states,
                temperature,
                seeds,
            )
            if num_reqs
            else None
        )
        self._prepare_query(inputs, num_reqs, padded_batch)
        metadata = self._query_attention_state(desc, num_reqs, attn_metadata)
        if desc.cg_mode == CUDAGraphMode.FULL:
            cast(Any, manager).run_fullgraph(desc)
            logger.info_once("FULL ACLGraph replay is active for HYV4 Flash DFly draft (%d requests).", padded_batch)
        else:
            self._run_query_model(desc.num_tokens, metadata, desc.cg_mode)
        if sync_vocab and num_reqs == 0:
            # Dummy target batches may exceed the draft span. Clear their whole
            # result view as well as the inactive rows produced by the model.
            result.fill_(-1)
        return result
