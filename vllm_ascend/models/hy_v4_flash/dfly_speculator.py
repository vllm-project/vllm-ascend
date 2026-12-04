# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy
from typing import NamedTuple

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import get_draft_load_config, process_weights_after_loading
from vllm.model_executor.models.utils import WeightsMapper
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.worker.v2.utils import communicator_switch

from .dfly import CHECKPOINT_PREFIX, MODEL_PREFIX, FlashDFlyDraft

logger = init_logger_ascend(__name__)


PREPARE_BLOCK = 256
HIDDEN_BLOCK = 1024


@triton.jit(do_not_specialize=["num_reqs", "padded_batch"])
def _prepare_query_kernel(
    ids,
    positions,
    padding,
    starts,
    lengths,
    hidden_out,
    active_out,
    sources,
    anchors,
    mrope,
    target_starts,
    target_positions,
    mapping,
    sampled,
    rejected,
    previous,
    hidden_in,
    delta,
    num_reqs,
    padded_batch,
    WIDTH: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
    HIDDEN: tl.constexpr,
    HIDDEN_IN_STRIDE: tl.constexpr,
    HIDDEN_OUT_STRIDE: tl.constexpr,
    PREVIOUS_STRIDE: tl.constexpr,
    MROPE_DIMS: tl.constexpr,
    MROPE_STRIDE: tl.constexpr,
    MASK_ID: tl.constexpr,
    MAX_MODEL_LEN: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    real = req < num_reqs
    state = tl.load(mapping + req, real, 0).to(tl.int64)
    end = tl.load(target_starts + req + 1, real, 0)
    reject = tl.load(rejected + req, real, 0)
    source = tl.where(real, end - reject - 1, 0).to(tl.int64)
    anchor = tl.load(target_positions + source, real, -1).to(tl.int64) + 1
    count = tl.load(sampled + req, real, 0)
    active = real & (count > 0) & (anchor + WIDTH <= MAX_MODEL_LEN)
    bonus = tl.load(previous + state * PREVIOUS_STRIDE, active, 0)
    offsets = tl.arange(0, QUERY_BLOCK)
    valid = offsets < WIDTH
    slot = req * WIDTH + offsets
    query = tl.where(active, anchor + offsets, offsets)
    tl.store(ids + slot, tl.where(offsets == 0, bonus, MASK_ID), valid)
    tl.store(positions + slot, query, valid)
    tl.store(padding + slot, ~active, valid)
    tl.store(starts + req, req * WIDTH)
    if req == padded_batch - 1:
        tl.store(starts + padded_batch, padded_batch * WIDTH)
    tl.store(lengths + req, tl.where(active, anchor, 0) + WIDTH)
    tl.store(active_out + req, active)
    tl.store(sources + req, source)
    tl.store(anchors + req, anchor)
    if MROPE_DIMS:
        shift = tl.load(delta + state, real, 0).to(tl.int64)
        rope = tl.where(active, query + shift, 0)
        for dim in tl.static_range(MROPE_DIMS):
            tl.store(mrope + dim * MROPE_STRIDE + slot, rope, valid)
    for first in range(0, HIDDEN, HIDDEN_BLOCK):
        col = first + tl.arange(0, HIDDEN_BLOCK)
        value = tl.load(hidden_in + source * HIDDEN_IN_STRIDE + col, real & (col < HIDDEN), 0)
        tl.store(hidden_out + req * HIDDEN_OUT_STRIDE + col, value, col < HIDDEN)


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


def try_prepare_query(spec, inputs, num_reqs, padded_batch):
    """Use the fused integer/copy preparation when all layouts are supported."""
    if not HAS_TRITON or inputs is None or not num_reqs or spec.device.type != "npu":
        return False
    buffers = spec.input_buffers
    vectors = (
        inputs.query_start_loc,
        inputs.positions,
        inputs.idx_mapping,
        inputs.num_sampled,
        inputs.num_rejected,
        buffers.input_ids,
        buffers.positions,
        buffers.is_padding,
        buffers.query_start_loc,
        buffers.seq_lens,
        spec.active_requests,
        spec.source_rows,
        spec.anchors,
    )
    if any(t.ndim != 1 or not t.is_contiguous() or t.device != buffers.input_ids.device for t in vectors):
        return False
    hidden = inputs.last_hidden_states
    previous = inputs.last_sampled
    output = spec.target_hidden_states
    if (
        hidden.ndim != 2
        or output.ndim != 2
        or previous.ndim != 2
        or hidden.shape[1] != output.shape[1]
        or hidden.stride(1) != 1
        or output.stride(1) != 1
        or hidden.dtype != output.dtype
        or any(t.device != output.device for t in (hidden, previous))
    ):
        return False
    mrope = spec.mrope_positions
    delta = spec.model_state.rope_state.prefill_delta.gpu if mrope is not None else buffers.positions
    if mrope is not None and (
        mrope.ndim != 2
        or mrope.stride(1) != 1
        or delta.ndim != 1
        or not delta.is_contiguous()
        or delta.device != output.device
    ):
        return False
    width = spec.num_query_per_req
    _prepare_query_kernel[(padded_batch,)](
        buffers.input_ids,
        buffers.positions,
        buffers.is_padding,
        buffers.query_start_loc,
        buffers.seq_lens,
        output,
        spec.active_requests,
        spec.source_rows,
        spec.anchors,
        mrope if mrope is not None else buffers.positions,
        inputs.query_start_loc,
        inputs.positions,
        inputs.idx_mapping,
        inputs.num_sampled,
        inputs.num_rejected,
        previous,
        hidden,
        delta,
        num_reqs,
        padded_batch,
        width,
        triton.next_power_of_2(width),
        output.shape[1],
        hidden.stride(0),
        output.stride(0),
        previous.stride(0),
        mrope.shape[0] if mrope is not None else 0,
        mrope.stride(0) if mrope is not None else 0,
        spec.model.config.mask_token_id,
        spec.max_model_len,
        HIDDEN_BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return True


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


class DFlyProposeInputs(NamedTuple):
    """Target outputs used by the upstream HYV4 DFly preparation contract."""

    query_start_loc: torch.Tensor
    positions: torch.Tensor
    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor
    last_hidden_states: torch.Tensor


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


class FlashDFlySpeculator(DraftModelSpeculator):
    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self.num_query_per_req = self.num_speculative_steps + 1
        self.offsets = torch.arange(self.num_query_per_req, device=device)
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
        self.target = getattr(target_model, "language_model", target_model)
        target_layers = self.target.model.layers
        self.index_layers = tuple(target_layers[i].self_attn for i in draft.config.target_index_layer)
        self.kv_layers = tuple(target_layers[i].self_attn for i in draft.config.target_kv_layers)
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
        enable_dp_graph = self.vllm_config.additional_config.get("hy4flash_dfly_dp_graph", False)
        if not isinstance(enable_dp_graph, bool):
            raise ValueError("hy4flash_dfly_dp_graph must be a boolean")
        # DP replicas propose independently, including empty batches. Only a
        # local dense draft can replay without matching calls on other ranks.
        if self.dp_size > 1:
            if not enable_dp_graph:
                return
            if not self._dp_graph_is_local():
                logger.warning_once(
                    "HYV4 DFly DP ACLGraph requires TP1 with local Embedding, LMHead and draft projections; "
                    "keeping eager drafting for this parallel layout."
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
        self.cudagraph_manager = CudaGraphManager(
            self._draft_vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {width: max_reqs},
            decode_request_sizes=graph_batches,
        )
        # Keep target-derived hidden/topk storage independent of draft outputs.
        self.cudagraph_manager.pool = torch.npu.graph_pool_handle()
        if self.dp_size > 1:
            logger.info(
                "HYV4 DFly local DP ACLGraph enabled for %d replicas; capture request sizes: %s.",
                self.dp_size,
                graph_batches,
            )

    def _dp_graph_is_local(self):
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
        # Fine-grained Embedding/LMHead TP can communicate across the DP axis
        # even when the model's TP size is one. Inspect the loaded modules.
        embedding = self.target.model.embed_tokens
        if any(getattr(module, "tp_size", None) != 1 for module in (embedding, self.target.lm_head)):
            return False
        if getattr(embedding, "token_exchange_group", None) is not None:
            return False
        reduce_group = getattr(embedding, "output_reduce_group", None)
        if reduce_group is not None and reduce_group.world_size > 1:
            return False
        return all(getattr(module, "tp_size", 1) == 1 for module in self.model.modules())

    @torch.inference_mode()
    def capture(self):
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return

        def create_forward_fn(desc, warmup):
            batch = desc.num_tokens // self.num_query_per_req
            # Follow upstream HYV4 DFly: prepare an all-padding query and its
            # attention state OUTSIDE the graph. Only the query model is captured.
            self._prepare_query(None, 0, batch)
            metadata = self._query_attention_state(desc, 0, None)
            return lambda mode: self._run_query_model(desc.num_tokens, metadata, mode)

        with communicator_switch():
            manager.capture(create_forward_fn, progress_bar_desc="Capturing HYV4 DFly ACLGraphs")

    def _prepare_query(self, inputs, num_reqs, padded_batch):
        if self.device.type == "npu":
            if try_prepare_query(self, inputs, num_reqs, padded_batch):
                return
        self._prepare_query_reference(inputs, num_reqs, padded_batch)

    def _prepare_query_reference(self, inputs, num_reqs, padded_batch):
        """Prepare a greedy C8 draft block when fused preparation is unavailable."""
        width = self.num_query_per_req
        count = padded_batch * width
        ids = self.input_buffers.input_ids[:count].view(padded_batch, width)
        positions = self.input_buffers.positions[:count].view(padded_batch, width)
        ids.fill_(self.model.config.mask_token_id)
        ids[:, 0].zero_()
        positions.copy_(self.offsets)
        self.input_buffers.is_padding[:count].fill_(True)
        self.input_buffers.query_start_loc[: padded_batch + 1].copy_(
            torch.arange(padded_batch + 1, dtype=torch.int32, device=self.device) * width
        )
        self.input_buffers.seq_lens[:padded_batch].fill_(width)
        self.target_hidden_states[:padded_batch].zero_()
        self.active_requests[:padded_batch].zero_()
        self.source_rows[:padded_batch].zero_()
        self.anchors[:padded_batch].zero_()
        if self.mrope_positions is not None:
            self.mrope_positions[:, :count].zero_()
        if num_reqs == 0:
            return

        rows = (inputs.query_start_loc[1 : num_reqs + 1] - inputs.num_rejected[:num_reqs] - 1).long()
        anchors = inputs.positions[rows] + 1
        active = (inputs.num_sampled[:num_reqs] > 0) & (anchors + width <= self.max_model_len)
        mapping = inputs.idx_mapping[:num_reqs].long()
        previous = inputs.last_sampled[mapping, 0].masked_fill(~active, 0)
        query = torch.where(active[:, None], anchors[:, None] + self.offsets, self.offsets)
        ids[:num_reqs, 0].copy_(previous)
        positions[:num_reqs].copy_(query)
        self.input_buffers.is_padding[: num_reqs * width].copy_((~active[:, None]).expand(-1, width).flatten())
        self.input_buffers.seq_lens[:num_reqs].copy_(anchors.masked_fill(~active, 0) + width)
        self.target_hidden_states[:num_reqs].copy_(inputs.last_hidden_states[rows])
        self.active_requests[:num_reqs].copy_(active)
        self.source_rows[:num_reqs].copy_(rows)
        self.anchors[:num_reqs].copy_(anchors)
        if self.mrope_positions is not None:
            delta = self.model_state.rope_state.prefill_delta.gpu[mapping].long()
            rope = (query + delta[:, None]).masked_fill(~active[:, None], 0)
            self.mrope_positions[:, : num_reqs * width].copy_(rope.flatten())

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
            self.query_block_tables,
            self.query_indices,
            strict=True,
        ):
            current = target_metadata[source.layer_name].block_table if num_reqs else None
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
        """Shared model-only execution boundary, as in upstream DFly."""
        batch = count // self.num_query_per_req
        ids = self.input_buffers.input_ids[:count].view(batch, self.num_query_per_req)
        positions = (
            self.input_buffers.positions[:count] if self.mrope_positions is None else self.mrope_positions[:, :count]
        )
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
            previous = self.model.logits_processor(self.target.lm_head, corrected).argmax(dim=-1)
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
        count = batch * self.num_query_per_req
        if count > self.max_num_tokens or batch > self.query_capacity:
            raise ValueError("DFly query block exceeds max_num_batched_tokens")
        result = self.draft_tokens[:batch]
        if batch == 0 or num_speculative_tokens == 0:
            return result.fill_(-1)
        if dummy_run:
            # Memory profiling precedes KV allocation; keep its no-cache path.
            if is_profile:
                positions = self.offsets.repeat(batch)
                embeddings = self.target.embed_input_ids(positions)
                target_config = self.vllm_config.model_config
                if target_config.uses_mrope:
                    positions = positions.expand(target_config.mrope_num_dims, count)
                self.model(embeddings, positions)
            return result.fill_(-1)

        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)
        manager = self.cudagraph_manager
        if manager is not None:
            desc = manager.dispatch(batch, count, self.num_query_per_req, 0)
        assert desc.num_tokens % self.num_query_per_req == 0
        padded_batch = desc.num_tokens // self.num_query_per_req
        inputs = DFlyProposeInputs(
            input_batch.query_start_loc,
            input_batch.positions,
            input_batch.idx_mapping,
            num_sampled,
            num_rejected,
            last_sampled,
            last_hidden_states,
        )
        self._prepare_query(inputs, batch, padded_batch)
        metadata = self._query_attention_state(desc, batch, attn_metadata)
        if desc.cg_mode == CUDAGraphMode.FULL:
            manager.run_fullgraph(desc)
            logger.info_once("FULL ACLGraph replay is active for HYV4 Flash DFly draft (%d requests).", padded_batch)
        else:
            self._run_query_model(desc.num_tokens, metadata, desc.cg_mode)
        return result
