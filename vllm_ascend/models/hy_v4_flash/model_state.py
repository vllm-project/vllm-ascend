# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash model state."""

import ctypes
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import logger as graph_logger
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.hy_v4_flash.config import (
    uses_decode_fusions,
    uses_eager_prefill_fusions,
    uses_prefill_ops,
)
from vllm_ascend.ops.catlass.hy_v4_flash.sparse_catlass import validate_backend as validate_catlass_backend
from vllm_ascend.ops.cpu.hy4_engram_lookup import _lookup_library

# Engram operators are supplied by the target prerequisite PR #25711.
from vllm_ascend.ops.triton.hy_v4_flash import engram_kernels  # type: ignore[attr-defined]
from vllm_ascend.ops.triton.hy_v4_flash.native_inputs import prepare_prefill_positions, prepare_target_embeddings
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

from .engram import FlashModelState as TargetModelState

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


pack_engram_row_hashes = engram_kernels.pack_engram_row_hashes
scatter_engram_rows = engram_kernels.scatter_engram_rows


def _embedding_eligible(embedding, ids, output):
    """Metadata-only gate; no device data reads, reductions or uploads."""
    if type(embedding) is not AscendVocabParallelEmbedding:
        return False
    if type(embedding.quant_method) is not UnquantizedEmbeddingMethod:
        return False
    if embedding.tp_size != 1 or embedding.token_exchange_group is not None:
        return False
    reduce_group = getattr(embedding, "output_reduce_group", None)
    if reduce_group is not None and reduce_group.world_size != 1:
        return False
    weight = embedding.weight
    return (
        ids.ndim == 1
        and output.ndim == weight.ndim == 2
        and ids.dtype in (torch.int32, torch.int64)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.device.type == "npu"
        and ids.device == weight.device == output.device
        and output.shape[0] >= ids.numel()
        and output.shape[1] == weight.shape[1]
        and weight.shape[0] >= embedding.num_embeddings
        and ids.stride(0) > 0
        and min(weight.stride()) > 0
        and min(output.stride()) > 0
    )


def try_prepare_target_embeddings(state, scheduled_encoder_inputs, input_batch, req_states):
    """Return preallocated buffer view, or None without touching device state.

    Covers pure decode with no media work, no prompt embeddings, no pruning,
    no PCP/TP exchange, no quantized/LoRA/custom embedding implementation.
    Padding rows remain untouched, matching the original prepare_inputs_embeds.
    """
    if (
        scheduled_encoder_inputs
        or getattr(input_batch, "has_prefill", True)
        or input_batch.is_dummy
        or state.prompt_embeds_state is not None
        or getattr(state, "pcp_context", None) is not None
    ):
        return None
    core = getattr(state.model, "language_model", state.model).model
    if not getattr(core, "uses_dfly", False):
        return None
    embedding = core.embed_tokens
    if state.supports_mm_inputs:
        runner = state.encoder_runner
        if runner.is_realtime or state.mm_pruner is not None:
            return None
        output = runner.inputs_embeds
    else:
        output = state.inputs_embeds
    ids = input_batch.input_ids[: input_batch.num_tokens]
    if not _embedding_eligible(embedding, ids, output):
        return None
    # Match AscendModelState.prepare_inputs_embeds's host metadata update.
    setter = getattr(state.model, "set_embedding_num_tokens_padded", None)
    if setter is not None:
        setter(input_batch.num_tokens_after_padding)
    prepare_target_embeddings(ids, embedding.weight, output)
    return output[: input_batch.num_tokens_after_padding]


class FlashAclGraphManager(ModelAclGraphManager):
    graphs: dict[Any, Any]

    def capture(self, model, model_state, *args, **kwargs):
        super().capture(model, model_state, *args, **kwargs)
        self._short_graphs = {}
        if not uses_decode_fusions(self.vllm_config):
            return
        layers = [
            module
            for module in model.modules()
            if getattr(module, "indexer", None) is not None and hasattr(module, "_short_indexpool_capture")
        ]
        if not layers:
            return
        self._short_limits = {layer.layer_name: (layer.indexer.budget + 1) * layer.indexer.ratio for layer in layers}
        long_graphs = self.graphs
        self.graphs = {}
        try:
            for layer in layers:
                layer._short_indexpool_capture = True
            super().capture(model, model_state, *args, **kwargs)
            self._short_graphs = self.graphs
        finally:
            self.graphs = long_graphs
            for layer in layers:
                layer._short_indexpool_capture = False

    def _init_candidates(self):
        super()._init_candidates()
        decode_graphs = [
            desc for desc in self._capture_descs.get(CUDAGraphMode.FULL, ()) if desc.uniform_token_count is not None
        ]
        self._capture_descs.clear()
        self._candidates.clear()
        if decode_graphs:
            self._capture_descs[CUDAGraphMode.FULL] = decode_graphs

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        if uniform_token_count is not None:
            desc = super().dispatch(
                num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
            )
            if desc in self.graphs:
                return desc
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
            num_ubatches=num_ubatches,
        )

    def run_fullgraph(self, desc):
        short_graph = getattr(self, "_short_graphs", {}).get(desc)
        state = self.model_runner.model_state
        if short_graph is not None and self._can_replay_short_graph(state.attn_metadata):
            original = self.graphs[desc]
            self.graphs[desc] = short_graph
            try:
                output = super().run_fullgraph(desc)
            finally:
                self.graphs[desc] = original
        else:
            output = super().run_fullgraph(desc)
        graph_logger.info_once(
            "FULL ACLGraph replay is active for HYV4 Flash target (%d requests, %d query tokens).",
            desc.num_reqs,
            desc.num_tokens,
        )
        return output

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        if isinstance(graph, UpdatableGraph) and not graph.tasks and not graph.provider_sizes:
            return ModelCudaGraphManager.run_fullgraph(self, desc)
        return super()._updatable_graph_replay(desc, attn_metadata)

    def _can_replay_short_graph(self, metadata):
        if not isinstance(metadata, dict):
            return False
        # KV groups can supply different sequence lengths. Check every captured
        # sparse layer and reuse the maximum across layers sharing a group.
        maxima = {}
        for name, limit in self._short_limits.items():
            batch = metadata.get(name)
            if batch is None or not batch.seq_lens:
                return False
            key = id(batch)
            if key not in maxima:
                maxima[key] = max(batch.seq_lens)
            if maxima[key] > limit:
                return False
        return True


logger = init_logger_ascend(__name__)


NUM_LAYERS = 4
METADATA_FIELDS = 4


class _RowWorkspace:
    def __init__(self, hashes, rows, embeddings, capacity, signature):
        self.signature = signature
        self.capacity = capacity
        layers, _, heads = hashes.shape
        _, local_heads, dim = rows[0].shape
        self.hash_host = torch.empty(layers * capacity * heads, dtype=torch.int32, pin_memory=True)
        self.hash_device = torch.empty_like(self.hash_host, device=hashes.device)
        size = layers * capacity * local_heads * dim
        self.row_host = torch.empty(size, dtype=torch.bfloat16, pin_memory=True)
        self.row_device = torch.empty(size, dtype=torch.bfloat16, device=hashes.device)
        self.weights = tuple(e.embedding.weight for e in embeddings)
        self.pointers = (ctypes.c_void_p * layers)(*(w.data_ptr() for w in self.weights))
        self.metadata = (ctypes.c_int64 * (layers * METADATA_FIELDS))(
            *(value for e in embeddings for value in (e.head_start, e.head_end, e.vocab_start, e.vocab_end))
        )
        self.download = torch.npu.Event()
        self.consumed = torch.npu.Event()
        self.pending = False


def _lookup_engram_rows(fn, args):
    """CPU-only task: CDLL releases the GIL; pointers are owned by the ticket."""
    result = fn(*args)
    if result:
        raise RuntimeError(f"Engram native row lookup contract failed: {result}")


def try_prepare_engram_rows(state, hashes, rows, packed_hashes=None):
    """Prepare native CPU lookup rows through the model input hook."""
    embeddings = state._engram_embeddings
    if (
        len(rows) != NUM_LAYERS
        or len(embeddings) != NUM_LAYERS
        or hashes.ndim != 3
        or hashes.shape[0] != NUM_LAYERS
        or hashes.dtype != torch.int32
        or hashes.device.type != "npu"
    ):
        return False
    tokens, heads = hashes.shape[1:]
    shape = tuple(rows[0].shape)
    if len(shape) != 3 or shape[0] != tokens:
        return False
    for embedding, out in zip(embeddings, rows, strict=True):
        weight = embedding.embedding.weight
        if (
            tuple(out.shape) != shape
            or out.dtype != torch.float32
            or out.device != hashes.device
            or weight.device.type != "cpu"
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.ndim != 2
            or embedding.fp8
            or embedding.dim != shape[2]
            or weight.shape[1] != shape[2]
            or embedding.head_start < 0
            or embedding.head_end > heads
            or embedding.head_end - embedding.head_start != shape[1]
            or embedding.vocab_end <= embedding.vocab_start
            or weight.shape[0] < embedding.vocab_end - embedding.vocab_start
        ):
            return False
    if packed_hashes is not None and (
        packed_hashes.shape != hashes.shape
        or packed_hashes.dtype != hashes.dtype
        or packed_hashes.device != hashes.device
        or not packed_hashes.is_contiguous()
    ):
        raise ValueError("Invalid packed Engram hash staging view")
    library = _lookup_library()
    if library is None:
        return False
    fn = library[1]
    if tokens == 0:
        return True
    signature = (
        heads,
        shape[1:],
        hashes.device,
        tuple(
            (
                e.embedding.weight.data_ptr(),
                tuple(e.embedding.weight.shape),
                e.head_start,
                e.head_end,
                e.vocab_start,
                e.vocab_end,
                e.dim,
            )
            for e in embeddings
        ),
    )
    workspace = getattr(state, "_engram_row_workspace", None)
    if workspace is None or workspace.signature != signature or workspace.capacity < tokens:
        if workspace is not None and workspace.pending:
            workspace.consumed.synchronize()
        capacity = max(tokens, state._graph_hashes.shape[1])
        workspace = state._engram_row_workspace = _RowWorkspace(hashes, rows, embeddings, capacity, signature)
    if workspace.pending:
        # CPU pinned buffers cannot be overwritten while the previous H2D reads them.
        workspace.consumed.synchronize()
        workspace.pending = False
    stream = torch.npu.current_stream(hashes.device)
    count = hashes.numel()
    host_hashes = workspace.hash_host[:count].view(hashes.shape)
    source = packed_hashes
    if source is None:
        source = workspace.hash_device[:count].view(hashes.shape)
        pack_engram_row_hashes(hashes, source)
    host_hashes.copy_(source, non_blocking=True)
    workspace.download.record(stream)
    row_count = NUM_LAYERS * tokens * shape[1] * shape[2]
    host_rows = workspace.row_host[:row_count]
    args = (
        host_hashes.data_ptr(),
        workspace.pointers,
        workspace.metadata,
        host_rows.data_ptr(),
        NUM_LAYERS,
        tokens,
        heads,
        shape[1],
        shape[2],
    )
    workspace.download.synchronize()  # Synchronous fallback retains its original dependency.
    _lookup_engram_rows(fn, args)
    device_rows = workspace.row_device[:row_count].view(NUM_LAYERS, *shape)
    device_rows.copy_(host_rows.view(NUM_LAYERS, *shape), non_blocking=True)
    if not scatter_engram_rows(device_rows, rows):
        raise RuntimeError("Validated Engram row scatter unexpectedly declined")
    workspace.consumed.record(stream)
    workspace.pending = True
    graph_logger.info_once(
        "HYV4 Engram row preparation: pinned buffers, native CPU batch lookup and fused scatter enabled"
    )
    return True


class Hy4PrefillRopeState:
    """Preserve the upstream RoPE buffers and omit position writes for text requests."""

    def __init__(self, base):
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        self._base = base
        self.prefill_linear = UvaBackedTensor(base.max_num_reqs, dtype=torch.int32)
        self._linear_dirty = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features, position_delta=None):
        # The model state has already filtered out prompt_embeds passthrough features.
        linear = not mm_features and not position_delta
        self._set_linear(req_idx, linear)
        if not linear:
            self._base.init_prefill_positions(
                req_idx, model, prefill_token_ids, mm_features, position_delta=position_delta
            )
        else:
            self.prefill_delta.np[req_idx] = 0

    def apply_staged_writes(self):
        self._base.apply_staged_writes()
        if self._linear_dirty:
            self.prefill_linear.copy_to_uva()
            self._linear_dirty = False

    def _set_linear(self, req_idx, linear):
        if self.prefill_linear.np[req_idx] != linear:
            self.prefill_linear.np[req_idx] = linear
            self._linear_dirty = True

    def read_prefill_positions(self, req_idx, length):
        if self.prefill_linear.np[req_idx]:
            pos = torch.arange(length, dtype=self.prefill_positions.dtype, device=self.device)
            return pos.expand(self.num_dims, -1)
        return self._base.read_prefill_positions(req_idx, length)

    def update_prefill_positions(self, req_idx, positions, delta):
        self._base.update_prefill_positions(req_idx, positions, delta)
        self._set_linear(req_idx, False)

    def prepare_positions(self, idx_mapping, query_start_loc, prefill_lens, input_positions):
        prepare_prefill_positions(
            self.positions,
            self.prefill_positions.gpu,
            self.prefill_delta.gpu,
            self.prefill_linear.gpu,
            idx_mapping,
            query_start_loc,
            prefill_lens,
            input_positions,
            self.max_model_len,
        )


class FlashModelState(TargetModelState):
    rope_state: Any
    _prefill_vocab_embedding: Any
    _graph_hashes: Any
    aclgraph_manager_cls = FlashAclGraphManager

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if device.type == "npu" and uses_prefill_ops(vllm_config):
            validate_catlass_backend()
        self._reuse_eager_embeddings = (
            uses_prefill_ops(vllm_config)
            and vllm_config.model_config.enforce_eager
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        self._use_prefill_fusions = (
            self._reuse_eager_embeddings and device.type == "npu" and uses_eager_prefill_fusions(vllm_config)
        )
        if (
            self._use_prefill_fusions
            and self.rope_state is not None
            and self.rope_state.num_dims == 3
            and self.mm_pruner is None
        ):
            self.rope_state = Hy4PrefillRopeState(self.rope_state)
        self._prefill_vocab_embedding = None
        if self._use_prefill_fusions and self._flash_model.start_layer == 0 and not self.supports_mm_inputs:
            embedding = self._flash_model.embed_tokens
            if (
                self.prompt_embeds_state is None
                and self.mm_pruner is None
                and not self._flash_model.uses_dfly
                and getattr(embedding, "sharded_lookup", None) is not None
                and embedding.sharded_lookup.shard_parameters(embedding) is not None
            ):
                self._prefill_vocab_embedding = embedding
            first_layer = self._flash_model.layers[0]
            first_engram = 1 in (self._flash_model.config.engram_layer_ids or ())
            if self._prefill_vocab_embedding is not None and not first_layer.sequence_parallel and not first_engram:
                first_layer.hc_attn_layer.configure_prefill_broadcast(
                    embedding,
                    vllm_config.scheduler_config.max_num_batched_tokens,
                )
        self._defer_hc_head = (
            self._use_prefill_fusions
            and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            and vllm_config.lora_config is None
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and not vllm_config.parallel_config.enable_batch_sharded_sampling
            and not lmhead_tp_enable()
            and self._flash_model.engram_hash is not None
        )

    def _prepare_prefill_inputs(self, input_batch: "AscendInputBatch", req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        embedding = self._prefill_vocab_embedding
        if (
            embedding is not None
            and not self.supports_mm_inputs
            and not input_batch.is_dummy
            and not self.kvpp_is_dummy_run
            and self.num_new_sampled_tokens_per_step == 1
            and input_batch.num_reqs == input_batch.num_reqs_after_padding
            and input_batch.num_tokens == input_batch.num_tokens_after_padding
            and self.vllm_config.parallel_config.decode_context_parallel_size == 1
            and (input_batch.num_computed_prefill_tokens_np < input_batch.prefill_len_np).all()
            and (
                input_batch.num_computed_prefill_tokens_np + input_batch.num_scheduled_tokens
                <= input_batch.prefill_len_np
            ).all()
        ):
            # Reuse the embedding's standard rank-local lookup. This runs in
            # ModelState.prepare_inputs after the common token preparation.
            inputs["inputs_embeds"] = embedding(input_batch.input_ids)
            inputs["first_ihc_vocab"] = True
        worker = self.prompt_logprobs_worker
        if (
            self._defer_hc_head
            and not input_batch.is_dummy
            and not self.kvpp_is_dummy_run
            and input_batch.num_tokens == input_batch.num_tokens_after_padding
            and input_batch.logits_indices.numel() > 0
            and (
                input_batch.num_computed_prefill_tokens_np < req_states.prefill_len.np[input_batch.idx_mapping_np]
            ).all()
            and worker is not None
            and not worker.uses_prompt_logprobs[input_batch.idx_mapping_np].any()
            and not any(req_id in worker.token_id_scores for req_id in input_batch.req_ids)
        ):
            inputs["defer_hc_head"] = True
        return inputs

    def compute_sample_logits(self, hidden_states):
        if self._defer_hc_head and hidden_states.ndim == 3:
            hidden_states = self._flash_model.finish_hidden_states(hidden_states)
        return super().compute_sample_logits(hidden_states)

    def prepare_inputs_embeds(
        self, scheduled_encoder_inputs, input_batch: "AscendInputBatch", req_states
    ) -> torch.Tensor:
        if self._decode_optimizations:
            result = try_prepare_target_embeddings(self, scheduled_encoder_inputs, input_batch, req_states)
            if result is not None:
                return result
        num_tokens = input_batch.num_tokens
        if (
            not self._reuse_eager_embeddings
            or num_tokens != input_batch.num_tokens_after_padding
            or not self.supports_mm_inputs
            or self.prompt_embeds_state is not None
            or self.mm_pruner is not None
        ):
            return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

        set_padded_tokens = getattr(self.model, "set_embedding_num_tokens_padded", None)
        if set_padded_tokens is not None:
            set_padded_tokens(num_tokens)
        input_ids = input_batch.input_ids[:num_tokens]
        self.execute_mm_encoder(scheduled_encoder_inputs)
        mm_embeds, is_mm_embed = self.gather_mm_embeddings(input_batch)
        embeddings = self.model.embed_input_ids(
            input_ids,
            multimodal_embeddings=mm_embeds,
            is_multimodal=is_mm_embed,
        )
        buffer = self.encoder_runner.inputs_embeds

        # Eager Prefill consumes the newly produced embeddings immediately.
        return embeddings.to(device=buffer.device, dtype=buffer.dtype).contiguous()

    def prepare_inputs(self, input_batch, req_states):
        if self._reuse_eager_embeddings:
            return self._prepare_prefill_inputs(input_batch, req_states)
        return super().prepare_inputs(input_batch, req_states)

    def _prepare_engram_rows(self, hashes, rows, *, use_uva, packed_hashes=None):
        if not use_uva and self._decode_optimizations and try_prepare_engram_rows(self, hashes, rows, packed_hashes):
            return
        return super()._prepare_engram_rows(hashes, rows, use_uva=use_uva, packed_hashes=packed_hashes)
