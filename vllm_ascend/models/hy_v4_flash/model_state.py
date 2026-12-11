# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash model state."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import logger as graph_logger
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ascend_forward_context import enable_read_only_prefill_mc2_mask
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from .attention_metadata import flash_metadata_batch
from .attention_ops import uses_decode_fusions
from .config import uses_eager_prefill_fusions, uses_prefill_ops
from .engram_kernels import (
    gather_decode_int8_rows,
    gather_four_decode_int8_rows,
    pack_engram_row_hashes,
    scatter_engram_rows,
    try_gather_decode_engram_rows,
)
from .prefill import HY4PrefillInputs
from .rope import Hy4PrefillRopeState, has_prefill_rope_row, prefill_rope_position
from .sparse_catlass import validate_backend as validate_catlass_backend

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


MAX_FUSED_QUERY_LEN = 6


@triton.jit
def _fused_engram_hash_kernel(
    ids,
    starts,
    mapping,
    computed,
    all_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    rope_positions,
    rope_prefill,
    rope_delta,
    rope_linear,
    prefill_lens,
    packed_output,
    ALL_STRIDE: tl.constexpr,
    OUT_LAYER_STRIDE: tl.constexpr,
    OUT_TOKEN_STRIDE: tl.constexpr,
    OUT_HEAD_STRIDE: tl.constexpr,
    NREQ: tl.constexpr,
    NTOK: tl.constexpr,
    VOCAB: tl.constexpr,
    DEPTH: tl.constexpr,
    NHEAD: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    PAD_ID: tl.constexpr,
    PAD_TOKEN: tl.constexpr,
    VISUAL_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    WITH_ROPE: tl.constexpr,
    ROPE_BLOCK: tl.constexpr,
    ROPE_DIMS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    PREFILL_STRIDE: tl.constexpr,
    WITH_PACKED_OUTPUT: tl.constexpr,
):
    layer = tl.program_id(0)
    req = tl.program_id(1)
    if req == NREQ:
        # Disjoint stores from request programs; covers even an all-empty batch.
        end = tl.load(starts + NREQ)
        pad_lane = tl.arange(0, PAD_BLOCK)
        token = pad_lane // TOTAL_HEADS
        pad_head = pad_lane % TOTAL_HEADS
        tl.store(
            output + layer * OUT_LAYER_STRIDE + token * OUT_TOKEN_STRIDE + pad_head * OUT_HEAD_STRIDE,
            -1,
            (token >= end) & (token < NTOK),
        )
        if WITH_PACKED_OUTPUT:
            tl.store(
                packed_output + (layer * NTOK + token) * TOTAL_HEADS + pad_head, -1, (token >= end) & (token < NTOK)
            )
    else:
        first = tl.load(starts + req)
        stop = tl.load(starts + req + 1)
        state = tl.load(mapping + req)
        num_computed = tl.load(computed + state)
        lane = tl.arange(0, BLOCK)
        local = lane // TOTAL_HEADS
        head = lane % TOTAL_HEADS
        position = first + local
        live = (local < MAX_QUERY) & (position < stop) & (position < NTOK)
        if WITH_ROPE:
            if layer == 0:
                # Use contiguous token lanes, independent of the hash heads.
                rope_lane = tl.arange(0, ROPE_BLOCK)
                rope_index = first + rope_lane
                rope_live = (rope_lane < MAX_QUERY) & (rope_index < stop) & (rope_index < NTOK)
                prefill_len = tl.load(prefill_lens + state)
                delta = tl.load(rope_delta + state)
                orig_pos = num_computed + rope_lane
                use_rope_table = has_prefill_rope_row(rope_linear, state, num_computed < prefill_len)
                for dim in tl.static_range(ROPE_DIMS):
                    pos = prefill_rope_position(
                        rope_prefill + (state.to(tl.int64) * ROPE_DIMS + dim) * PREFILL_STRIDE,
                        orig_pos,
                        delta,
                        rope_live,
                        use_rope_table,
                    )
                    tl.store(rope_positions + dim * ROPE_STRIDE + rope_index, pos, rope_live)
        current = tl.load(ids + tl.maximum(position, 0), live, other=-1).to(tl.int64)
        invalid = (current < 0) | (current >= VOCAB) | (current == PAD_TOKEN)
        for visual in tl.static_range(len(VISUAL_IDS)):
            invalid = invalid | (current == VISUAL_IDS[visual])
        rolling = tl.full((BLOCK,), 0, tl.int64)
        blocked = tl.full((BLOCK,), False, tl.int1)
        for shift in tl.static_range(DEPTH + 1):
            preceding = local - shift
            in_current = preceding >= 0
            input_pos = tl.maximum(position - shift, 0)
            history_pos = num_computed + preceding
            safe_history_pos = tl.maximum(history_pos, 0)
            current_source = tl.load(ids + input_pos, live & in_current, other=-1)
            history_source = tl.load(
                all_ids + state * ALL_STRIDE + safe_history_pos,
                live & ~in_current & (history_pos >= 0),
                other=-1,
            )
            source = tl.where(in_current, current_source, history_source).to(tl.int64)
            blocked = blocked | (source < 0) | (source >= VOCAB)
            safe_source = tl.minimum(tl.maximum(source, 0), VOCAB - 1)
            mapped = tl.load(token_map + safe_source, live, other=0).to(tl.int64)
            mapped = tl.where(blocked, PAD_ID, mapped).to(tl.int64)
            factor = tl.load(multipliers + layer * (DEPTH + 1) + shift)
            rolling = rolling ^ (mapped * factor)
            if shift > 0:
                order_head = (shift - 1) * NHEAD + head % NHEAD
                prime = tl.load(primes + layer * TOTAL_HEADS + order_head)
                offset = tl.load(offsets + layer * TOTAL_HEADS + order_head)
                # Triton integer remainder is truncating. PyTorch '%' with a
                # positive prime is floor remainder, also for signed overflow.
                rem = rolling % prime
                rem = tl.where(rem < 0, rem + prime, rem)
                value = tl.where(invalid, -1, rem + offset).to(tl.int32)
                write = live & (head // NHEAD == shift - 1)
                tl.store(
                    output + layer * OUT_LAYER_STRIDE + position * OUT_TOKEN_STRIDE + head * OUT_HEAD_STRIDE,
                    value,
                    write,
                )
                if WITH_PACKED_OUTPUT:
                    tl.store(packed_output + (layer * NTOK + position) * TOTAL_HEADS + head, value, write)


def fused_engram_hashes(
    input_ids,
    query_start_loc,
    idx_mapping,
    num_computed_tokens,
    all_token_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    pad_token_id,
    visual_ids,
    output,
    *,
    num_reqs=None,
    max_query_len=MAX_FUSED_QUERY_LEN,
    rope_state=None,
    prefill_lens=None,
    packed_output=None,
):
    """Write integer-exact hashes including -1 padding in one kernel launch.

    All tensor inputs are NPU tensors. max_query_len is a host-side upper bound,
    not a device reduction; caller must ensure it covers the batch's query size.
    Output may be a noncontiguous slice of a larger capacity allocation.
    """
    nreq = idx_mapping.numel() if num_reqs is None else num_reqs
    layers, ntok, total_heads = output.shape
    depth = multipliers.shape[1] - 1
    if depth < 1 or primes.shape != (layers, depth, total_heads // depth):
        raise ValueError("Invalid Engram prime/head shape")
    if total_heads % depth or output.dtype != torch.int32:
        raise ValueError("Expected flattened int32 Engram heads")
    if query_start_loc.numel() < nreq + 1 or idx_mapping.numel() < nreq:
        raise ValueError("Insufficient request metadata")
    if max_query_len < 1 or token_map.numel() < 1:
        raise ValueError("Empty token map or invalid query bound")
    if not all(
        t.is_contiguous()
        for t in (input_ids, query_start_loc, idx_mapping, num_computed_tokens, token_map, multipliers, primes, offsets)
    ):
        raise ValueError("Engram metadata must be contiguous")
    if all_token_ids.stride(1) != 1:
        raise ValueError("Token histories need contiguous rows")
    if packed_output is not None and (
        packed_output.shape != output.shape
        or packed_output.dtype != output.dtype
        or packed_output.device != output.device
        or not packed_output.is_contiguous()
    ):
        raise ValueError("Packed hash destination must match shape/dtype/device and be contiguous")
    if layers == 0 or ntok == 0:
        return output
    linear = None
    if rope_state is not None:
        if prefill_lens is None or not prefill_lens.is_contiguous():
            raise ValueError("RoPE fusion needs contiguous device prefill lengths")
        positions = rope_state.positions
        prefill = rope_state.prefill_positions.gpu
        delta = rope_state.prefill_delta.gpu
        linear = getattr(rope_state, "prefill_linear", None)
        if positions.stride(1) != 1 or not prefill.is_contiguous() or not delta.is_contiguous():
            raise ValueError("Unsupported RoPE buffer strides")
        dims, pos_stride, prefill_stride = rope_state.num_dims, positions.stride(0), rope_state.max_model_len
    else:
        positions = prefill = delta = prefill_lens = input_ids
        dims, pos_stride, prefill_stride = 0, 0, 0
    _fused_engram_hash_kernel[(layers, nreq + 1)](
        input_ids,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        positions,
        prefill,
        delta,
        linear.gpu if linear is not None else None,
        prefill_lens,
        output if packed_output is None else packed_output,
        all_token_ids.stride(0),
        *output.stride(),
        nreq,
        ntok,
        token_map.numel(),
        depth,
        total_heads // depth,
        total_heads,
        max_query_len,
        pad_id,
        pad_token_id,
        tuple(visual_ids),
        triton.next_power_of_2(max_query_len * total_heads),
        triton.next_power_of_2(ntok * total_heads),
        rope_state is not None,
        triton.next_power_of_2(max_query_len),
        dims,
        pos_stride,
        prefill_stride,
        packed_output is not None,
    )
    return output


@triton.jit
def _target_embedding_prepare_kernel(
    ids,
    weight,
    output,
    ID_STRIDE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    OUTPUT_ROW: tl.constexpr,
    OUTPUT_COL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids + row * ID_STRIDE).to(tl.int64)
    token = tl.maximum(token, 0)
    values = tl.load(weight + token * WEIGHT_ROW + col * WEIGHT_COL, col < HIDDEN, other=0)
    tl.store(output + row * OUTPUT_ROW + col * OUTPUT_COL, values, col < HIDDEN)


def _supports_fused_query_lengths(input_batch):
    starts = input_batch.query_start_loc_np[: input_batch.num_reqs + 1]
    return all(0 <= int(end) - int(start) <= MAX_FUSED_QUERY_LEN for start, end in zip(starts, starts[1:]))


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
    if ids.numel():
        _target_embedding_prepare_kernel[(ids.numel(), triton.cdiv(output.shape[1], 256))](
            ids,
            embedding.weight,
            output,
            ids.stride(0),
            *embedding.weight.stride(),
            *output.stride(),
            output.shape[1],
            256,
        )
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
        self._short_limit = max(self._short_limits.values())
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

    def has_device_length_only_graph(self, desc):
        # Inspect the actual long capture, including operator fallback choices.
        # Any host-update task is conservatively unsupported, even if its
        # provider might not consume lengths. Unknown graph types also sync.
        graph = self.graphs.get(desc)
        return isinstance(graph, UpdatableGraph) and not graph.tasks and not graph.provider_sizes

    def run_fullgraph(self, desc):
        short_graph = getattr(self, "_short_graphs", {}).get(desc)
        state = self.model_runner.model_state
        if (
            short_graph is not None
            and not state._skip_decode_cpu_length_wait
            and self._can_replay_short_graph(state.attn_metadata)
        ):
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


@lru_cache(maxsize=1)
def _lookup_library():
    """Retain one library handle for this worker process; CDLL calls release the GIL."""
    try:
        library = ctypes.CDLL(str(Path(__file__).with_name("engram_row_lookup_cpu.so")))
        fn = library.hy4_engram_rows
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
            *([ctypes.c_int64] * 5),
        ]
        fn.restype = ctypes.c_int
        return library, fn
    except (OSError, AttributeError) as exc:
        graph_logger.warning_once("HYV4 row preparation native library unavailable; retaining original path: %s", exc)
        return None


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


def _lookup_engram_rows_after_download(download, fn, args):
    # Wait for this batch's D2H on the worker, while the caller builds CPU
    # metadata. The ticket retains pinned buffers until this task is joined.
    # All copies, kernels, and consumed-event recording stay on the caller.
    download.synchronize()
    _lookup_engram_rows(fn, args)


class _PendingEngramRows:
    def __init__(self, future, workspace, rows, row_count, shape):
        self.future = future
        self.workspace = workspace
        self.rows = rows
        self.row_count = row_count
        self.shape = shape

    def wait(self):
        self.future.result()

    def finish(self):
        self.wait()
        workspace = self.workspace
        host_rows = workspace.row_host[: self.row_count]
        device_rows = workspace.row_device[: self.row_count].view(NUM_LAYERS, *self.shape)
        device_rows.copy_(host_rows.view(NUM_LAYERS, *self.shape), non_blocking=True)
        if not scatter_engram_rows(device_rows, self.rows):
            raise RuntimeError("Validated Engram row scatter unexpectedly declined")
        workspace.consumed.record(torch.npu.current_stream(device_rows.device))
        workspace.pending = True


def try_prepare_engram_rows(state, hashes, rows, packed_hashes=None, *, executor=None):
    """Return False on fallback, True when complete, or a task to finish on the caller stream."""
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
    if executor is not None:
        future = executor.submit(_lookup_engram_rows_after_download, workspace.download, fn, args)
        return _PendingEngramRows(future, workspace, rows, row_count, shape)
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


class FlashModelState(AscendModelState):
    rope_state: Any
    _prefill_vocab_embedding: Any
    _graph_hashes: Any
    aclgraph_manager_cls = FlashAclGraphManager

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if device.type == "npu" and uses_prefill_ops(vllm_config):
            validate_catlass_backend()
        self._decode_optimizations = uses_decode_fusions(vllm_config) and device.type == "npu"
        self._graph_decode = False
        self._skip_decode_cpu_length_wait = False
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
        language_model = getattr(model, "language_model", model)
        self._flash_model = language_model.model
        self._prefill_vocab_embedding = None
        if self._use_prefill_fusions and self._flash_model.start_layer == 0:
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
        self._graph_hashes = None
        if model.token_lookback_depth and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs():
            engram = self._flash_model.engram_hash
            capacity = min(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.scheduler_config.max_num_seqs * vllm_config.uniform_decode_query_len,
            )
            self._graph_hashes = torch.full(
                (len(engram.layout.layer_ids), capacity, engram.offsets.shape[1]), -1, dtype=torch.int32, device=device
            )
            self._engram_embeddings = tuple(
                self._flash_model.layers[layer - 1].engram_layer.multi_head_embedding
                for layer in engram.layout.layer_ids
            )
            self._graph_rows = tuple(
                torch.zeros(
                    (capacity, embedding.head_end - embedding.head_start, embedding.dim),
                    dtype=torch.float32,
                    device=device,
                )
                for embedding in self._engram_embeddings
            )

    def create_prefill_batch_preparer(self, max_num_reqs, device, padding):
        if type(self) is FlashModelState and uses_eager_prefill_fusions(self.vllm_config):
            from .prefill import FlashPrefill

            enable_read_only_prefill_mc2_mask()
            return FlashPrefill(max_num_reqs, device, padding)
        return None

    def _prepare_prefill_inputs(self, input_batch: "AscendInputBatch", req_states):
        prefill = cast(HY4PrefillInputs, input_batch.prepared_prefill)
        rope_positions = prefill.rope_positions if prefill is not None else None
        if rope_positions is None:
            inputs = super().prepare_inputs(input_batch, req_states)
        else:
            inputs = {"positions": rope_positions}
            inputs.update(self.prepare_engram_inputs(input_batch, req_states))
        indices = prefill.vocab_indices if prefill is not None else None
        if indices is not None and not self.supports_mm_inputs:
            embedding = self._prefill_vocab_embedding
            inputs["inputs_embeds"] = embedding.sharded_lookup.embed_local_indices(embedding, indices)
            prefill.text_vocab_embeddings = True
        if prefill is not None and prefill.text_vocab_embeddings:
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

    def can_skip_decode_cpu_length_wait(self, batch, desc, manager):
        # Prompt lengths and completed-prefill state are exact scheduler data;
        # they do not depend on acceptance counts from the last target step.
        # Limit the first candidate to long prompts on the audited DFly path.
        if (
            not self._decode_optimizations
            or self.kvpp_is_dummy_run
            or not getattr(self._flash_model, "uses_dfly", False)
            or desc.cg_mode != CUDAGraphMode.FULL
            or batch.has_prefill
            or not batch.req_ids
            or not isinstance(manager, FlashAclGraphManager)
        ):
            return False
        short_limit = getattr(manager, "_short_limit", None)
        return (
            short_limit is not None
            and all(length > short_limit for length in batch.prefill_len_np)
            and all(done >= length for done, length in zip(batch.num_computed_prefill_tokens_np, batch.prefill_len_np))
            and manager.has_device_length_only_graph(desc)
        )

    def _prepare_attn_metadata(self, input_batch, cudagraph_mode, *args, **kwargs):
        self._skip_decode_cpu_length_wait = getattr(input_batch, "hy4_skip_cpu_length_wait", False)
        self._graph_decode = cudagraph_mode == CUDAGraphMode.FULL
        if (
            self._decode_optimizations
            and self._graph_decode
            and not getattr(input_batch, "has_prefill", True)
            and not kwargs.get("for_capture", False)
        ):
            with flash_metadata_batch():
                return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
        return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)

    def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs):
        req_states = getattr(input_batch, "hy4_engram_req_states", None)
        if req_states is None:
            return self._prepare_attn_metadata(input_batch, cudagraph_mode, *args, **kwargs)
        return self.prepare_attn_with_engram(input_batch, req_states, cudagraph_mode, *args, **kwargs)

    def prepare_attn_with_engram(self, input_batch, req_states, cudagraph_mode, *args, **kwargs):
        """Overlap native CPU lookup with metadata, then join on the caller stream."""
        self._graph_decode = cudagraph_mode == CUDAGraphMode.FULL
        parallel = self.vllm_config.parallel_config
        eligible = (
            self._can_fuse_rope_hash(input_batch)
            and not getattr(input_batch, "has_prefill", True)
            and not kwargs.get("for_capture", False)
            and not self._reuse_eager_embeddings
            and getattr(self._flash_model, "uses_dfly", False)
            and parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and self.prompt_embeds_state is None
            and self.mm_pruner is None
            and getattr(input_batch, "hy4_lookback_token_ids", None) is None
        )
        if not eligible:
            return self._prepare_attn_metadata(input_batch, cudagraph_mode, *args, **kwargs)
        if getattr(self, "_engram_pending_rows", None) is not None:
            raise RuntimeError("Previous Engram lookup was not joined")
        self._engram_defer_lookup = True
        try:
            prepared = self.prepare_engram_inputs(input_batch, req_states, rope_state=self.rope_state)
            metadata = self._prepare_attn_metadata(input_batch, cudagraph_mode, *args, **kwargs)
            pending = getattr(self, "_engram_pending_rows", None)
            if pending is not None:
                pending.finish()
                self._engram_pending_rows = None
                graph_logger.info_once("HY4 Engram native CPU lookup overlaps attention metadata; joined before replay")
            # A per-batch result avoids rehashing or reusing another batch's inputs.
            input_batch.hy4_prepared_engram_inputs = prepared
            return metadata
        finally:
            self._engram_defer_lookup = False
            pending = getattr(self, "_engram_pending_rows", None)
            try:
                if pending is not None:
                    pending.wait()
            finally:
                self._engram_pending_rows = None

    def prefill_vocab_parameters(self):
        embedding = self._prefill_vocab_embedding
        return None if embedding is None else embedding.sharded_lookup.shard_parameters(embedding)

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
        prefill = cast(HY4PrefillInputs, input_batch.prepared_prefill)
        indices = prefill.vocab_indices if prefill is not None else None
        needs_mm_token_mask = is_mm_embed is not None and getattr(self.model, "_has_oov_mm_tokens", False)
        if indices is not None and not mm_embeds and not needs_mm_token_mask:
            embedding = self._prefill_vocab_embedding
            embeddings = embedding.sharded_lookup.embed_local_indices(embedding, indices)
            prefill.text_vocab_embeddings = True
        else:
            embeddings = self.model.embed_input_ids(
                input_ids,
                multimodal_embeddings=mm_embeds,
                is_multimodal=is_mm_embed,
            )
        buffer = self.encoder_runner.inputs_embeds

        # Eager Prefill consumes the newly produced embeddings immediately.
        return embeddings.to(device=buffer.device, dtype=buffer.dtype).contiguous()

    def prepare_engram_dummy_inputs(self, num_reqs, num_tokens):
        if self._graph_hashes is None:
            return {}
        return {
            "prepared_engram": (
                self._graph_hashes[:, :num_tokens],
                tuple(rows[:num_tokens] for rows in self._graph_rows),
            )
        }

    def _can_fuse_rope_hash(self, input_batch):
        return (
            self._decode_optimizations
            and self._graph_decode
            and not input_batch.is_dummy
            and self._graph_hashes is not None
            and self.model.token_lookback_depth > 0
            and input_batch.num_tokens_after_padding > 0
            and self.rope_state is not None
            and (input_batch.prepared_prefill is None or input_batch.prepared_prefill.lookback_token_ids is None)
            # Original RopeState launches once for every mapping entry, while
            # hash uses num_reqs. Fall back if those scopes differ (padding).
            and input_batch.idx_mapping.ndim == 1
            and input_batch.idx_mapping.shape[0] == input_batch.num_reqs
            and _supports_fused_query_lengths(input_batch)
        )

    def prepare_inputs(self, input_batch, req_states):
        prepared = getattr(input_batch, "hy4_prepared_engram_inputs", None)
        if prepared is not None:
            del input_batch.hy4_prepared_engram_inputs
            prepared["positions"] = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
            return prepared
        if self._reuse_eager_embeddings:
            return self._prepare_prefill_inputs(input_batch, req_states)
        if not self._can_fuse_rope_hash(input_batch):
            return super().prepare_inputs(input_batch, req_states)
        # Parent prepare_inputs performs only RoPE preparation followed by the
        # Engram hook. Compute both here before either result is consumed.
        model_inputs = self.prepare_engram_inputs(input_batch, req_states, rope_state=self.rope_state)
        model_inputs["positions"] = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
        return model_inputs

    def prepare_engram_inputs(self, input_batch: "AscendInputBatch", req_states, *, rope_state=None):
        depth = self.model.token_lookback_depth
        if depth == 0:
            return {}
        prefill = input_batch.prepared_prefill
        history = prefill.lookback_token_ids if prefill is not None else None
        if history is not None:
            return {"lookback_token_ids": history}
        # Decide once for the whole batch. Only the CPU path needs a compact
        # second copy of the hashes for its device-to-host transfer.
        use_uva = (
            self._graph_decode
            and not input_batch.is_dummy
            and self._decode_optimizations
            and (
                all(embedding.has_decode_bf16_mapping for embedding in self._engram_embeddings)
                or all(getattr(embedding, "has_decode_int8_mapping", False) for embedding in self._engram_embeddings)
            )
        )
        if (
            self._graph_decode
            and not input_batch.is_dummy
            and self._decode_optimizations
            and (rope_state is not None or _supports_fused_query_lengths(input_batch))
        ):
            inputs = self.prepare_engram_dummy_inputs(
                input_batch.num_reqs_after_padding, input_batch.num_tokens_after_padding
            )
            hashes, rows = inputs["prepared_engram"]
            packed_hashes = None
            if (
                not use_uva
                and rows
                and all(
                    output.shape == rows[0].shape
                    and embedding.embedding.weight.device.type == "cpu"
                    and embedding.embedding.weight.dtype == torch.bfloat16
                    and not embedding.fp8
                    for embedding, output in zip(self._engram_embeddings, rows, strict=True)
                )
            ):
                # Keep graph-visible hash addresses/strides unchanged. The flat
                # staging allocation is reused, but its compact layer stride
                # follows this batch's NTOK, so .cpu() needs no Slice packing.
                storage = getattr(self, "_engram_packed_hash_storage", None)
                if storage is None:
                    storage = self._engram_packed_hash_storage = torch.empty(
                        self._graph_hashes.numel(), dtype=hashes.dtype, device=hashes.device
                    )
                packed_hashes = storage[: hashes.numel()].view(hashes.shape)
            state = self._flash_model.engram_hash
            if state.layout.lookup_table is None:
                raise ValueError("Missing checkpoint Engram token map")
            fused_engram_hashes(
                input_batch.input_ids,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                req_states.all_token_ids.gpu,
                state.token_map,
                state.multipliers,
                state.primes,
                state.offsets,
                state.pad_id,
                state.layout.pad_token_id,
                state.visual_token_ids,
                hashes,
                num_reqs=input_batch.num_reqs,
                rope_state=rope_state,
                prefill_lens=req_states.prefill_len.gpu,
                packed_output=packed_hashes,
            )
            self._prepare_engram_rows(hashes, rows, use_uva=use_uva, packed_hashes=packed_hashes)
            return inputs
        history = torch.empty((input_batch.num_reqs, depth), dtype=torch.int32, device=self.device)
        if input_batch.is_dummy:
            history.fill_(-1)
        elif input_batch.num_reqs:
            all_token_ids = req_states.all_token_ids.gpu
            _gather_lookback_kernel[(input_batch.num_reqs,)](
                history,
                input_batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                all_token_ids,
                all_token_ids.stride(0),
                input_batch.num_reqs,
                DEPTH=depth,
                BLOCK_DEPTH=triton.next_power_of_2(depth),
            )
        if self._graph_decode:
            num_tokens = input_batch.num_tokens_after_padding
            inputs = self.prepare_engram_dummy_inputs(input_batch.num_reqs_after_padding, num_tokens)
            hashes, rows = inputs["prepared_engram"]
            if input_batch.is_dummy:
                hashes.fill_(-1)
                for output in rows:
                    output.zero_()
            else:
                self._flash_model.engram_hash.prepare_batch_hashes(
                    input_batch.input_ids,
                    history,
                    input_batch.query_start_loc_np[: input_batch.num_reqs + 1],
                    hashes,
                    # Views of the executor's fixed _graph_hashes allocation;
                    # dynamic model-forward outputs must not enter this cache.
                    use_graph=True,
                )
                self._prepare_engram_rows(hashes, rows, use_uva=use_uva)
            return inputs
        return {"lookback_token_ids": history}

    def _prepare_engram_rows(self, hashes, rows, *, use_uva, packed_hashes=None):
        embeddings = self._engram_embeddings
        if use_uva and rows:
            if all(getattr(e, "has_decode_int8_mapping", False) for e in embeddings):
                if (
                    len(rows) == NUM_LAYERS
                    and hashes.stride(1) == hashes.shape[2]
                    and hashes.stride(2) == 1
                    and rows[0].shape[:2] == hashes.shape[1:]
                    and all(row.shape == rows[0].shape for row in rows)
                ):
                    gather_four_decode_int8_rows(
                        hashes,
                        tuple(e._host_weight_ptrs for e in embeddings),
                        tuple(e._host_scale_ptrs for e in embeddings),
                        rows,
                        tuple(e.vocab_end for e in embeddings),
                    )
                    logger.info_once("HYV4 Decode uses fused four-layer INT8 Engram UVA lookup")
                    return
                for idx, (embedding, out) in enumerate(zip(embeddings, rows, strict=True)):
                    gather_decode_int8_rows(
                        hashes[idx], embedding._host_weight_ptrs, embedding._host_scale_ptrs, out, embedding.vocab_end
                    )
                logger.info_once("HYV4 Decode uses read-only group-16 INT8 Engram UVA lookup")
                return
            if (
                len(embeddings) == NUM_LAYERS
                and all(
                    e.tp_size == 1 and e.head_start == e.vocab_start == 0 and e.head_end == hashes.shape[2]
                    for e in embeddings
                )
                and try_gather_decode_engram_rows(
                    hashes,
                    tuple(e._host_weight_ptrs for e in embeddings),
                    tuple(e.vocab_end for e in embeddings),
                    rows,
                )
            ):
                logger.info_once("HYV4 Decode uses fused four-layer read-only BF16 Engram UVA lookup")
                return
            for embedding, layer_hashes, output in zip(embeddings, hashes, rows, strict=True):
                embedding.prefetch_rows(layer_hashes, out=output)
            logger.info_once("HYV4 Decode uses mapped NPU BF16 Engram lookup")
            return
        if self._decode_optimizations:
            executor = None
            if getattr(self, "_engram_defer_lookup", False):
                executor = getattr(self, "_engram_lookup_executor", None)
                if executor is None:
                    executor = self._engram_lookup_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="hy4-engram-lookup"
                    )
            result = try_prepare_engram_rows(self, hashes, rows, packed_hashes, executor=executor)
            if result:
                if executor is not None and result is not True:
                    self._engram_pending_rows = result
                return
        if rows and all(
            output.shape == rows[0].shape
            and embedding.embedding.weight.device.type == "cpu"
            and embedding.embedding.weight.dtype == torch.bfloat16
            and not embedding.fp8
            for embedding, output in zip(embeddings, rows, strict=True)
        ):
            # Each layer keeps its existing shard and clamp rules. Transfer the
            # hashes and native BF16 rows together to avoid per-layer barriers.
            if packed_hashes is not None:
                if (
                    packed_hashes.shape != hashes.shape
                    or packed_hashes.dtype != hashes.dtype
                    or packed_hashes.device != hashes.device
                    or not packed_hashes.is_contiguous()
                ):
                    raise ValueError("Invalid packed Engram hash staging view")
                host_hashes = packed_hashes.cpu()
            else:
                host_hashes = hashes.cpu()
            host_rows = [
                embedding.gather_rows(layer_hashes)[0]
                for embedding, layer_hashes in zip(embeddings, host_hashes, strict=True)
            ]
            device_rows = torch.stack(host_rows).to(hashes.device)
            fused_rows = False
            if self._decode_optimizations:
                fused_rows = scatter_engram_rows(device_rows, rows)
            if not fused_rows:
                for output, layer_rows in zip(rows, device_rows, strict=True):
                    output.copy_(layer_rows)
            logger.info_once("HYV4 Decode batches CPU-offloaded BF16 Engram lookups")
            return

        for embedding, layer_hashes, output in zip(embeddings, hashes, rows, strict=True):
            output.copy_(embedding(layer_hashes))
