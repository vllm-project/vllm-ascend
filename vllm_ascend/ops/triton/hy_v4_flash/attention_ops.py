# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash attention ops."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, TypeGuard

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, dequantize_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash import cache, indexpool_ops
from vllm_ascend.ops.triton.hy_v4_flash.cache import PackedC8KV
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

if TYPE_CHECKING:
    from vllm_ascend.models.hy_v4_flash.attention_metadata import FlashAttentionMetadata


gather_c8_qk = cache.gather_c8_qk
gather_c8_rows = cache.gather_c8_rows
write_c8_rows = cache.write_c8_rows
copy_pool_keys = indexpool_ops.copy_pool_keys
encode_indexpool_fp8 = indexpool_ops.encode_indexpool_fp8

ACL_FORMAT_ND = 2
BF16_QUERY_PROJECTION_LAYER = 1
QUERY_CHUNK = 16
C8_PREFILL_MAX_HEADS = 16
TRANSPOSE_BMM_MAX_TOKENS = 65536
# Larger gathers benefit from the bulk CANN copy/cast path.
MAX_FUSED_C8_READ_ROWS = 4096
# The bulk CANN writer has lower latency for large sparse prefill batches.
MAX_FUSED_C8_WRITE_TOKENS = 4096
# 512 captured decode tokens with 16 index heads fit in this bound.
MAX_FUSED_INDEXPOOL_ROWS = 8192
# Equal-width CANN shapes verified on 950DT at TP8.
BATCH_VERIFY_MAX_QUERIES = 6
BATCH_VERIFY_SWA_SHAPE = (8, 512)
BATCH_VERIFY_SPARSE_SHAPE = (4, 2048)
# Queries, index heads, compression ratio, and complete groups recalled.
PAGED_POOL_DECODE_SHAPE = (6, 16, 4, 511)
# Store three int64 MRoPE coordinates in the BF16 sidecar by bit reinterpretation.
POSITION_LANES = 3 * torch.int64.itemsize // torch.bfloat16.itemsize


def c8_sparse_attention(query, kv, indices, sink, scale, **layout):
    """Run CANN sparse MLA with one packed C8 tensor as both key and value."""
    from cann_ops_transformer import kv_quant_sparse_flash_attention

    context, _, _ = kv_quant_sparse_flash_attention(
        query,
        kv,
        kv,
        indices,
        scale,
        2,
        2,
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        sinks=sink,
        **layout,
    )
    return context


def attend_compact_c8(query, packed, selected, sink, scale, *, fuse_metadata=False, prepared_metadata=None):
    """Treat each verification slot as one independent sparse-attention batch."""
    queries, heads, _ = query.shape
    width = selected.shape[-1]
    if prepared_metadata is not None:
        lengths, used_lengths, indices = prepared_metadata
    elif fuse_metadata:
        lengths, used_lengths, indices = compact_c8_metadata(selected)
    else:
        lengths = (selected >= 0).sum(dim=-1, dtype=torch.int32)
        used_lengths = lengths.clamp_min(1)
        indices = torch.arange(width, device=query.device, dtype=torch.int32)
        indices = indices.view(1, 1, 1, width).expand(queries, 1, 1, width).contiguous()
    # Valid candidates precede padding in both the sorted sparse history and
    # current partial group. Explicit lengths exclude padded tail positions.
    kv = packed.view(queries, width, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    context = c8_sparse_attention(
        query.view(queries, 1, heads, 576),
        kv,
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=used_lengths,
        layout_query="BSND",
        layout_kv="BSND",
    )
    return context[:, 0].masked_fill(lengths[:, None, None] == 0, 0)


def _head_bmm(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # [tokens, heads, in] x [heads, in, out] -> [tokens, heads, out].
    if (
        tokens.device.type == "npu"
        and tokens.dtype == weight.dtype == torch.bfloat16
        and 0 < tokens.shape[0] < TRANSPOSE_BMM_MAX_TOKENS
        and hasattr(torch_npu, "npu_transpose_batchmatmul")
    ):
        return torch_npu.npu_transpose_batchmatmul(tokens, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
    return torch.bmm(tokens.transpose(0, 1).contiguous(), weight).transpose(0, 1)


_LOGIT_TILE = 512


@triton.jit(do_not_specialize=["rows", "width", "candidate_row_stride"])
def _build_mla_logits(
    scores,
    candidates,
    sink,
    logits,
    rows,
    width,
    candidate_row_stride,
    CANDIDATE_COL_STRIDE: tl.constexpr,
    SINK_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
    SHORT_ROW: tl.constexpr,
):
    start = tl.program_id(0) * TILE
    offsets = start + tl.arange(0, TILE)
    row_width = width + 1
    if SHORT_ROW:
        row = offsets // row_width
        column = offsets % row_width
    else:
        # A tile spans at most two rows. Divide once per program.
        column = start % row_width + tl.arange(0, TILE)
        crosses_row = column >= row_width
        row = start // row_width + crosses_row.to(tl.int32)
        column = tl.where(crosses_row, column - row_width, column)
    live = row < rows
    is_sink = column == width
    is_candidate = live & ~is_sink

    candidate_offset = row // HEADS * candidate_row_stride + column * CANDIDATE_COL_STRIDE
    candidate = tl.load(candidates + candidate_offset, is_candidate, -1)
    score = tl.load(scores + offsets - row, is_candidate, 0.0)
    sink_score = tl.load(sink + row % HEADS * SINK_STRIDE, live & is_sink, 0.0)

    logit = tl.where(candidate >= 0, score * SCALE, float("-inf"))
    tl.store(logits + offsets, tl.where(is_sink, sink_score, logit), live)


def build_mla_logits(scores, candidates, sink, scale):
    """Build contiguous FP32 logits with the learned sink in the final column."""
    queries, heads, width = scores.shape
    logits = torch.empty((queries, heads, width + 1), dtype=torch.float32, device=scores.device)
    _build_mla_logits[(triton.cdiv(logits.numel(), _LOGIT_TILE),)](
        scores,
        candidates,
        sink,
        logits,
        queries * heads,
        width,
        *candidates.stride(),
        sink.stride(0),
        heads,
        scale,
        _LOGIT_TILE,
        width + 1 < _LOGIT_TILE,
        num_warps=1,
        multibuffer=False,
    )
    return logits


_MX_GROUP_SIZE = 32
_MX_SCALE_PAIR = 2
_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
_E4M3_MAX_EXPONENT = 8


@triton.jit(do_not_specialize=["num_groups"])
def _gate_dynamic_mx_quant(
    value,
    gate_logits,
    quantized,
    scales,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    GROUPS_PER_PROGRAM: tl.constexpr,
    E4M3_MAX: tl.constexpr,
    E4M3_MAX_EXPONENT: tl.constexpr,
):
    group = tl.program_id(0) * GROUPS_PER_PROGRAM + tl.arange(0, GROUPS_PER_PROGRAM)
    valid = group < num_groups
    offset = group[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    value_f32 = tl.load(value + offset, valid[:, None], 0).to(tl.float32)
    logits = tl.load(gate_logits + offset, valid[:, None], 0).to(tl.float32)
    # Preserve the two BF16 outputs of the unfused sigmoid and multiplication.
    gate = (1.0 / (1.0 + tl.exp(-logits))).to(tl.bfloat16)
    product = (value_f32 * gate.to(tl.float32)).to(tl.bfloat16)

    bits = product.to(tl.int16, bitcast=True).to(tl.int32)
    exponent = (bits & 0x7F80) >> 7
    group_exponent = tl.max(exponent, axis=1)
    nonfinite = group_exponent == 255
    scale = tl.maximum(group_exponent - E4M3_MAX_EXPONENT, 0)
    reciprocal = ((254 - scale) << 23).to(tl.float32, bitcast=True)
    scaled = product.to(tl.float32) * reciprocal[:, None]
    clipped = tl.minimum(tl.maximum(scaled, -E4M3_MAX), E4M3_MAX)
    fp8 = tl.cast(clipped, tl.float8e4nv, fp_downcast_rounding="rtne")
    # CANN preserves signed zero for tiny groups, and emits all-zero payload
    # with an E8M0 NaN scale when a group contains any nonfinite value.
    signed_zero = (bits >> 8) & 0x80
    codes = tl.where(scale[:, None] == 0, signed_zero, fp8.to(tl.uint8, bitcast=True))
    tl.store(quantized + offset, tl.where(nonfinite[:, None], 0, codes), valid[:, None])
    tl.store(scales + group, tl.where(nonfinite, 255, scale), valid)


def gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return OCP MXFP8 activation bytes for contiguous BF16 attention outputs."""
    rows, width = value.shape
    num_groups = rows * width // _MX_GROUP_SIZE
    groups_per_program = 16 if num_groups <= 512 else 32
    quantized = torch.empty_like(value, dtype=torch.uint8)
    scales = torch.empty(
        (rows, width // (_MX_GROUP_SIZE * _MX_SCALE_PAIR), _MX_SCALE_PAIR), dtype=torch.uint8, device=value.device
    )
    _gate_dynamic_mx_quant[(triton.cdiv(num_groups, groups_per_program),)](
        value,
        gate_logits,
        quantized,
        scales,
        num_groups,
        _MX_GROUP_SIZE,
        groups_per_program,
        _E4M3_MAX,
        _E4M3_MAX_EXPONENT,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return quantized.view(torch.float8_e4m3fn), scales


_POOL_RATIO = 4
_POOL_BUDGET = 511
_CANDIDATES = (_POOL_BUDGET + 1) * _POOL_RATIO
_EXPAND_TILE = 512


@triton.jit(do_not_specialize=["rows"])
def _expand_decode_candidates(
    groups,
    visible,
    output,
    rows,
    TILE: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    CANDIDATES: tl.constexpr,
):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = index // CANDIDATES
    column = index % CANDIDATES
    group = column // RATIO
    lane = column % RATIO
    live = row < rows
    position = tl.load(visible + row, live, other=-1).to(tl.int64)
    cutoff = position >> 2
    selected = tl.load(groups + row * BUDGET + group, live & (group < BUDGET), other=-1).to(tl.int64)
    history = tl.where((selected >= 0) & (selected < cutoff), selected * RATIO + lane, -1)
    tail = cutoff * RATIO + lane
    candidate = tl.where(group < BUDGET, history, tl.where(tail <= position, tail, -1))
    tl.store(output + index, candidate, live)


def expand_decode_candidates(groups, visible):
    """Keep the sorted LI order and return the original INT64 candidate contract."""
    rows = groups.shape[0]
    output = torch.empty((rows, _CANDIDATES), dtype=torch.int64, device=groups.device)
    if rows:
        _expand_decode_candidates[(triton.cdiv(rows * _CANDIDATES, _EXPAND_TILE),)](
            groups.contiguous(),
            visible.contiguous(),
            output,
            rows,
            _EXPAND_TILE,
            _POOL_RATIO,
            _POOL_BUDGET,
            _CANDIDATES,
        )
    return output


def is_prefill_batch(batch: FlashAttentionMetadata | None) -> TypeGuard[FlashAttentionMetadata]:
    """Pure prefill requires a known flag for every request in this batch."""
    return batch is not None and bool(batch.prefill_reqs) and all(batch.prefill_reqs)


def is_decode_batch(batch: FlashAttentionMetadata | None) -> TypeGuard[FlashAttentionMetadata]:
    return batch is not None and bool(batch.prefill_reqs) and not any(batch.prefill_reqs)


def native_rms_norm(value, norm):
    """Retain nn.RMSNorm's FP32 arithmetic and final output cast."""
    if value.device.type != "npu" or not is_950():
        return norm(value)
    dtype = value.dtype
    # torch.rms_norm uses the accumulation dtype for its implicit epsilon.
    # BF16/FP16 inputs accumulate in FP32 in this PyTorch runtime.
    eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
    gamma = getattr(norm, "_hy4_decode_fp32_weight", None)
    if gamma is None:
        gamma = norm.weight.detach().float()
        norm._hy4_decode_fp32_weight = gamma
    return torch_npu.npu_rms_norm(value, gamma, eps)[0].to(dtype)


def _fia_kv_inputs(query, selected, kv):
    """Adapt legacy and stable-packed C8 layouts to the original FIA ABI."""
    from vllm_ascend.ops.triton.hy_v4_flash.cache import compact_kv_rows

    if isinstance(kv, PackedC8KV):
        keys = kv.values.to(query.dtype)
        return (
            keys[..., :512].unsqueeze(2).contiguous(),
            keys[..., 512:].unsqueeze(2).contiguous(),
        )
    if isinstance(kv, tuple):
        nope, rope, _ = kv
        nope, rope = nope.to(query.dtype), rope.to(query.dtype)
    else:
        keys = kv.to(query.dtype).unsqueeze(2)
        nope = keys[..., :512].contiguous()
        rope = keys[..., 512:].contiguous()
    return compact_kv_rows(selected, nope, rope)


def native_mla_context(
    query, selected, kv, sink, scale, *, length_provider=None, metadata=None, scores=None, query_fp32=None
):
    """Run CANN FIA; retain fused sink correction and updatable graph tasks."""
    if query.device.type != "npu":
        return _reference_mla_context(
            query,
            selected,
            kv,
            sink,
            scale,
            length_provider=length_provider,
            metadata=metadata,
            scores=scores,
            query_fp32=query_fp32,
        )
    nope, rope = _fia_kv_inputs(query, selected, kv)
    kwargs = dict(
        query=query[..., :512].unsqueeze(1).contiguous(),
        key=nope,
        value=nope,
        query_rope=query[..., 512:].unsqueeze(1).contiguous(),
        key_rope=rope,
        num_query_heads=query.shape[1],
        num_key_value_heads=1,
        input_layout="BSND",
        sparse_mode=0,
        actual_seq_qlen=[1] * query.shape[0],
        softmax_scale=scale,
        return_softmax_lse=True,
    )
    kwargs.update(length_provider.resolve(metadata))
    if query.device.type == "npu" and torch.npu.is_current_stream_capturing():
        from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task

        workspace_kwargs = {**kwargs, "actual_seq_kvlen": [selected.shape[1]] * query.shape[0]}
        # Sequential FIA calls on one stream can reuse scratch storage. The
        # provider is call-specific metadata, not a workspace shape identity.
        workspace_key = (
            "hy4.mla.fia.workspace",
            tuple(kwargs["query"].shape),
            tuple(nope.shape),
            tuple(rope.shape),
            query.dtype,
            torch.npu.current_stream().npu_stream,
        )
        workspace = get_capture_resource(
            workspace_key,
            lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(**workspace_kwargs),
        )
        output = torch.empty((query.shape[0], 1, query.shape[1], 512), dtype=query.dtype, device=query.device)
        lse = torch.empty((query.shape[0], query.shape[1], 1, 1), dtype=torch.float32, device=query.device)
        register_task(
            torch_npu.npu_fused_infer_attention_score_v2.out,
            {**kwargs, "workspace": workspace, "out": [output, lse]},
            length_provider,
        )
    else:
        output, lse = torch_npu.npu_fused_infer_attention_score_v2(**kwargs)
    return fused_sink_context(output.squeeze(1), lse, sink, selected)


def _reference_mla_context(
    query, selected, kv, sink, scale, *, length_provider, metadata, scores=None, query_fp32=None
):
    """CPU reference only; the NPU runtime uses CANN FIA."""

    invalid_mask = None
    if isinstance(kv, PackedC8KV):
        values, invalid_mask = kv
        if scores is not None:
            order = torch.argsort((selected < 0).to(torch.int32), dim=-1, stable=True)
            scores = scores.gather(-1, order[:, None].expand(-1, scores.shape[1], -1))
    elif isinstance(kv, tuple):
        nope, rope, mask = kv
        values = torch.cat((nope[:, :, 0].float(), rope[:, :, 0].float()), dim=-1)
        invalid_mask = mask
    else:
        values = kv.float()
    attention_query = query if query_fp32 is None else query_fp32
    # CPU execution is for reference tests; no CANN/Triton launch is possible.
    if scores is None:
        scores = torch.bmm(attention_query.float(), values.transpose(1, 2))
    invalid = selected < 0 if invalid_mask is None else invalid_mask.reshape_as(selected)
    logits = (scores * scale).masked_fill(invalid[:, None], -torch.inf)
    logits = torch.cat((logits, sink[None, :, None].expand(query.shape[0], -1, 1)), -1)
    probabilities = logits.softmax(-1)[..., :-1]
    return torch.bmm(probabilities, values[..., :512]).to(query.dtype)


def native_indexpool_rope(nope, even, odd, cos, sin, dtype, *, fuse_layout=True):
    """Map HY4's even/odd input to CANN half layout and retain its output order."""
    layout = None
    if fuse_layout:
        from vllm_ascend.ops.triton.hy_v4_flash.rope import pack_rope_inputs

        layout = pack_rope_inputs(even, odd, cos, sin)
    if layout is None:
        packed = torch.cat((even, odd), -1)
        rows = packed.shape[0]
        width = packed.shape[-1]
        packed_cos = torch.cat((cos, cos), -1).reshape(rows, 1, 1, width)
        packed_sin = torch.cat((sin, sin), -1).reshape(rows, 1, 1, width)
    else:
        packed, packed_cos, packed_sin = layout
        rows, width = packed.shape[0], packed.shape[-1]
    heads = packed.shape[1] if packed.ndim == 3 else 1
    rotated = torch_npu.npu_rotary_mul(
        packed.reshape(rows, 1, heads, width),
        packed_cos,
        packed_sin,
        rotary_mode="half",
    ).reshape_as(packed)
    if fuse_layout and torch.npu.is_current_stream_capturing():
        from vllm_ascend.ops.triton.hy_v4_flash.rope import pack_indexpool_rope_output

        return pack_indexpool_rope_output(nope, rotated)
    return torch.cat((nope, rotated.to(dtype)), -1)


def prepare_indexpool_selection(visible, query_rows, pool_rows):
    """Prepare layer-independent selection metadata once per request/forward."""
    import cann_ops_transformer  # noqa: F401 - registers the CANN 9.3 operators

    ratio, budget = _SELECTION_RATIO, _SELECTION_BUDGET
    used, residual, cutoff, offsets = _indexpool_selection_geometry(visible)
    metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        16,
        1,
        128,
        budget,
        seqused_k=used,
        cmp_residual_k=residual,
        batch_size=1,
        max_seqlen_q=query_rows,
        max_seqlen_k=pool_rows,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return used, residual, metadata, cutoff, offsets


def native_indexpool_select(query, weights, pool, visible, selection_state=None, *, fuse_postprocess=False):
    """Score layer-specific keys using the shared selection geometry."""
    ratio, budget = 4, 511
    if selection_state is None:
        selection_state = prepare_indexpool_selection(visible, query.shape[0], pool.shape[0])
    used, residual, metadata, cutoff, offsets = selection_state
    groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query.to(torch.bfloat16).unsqueeze(0),
        pool.to(torch.bfloat16).view(1, -1, 1, 128),
        weights.unsqueeze(0),
        budget,
        seqused_k=used,
        cmp_residual_k=residual,
        metadata=metadata,
        max_seqlen_q=query.shape[0],
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=ratio,
        return_value=0,
    )
    groups = groups.reshape(query.shape[0], budget)
    if fuse_postprocess:
        # Expansion casts each selected group to INT64 before arithmetic.
        # Keep the smaller native integer tensor through the value-only sort.
        return expand_decode_candidates(groups.sort(-1).values, visible)
    groups = groups.long().sort(-1).values
    history = (
        (groups[..., None] * ratio + offsets)
        .masked_fill(((groups < 0) | (groups >= cutoff[:, None]))[..., None], -1)
        .flatten(1)
    )
    tail = cutoff[:, None] * ratio + offsets
    return torch.cat((history, tail.masked_fill(tail > visible[:, None], -1)), -1)


def reuse_prefill_metadata(device, key, create):
    if device.type != "npu" or not is_forward_context_available():
        return create()
    context = get_forward_context()
    if context.cudagraph_runtime_mode is not CUDAGraphMode.NONE:
        return create()
    stream = torch.npu.current_stream(device).npu_stream
    cache = context.additional_kwargs.setdefault("hy4_prefill_metadata", {})
    key = (device, stream, *key)
    if key not in cache:
        cache[key] = create()
    return cache[key]


def logical_positions(first, end, device):
    return reuse_prefill_metadata(
        device, ("logical_positions", first, end), lambda: torch.arange(first, end, device=device)
    )


def window_candidates(positions, window):
    offsets = torch.arange(1 - window, 1, device=positions.device)
    return (positions[:, None] + offsets).clamp_min(-1)


def mla_attention_probs(query, latent, candidates, sink, scale):
    # The sink contributes a logit and a zero-valued vector.
    scores = torch.bmm(query.float(), latent.float().transpose(1, 2)) * scale
    scores.masked_fill_(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(query.shape[0], -1, -1)
    probs = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    return probs


def _make_window_candidates(first, queries, width, device):
    starts = torch.arange(first, first + queries, dtype=torch.int32, device=device)
    offsets = torch.arange(width, dtype=torch.int32, device=device)
    return starts[:, None] + offsets


def window_indices(first, queries, width, device):
    return reuse_prefill_metadata(
        device,
        ("c8_window_indices", first, queries, width),
        lambda: _make_window_candidates(first, queries, width, device),
    )


def _make_sparse_lengths(num_pages, queries, length, device):
    table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    query_ends = torch.full((1,), queries, dtype=torch.int32, device=device)
    kv_lengths = torch.full((1,), length, dtype=torch.int32, device=device)
    return table, query_ends, kv_lengths


def sparse_lengths(num_pages, queries, length, device):
    return reuse_prefill_metadata(
        device,
        ("c8_sparse_lengths", num_pages, queries, length),
        lambda: _make_sparse_lengths(num_pages, queries, length, device),
    )


HEADS_PER_PROGRAM = 8


@triton.jit
def _sink_context_kernel(
    context,
    lse,
    sink,
    selected,
    output,
    heads: tl.constexpr,
    width: tl.constexpr,
    candidates: tl.constexpr,
    candidate_block: tl.constexpr,
    head_block: tl.constexpr,
    value_block: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1) * head_block + tl.arange(0, head_block)
    col = tl.arange(0, value_block)
    valid_head = head < heads
    index = tl.arange(0, candidate_block)
    position = tl.load(selected + row * candidates + index, index < candidates, -1)
    valid_row = tl.sum((position >= 0).to(tl.int32), 0) > 0
    normalization = tl.load(lse + row * heads + head, valid_head, 0).to(tl.float32)
    bias = tl.load(sink + head, valid_head, 0).to(tl.float32)
    ratio = tl.sigmoid(normalization - bias)
    offset = (row * heads + head[:, None]) * width + col[None, :]
    live = valid_head[:, None] & (col[None, :] < width)
    value = tl.load(context + offset, live, 0).to(tl.float32)
    corrected = tl.where(valid_row, value * ratio[:, None], 0.0)
    tl.store(output + offset, corrected, live)


def fused_sink_context(context, lse, sink, selected):
    rows, heads, width = context.shape
    output = torch.empty(context.shape, device=context.device, dtype=context.dtype)
    _sink_context_kernel[(rows, triton.cdiv(heads, HEADS_PER_PROGRAM))](
        context.contiguous(),
        lse.reshape(rows, heads).contiguous(),
        sink.contiguous(),
        selected.contiguous(),
        output,
        heads,
        width,
        selected.shape[-1],
        triton.next_power_of_2(selected.shape[-1]),
        HEADS_PER_PROGRAM,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _split_rope_projection(
    projection, main, rotary, rows, program, MAIN: tl.constexpr, ROPE: tl.constexpr, BLOCK: tl.constexpr
):
    row = program * BLOCK + tl.arange(0, BLOCK)
    a = tl.arange(0, triton.next_power_of_2(MAIN))
    b = tl.arange(0, ROPE)
    base = row[:, None] * (MAIN + ROPE)
    first = tl.load(projection + base + a[None, :], (row[:, None] < rows) & (a[None, :] < MAIN), other=0)
    second = tl.load(projection + base + MAIN + b[None, :], row[:, None] < rows, other=0)
    tl.store(main + row[:, None] * MAIN + a[None, :], first, (row[:, None] < rows) & (a[None, :] < MAIN))
    tl.store(rotary + row[:, None] * ROPE + b[None, :], second, row[:, None] < rows)


@triton.jit(do_not_specialize=["rows", "q_programs"])
def _pack_attention_projections(
    q,
    kv,
    q_nope,
    q_pe,
    kv_latent,
    k_pe,
    rows,
    q_programs,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < q_programs:
        _split_rope_projection(q, q_nope, q_pe, rows * HEADS, program, NOPE, ROPE, Q_TILE)
    else:
        _split_rope_projection(kv, kv_latent, k_pe, rows, program - q_programs, LATENT, ROPE, KV_TILE)


def pack_attention_projections(query, kv, rope_dim):
    rows, heads, q_width = query.shape
    nope_dim = q_width - rope_dim
    latent_dim = kv.shape[-1] - rope_dim
    q_nope = query.new_empty((rows, heads, nope_dim))
    q_pe = query.new_empty((rows, heads * rope_dim))
    latent = kv.new_empty((rows, latent_dim))
    k_pe = kv.new_empty((rows, rope_dim))
    kv_tile = 8
    # Keep each Q tile at most as large as the 16-head path.
    q_tile = min(triton.next_power_of_2(heads), 16) * kv_tile
    q_programs = triton.cdiv(rows * heads, q_tile)
    _pack_attention_projections[(q_programs + triton.cdiv(rows, kv_tile),)](
        query,
        kv,
        q_nope,
        q_pe,
        latent,
        k_pe,
        rows,
        q_programs,
        heads,
        nope_dim,
        latent_dim,
        rope_dim,
        q_tile,
        kv_tile,
    )
    return q_nope, q_pe, latent, k_pe


# Bound the live QK/PV intermediates to four existing attention chunks.
_SOFTMAX_BATCH_CHUNKS = 4
_MAX_GATHER_BYTES = 72 * 1024 * 1024


def _window_geometry(device, first, rows, history_start, width, group_rows):
    def build():
        positions = logical_positions(first, first + rows, device)
        selected = window_candidates(positions, width)
        indices = selected - history_start if history_start else selected
        indices = indices.clamp_min(0).flatten()
        return tuple(zip(selected.split(group_rows), indices.split(group_rows * width)))

    return reuse_prefill_metadata(device, ("early_swa", first, rows, history_start, width, group_rows), build)


def attend_window_chunks(query, keys, first, history_start, width, sink, scale, latent_dim, chunk, dtype):
    """Keep each QK/PV matrix size and batch the independent softmax rows."""
    rows, heads, dim = query.shape
    keys = keys.float()
    chunk_bytes = chunk * width * dim * keys.element_size()
    group_chunks = min(_SOFTMAX_BATCH_CHUNKS, max(1, _MAX_GATHER_BYTES // chunk_bytes))
    group_rows = group_chunks * chunk
    geometry = _window_geometry(query.device, first, rows, history_start, width, group_rows)
    for group, (selected, indices) in enumerate(geometry):
        first_row = group * group_rows
        count = selected.size(0)
        gathered = keys.index_select(0, indices).view(count, width, dim)
        scores = torch.empty((count, heads, width), dtype=torch.float32, device=query.device)
        key_chunks = gathered.split(chunk)
        for j, (score_rows, selected_kv) in enumerate(zip(scores.split(chunk), key_chunks)):
            offset = j * chunk
            q = query[first_row + offset : first_row + offset + score_rows.size(0)]
            torch.bmm(q, selected_kv.transpose(1, 2), out=score_rows)
        logits = build_mla_logits(scores, selected, sink, scale)
        probabilities = logits.softmax(dim=-1)
        for j, selected_kv in enumerate(key_chunks):
            offset = j * chunk
            probs = probabilities[offset : offset + selected_kv.size(0), :, :-1]
            context = torch.bmm(probs, selected_kv[..., :latent_dim]).to(dtype)
            yield first_row + offset, context


def attend_early(query, packed, selected, seq_len, sink, scale):
    key = dequantize_c8_rows(packed.reshape(-1, packed.size(-1))[:seq_len].view(torch.uint8))
    positions = selected.masked_fill(selected < 0, seq_len)
    visible = torch.zeros((query.size(0), seq_len + 1), dtype=torch.bool, device=query.device)
    visible.scatter_(1, positions, True)
    outputs = []
    # Keep the logits bounded for the compact prefix as well.
    for q, s in zip(query.split(C8_PREFILL_MAX_HEADS, dim=1), sink.split(C8_PREFILL_MAX_HEADS)):
        logits = torch.matmul(q.float().transpose(0, 1), key.transpose(0, 1)) * scale
        logits.masked_fill_(~visible[:, :-1], -torch.inf)
        sink_logits = s[:, None, None].expand(-1, q.size(0), 1)
        probs = torch.cat((logits, sink_logits), dim=-1).softmax(-1)[..., :-1]
        context = torch.matmul(probs, key[:, :512])
        outputs.append(context.transpose(0, 1).contiguous().to(query.dtype))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)


# Sequence length and head strides may change with every prefill chunk.
@triton.jit(do_not_specialize=["tokens", "max_head_stride", "sum_head_stride", "context_head_stride"])
def _sink_correct_into(
    context,
    row_max,
    row_sum,
    sink,
    output,
    tokens,
    first_head: tl.constexpr,
    context_token_stride: tl.constexpr,
    context_head_stride,
    context_value_stride: tl.constexpr,
    max_head_stride,
    max_token_stride: tl.constexpr,
    sum_head_stride,
    sum_token_stride: tl.constexpr,
    sink_stride: tl.constexpr,
    output_heads: tl.constexpr,
    value_dim: tl.constexpr,
    tile_rows: tl.constexpr,
):
    token = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    head = tl.program_id(1)
    active = token < tokens
    channel = tl.arange(0, value_dim)
    maximum = tl.load(row_max + head * max_head_stride + token * max_token_stride, active, other=0)
    denominator = tl.load(row_sum + head * sum_head_stride + token * sum_token_stride, active, other=1)
    bias = tl.load(sink + (first_head + head) * sink_stride)
    # The learned sink has zero value and contributes only to the softmax denominator.
    weight = tl.sigmoid(maximum + tl.log(denominator) - bias)
    source = token * context_token_stride + head * context_head_stride
    value = tl.load(context + source[:, None] + channel[None, :] * context_value_stride, active[:, None], other=0).to(
        tl.float32
    )
    destination = (token * output_heads + first_head + head) * value_dim
    tl.store(output + destination[:, None] + channel[None, :], value * weight[:, None], active[:, None])


def _write_window_output(context, row_max, row_sum, sink, output, first_head):
    """Write one attention head group into a contiguous [token, head, value] output."""
    tokens, group_heads, value_dim = context.shape
    tile_rows = 16
    _sink_correct_into[(triton.cdiv(tokens, tile_rows), group_heads)](
        context,
        row_max,
        row_sum,
        sink,
        output,
        tokens,
        first_head,
        *context.stride(),
        row_max.stride(1),
        row_max.stride(2),
        row_sum.stride(1),
        row_sum.stride(2),
        sink.stride(0),
        output.size(1),
        value_dim,
        tile_rows,
        num_warps=1,
    )


BANDED_HEADS = 16
BANDED_FUSED_HEADS = 4 * BANDED_HEADS
BANDED_MIN_QUERIES = 512
BANDED_MAX_QUERIES = 4096
BANDED_FULL_HEAD_MAX_QUERIES = 8192
C8_DENSE_NATIVE_HEAD_GROUPS = (64, 32)
C8_DENSE_MAX_QUERIES = 8192


def _pack_c8_pages(cache, block_table, block_size, num_pages):
    if HAS_TRITON and 0 < num_pages <= block_table.numel():
        from vllm_ascend.ops.triton.hy_v4_flash.cache import copy_paged_cache_lanes, supports_paged_cache_copy

        if supports_paged_cache_copy(cache, block_table, block_size):
            packed = copy_paged_cache_lanes(cache, block_table, num_pages * block_size, 0, C8_ROW_BYTES)
            return packed.view(num_pages, block_size, C8_ROW_BYTES)

    pages = cache.view(-1, block_size, cache.size(-1))
    # Materialize only the requested pages before stripping indexer state.
    selected_pages = pages.index_select(0, block_table[:num_pages].long())
    return selected_pages[..., :C8_ROW_BYTES].contiguous()


def attend_c8_v2(
    query,
    cache,
    block_table,
    block_size,
    selected,
    seq_len,
    sink,
    scale,
    *,
    compact_prefix,
    packed_pages=None,
    allow_wide_queries=False,
):
    # The native paging layout requires a dense C8 row. HY4 caches with
    # appended state need packing, shared by all head groups in this chunk.
    num_pages = (seq_len + block_size - 1) // block_size
    dense_shape = query.size(0) - compact_prefix >= 512 and query.size(2) == 576 and selected.size(-1) == 2048
    direct_paged = (
        not dense_shape
        and not compact_prefix
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.size(-1) == C8_ROW_BYTES
        and cache.is_contiguous()
        and cache.device == query.device
        and block_table.ndim == 1
        and block_table.dtype == torch.int32
        and block_table.is_contiguous()
        and block_table.device == cache.device
        and block_size > 0
        and cache.size(0) % block_size == 0
        and 0 < num_pages <= block_table.numel()
    )
    if direct_paged:
        packed = cache.view(-1, block_size, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    else:
        if packed_pages is None:
            packed_pages = _pack_c8_pages(cache, block_table, block_size, num_pages)
        packed = packed_pages.view(num_pages, block_size, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    context = []
    if compact_prefix:
        early_kv_len = seq_len - query.size(0) + compact_prefix
        context.append(
            attend_early(
                query[:compact_prefix], packed, selected[:compact_prefix], early_kv_len, sink.contiguous(), scale
            )
        )
    if compact_prefix < query.size(0):
        query = query[compact_prefix:]
        indices = selected[compact_prefix:].to(torch.int32).unsqueeze(1).contiguous()
        native_dense = dense_shape and (
            query.device.type == "npu" and query.dtype == torch.bfloat16 and sink.dtype == torch.float32 and is_950()
        )
        dense_kv = packed.view(-1, 1, C8_ROW_BYTES)[:seq_len].unsqueeze(0) if dense_shape else None
        paged_layout = None
        outputs = []
        head_start = 0
        while head_start < query.size(1):
            remaining = query.size(1) - head_start
            heads = min(remaining, C8_PREFILL_MAX_HEADS)
            if native_dense:
                heads = next((group for group in C8_DENSE_NATIVE_HEAD_GROUPS if group <= remaining), heads)
            native_group = native_dense and heads in C8_DENSE_NATIVE_HEAD_GROUPS
            use_dense = dense_kv is not None and (native_group or heads in (8, 16))
            head_stop = head_start + heads
            q = query[:, head_start:head_stop].contiguous()
            if use_dense:
                kv = dense_kv
                layout = dict(layout_query="BSND", layout_kv="BSND")
            else:
                if paged_layout is None:
                    compact_table, query_ends, kv_lengths = sparse_lengths(
                        num_pages, query.size(0), seq_len, query.device
                    )
                    paged_layout = dict(
                        layout_query="TND",
                        layout_kv="PA_BSND",
                        block_table=block_table[:num_pages].view(1, -1) if direct_paged else compact_table,
                        actual_seq_lengths_query=query_ends,
                        actual_seq_lengths_kv=kv_lengths,
                    )
                kv = packed
                layout = paged_layout
            # Explicit sparse indices make query rows independent. Reuse the
            # same packed KV while keeping each native head group within the query tile limit.
            # Long-context 32-head prefill accepts up to 8192 explicit query rows.
            # Each selected index still addresses the same packed KV row.
            tiles = 1
            if native_group:
                max_queries = (
                    C8_DENSE_MAX_QUERIES
                    if allow_wide_queries and heads == 32 and not compact_prefix
                    else BANDED_MAX_QUERIES
                )
                tiles = (q.size(0) + max_queries - 1) // max_queries
            query_tiles = q.tensor_split(tiles) if tiles > 1 else (q,)
            index_tiles = indices.tensor_split(tiles) if tiles > 1 else (indices,)
            head_sink = sink[head_start:head_stop].contiguous()
            partials = []
            for q_tile, indices_tile in zip(query_tiles, index_tiles):
                partial = c8_sparse_attention(
                    q_tile.unsqueeze(0) if use_dense else q_tile,
                    kv,
                    indices_tile.unsqueeze(0) if use_dense else indices_tile,
                    head_sink,
                    scale,
                    sparse_block_size=1,
                    **layout,
                )
                partials.append(partial.squeeze(0) if use_dense else partial)
            outputs.append(partials[0] if len(partials) == 1 else torch.cat(partials, dim=0))
            head_start = head_stop
        context.append(outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1))
    return context[0] if len(context) == 1 else torch.cat(context, dim=0)


@lru_cache(maxsize=32)
def _band_mask(device, stream_id):
    # CANN expects the compressed triangular mask for sparse mode 4.
    return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu_(1)


def _prepare_banded_c8(cache, block_table, block_size, seq_len):
    num_pages = (seq_len + block_size - 1) // block_size
    if (
        HAS_TRITON
        and cache.device.type == "npu"
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[-1] >= C8_ROW_BYTES
        and cache.shape[-1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and block_table.ndim == 1
        and block_table.is_contiguous()
        and block_table.device == cache.device
        and block_table.dtype in (torch.int32, torch.int64)
        and 0 < num_pages <= block_table.numel()
    ):
        from vllm_ascend.ops.triton.hy_v4_flash.cache import read_c8_banded

        return read_c8_banded(cache, block_table, block_size, seq_len)

    packed = _pack_c8_pages(cache, block_table, block_size, num_pages).flatten(0, 1)[:seq_len]
    key = dequantize_c8_rows(packed).to(torch.bfloat16)
    return key, key[..., :512].contiguous()


def supports_banded_window(query, sink, window):
    max_queries = (
        BANDED_FULL_HEAD_MAX_QUERIES
        if HAS_TRITON and query.ndim == 3 and query.shape[1] == BANDED_FUSED_HEADS
        else BANDED_MAX_QUERIES
    )
    return (
        query.device.type == "npu"
        and query.dtype == torch.bfloat16
        and query.ndim == 3
        and query.shape[-1] == 576
        and BANDED_MIN_QUERIES <= query.shape[0] <= max_queries
        and window == 512
        and query.shape[1] >= BANDED_HEADS
        and sink.dtype == torch.float32
        and sink.shape == (query.shape[1],)
        and is_950()
        and hasattr(torch_npu, "npu_fusion_attention")
    )


def _attend_c8_banded(query, cache, block_table, block_size, seq_len, sink, scale, window):
    key, value = _prepare_banded_c8(cache, block_table, block_size, seq_len)
    kv = key.view(1, seq_len, 1, 576)
    value = value.view(1, seq_len, 1, 512)
    stream = torch.npu.current_stream(query.device)
    mask = _band_mask(query.device, stream.npu_stream)
    outputs = []
    needs_sink_correction = query.size(1) > BANDED_HEADS
    fused_sink = needs_sink_correction and HAS_TRITON and query.device.type == "npu"
    if fused_sink:
        output = query.new_empty((query.size(0), query.size(1), 512))
    head_start = 0
    while head_start < query.size(1):
        remaining = query.size(1) - head_start
        group_heads = BANDED_HEADS
        if fused_sink:
            group_heads = next(
                size for size in (BANDED_FUSED_HEADS, 2 * BANDED_HEADS, BANDED_HEADS) if size <= remaining
            )
        heads = slice(head_start, head_start + group_heads)
        result, row_max, row_sum, *_ = torch_npu.npu_fusion_attention(
            query[:, heads].contiguous().unsqueeze(0),
            kv,
            value,
            group_heads,
            "BSND",
            atten_mask=mask,
            scale=scale,
            sparse_mode=4,
            pre_tockens=window - 1,
            next_tockens=0,
            sink=None if needs_sink_correction else sink.contiguous(),
        )
        context = result.squeeze(0)
        if fused_sink:
            _write_window_output(context, row_max, row_sum, sink, output, head_start)
            head_start = heads.stop
            continue
        if needs_sink_correction:
            # The BSND kernel on 950DT returns window-only probabilities for
            # this shape. Add the learned zero-value sink to the denominator.
            log_partition = row_max[0, :, :, 0] + row_sum[0, :, :, 0].log()
            window_weight = torch.sigmoid(log_partition.transpose(0, 1) - sink[heads])
            context = (context.float() * window_weight.unsqueeze(-1)).to(context.dtype)
        outputs.append(context)
        head_start = heads.stop
    if fused_sink:
        return output
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)


def attend_c8_window(query, cache, block_table, block_size, seq_len, sink, scale, *, window, allow_wide_queries=False):
    """Attend to full causal windows, limiting each launch to its local KV pages."""
    num_queries = query.size(0)
    if num_queries <= BANDED_MAX_QUERIES or (
        allow_wide_queries and seq_len - num_queries >= window - 1 and supports_banded_window(query, sink, window)
    ):
        return _attend_c8_window_chunk(query, cache, block_table, block_size, seq_len, sink, scale, window)
    contexts = []
    start = seq_len - query.size(0)
    for q in query.split(BANDED_MAX_QUERIES):
        start += q.size(0)
        contexts.append(_attend_c8_window_chunk(q, cache, block_table, block_size, start, sink, scale, window))
    return torch.cat(contexts, dim=0)


def _attend_c8_window_chunk(query, cache, block_table, block_size, seq_len, sink, scale, window):
    first_query = seq_len - query.size(0)
    first_page = (first_query - window + 1) // block_size
    page_offset = first_page * block_size
    first_index = first_query - window + 1 - page_offset
    window_kv_len = seq_len - page_offset
    banded = None
    if first_page >= 0 and supports_banded_window(query, sink, window):
        num_heads = query.size(1) // BANDED_HEADS * BANDED_HEADS
        banded = _attend_c8_banded(
            query[:, :num_heads],
            cache,
            block_table[first_page:],
            block_size,
            window_kv_len,
            sink[:num_heads],
            scale,
            window,
        )
        if num_heads == query.size(1):
            return banded
        query = query[:, num_heads:]
        sink = sink[num_heads:]
    # Each row has exactly window valid entries. This avoids the unsupported
    # varying effective index width of the C8 kernel at the beginning of a sequence.
    selected = window_indices(first_index, query.size(0), window, query.device)
    paged = attend_c8_v2(
        query,
        cache,
        block_table[first_page:],
        block_size,
        selected,
        seq_len - page_offset,
        sink,
        scale,
        compact_prefix=0,
    )
    return paged if banded is None else torch.cat((banded, paged), dim=1)


class PrefillAttentionOps:
    """Operator implementations selected once for a dedicated Prefill attention layer."""

    copy_pool_keys = staticmethod(cache.copy_prefill_pool_keys)
    encode_indexpool_fp8 = staticmethod(indexpool_ops.encode_prefill_pool_fp8)
    gather_c8_qk = staticmethod(cache.gather_prefill_c8_qk)
    gather_c8_rows = staticmethod(cache.gather_c8_rows_torch)
    read_prefill_pool = staticmethod(cache.read_prefill_pool)
    write_c8_rows = staticmethod(cache.write_prefill_c8_rows)

    @staticmethod
    def build_mla_logits(scores, candidates, sink, scale):
        """Build FP32 logits with the learned sink in the last column."""
        logits = (scores.float() * scale).masked_fill(candidates[:, None, :] < 0, -torch.inf)
        sink_logits = sink.view(1, -1, 1).expand(scores.shape[0], -1, -1)
        return torch.cat((logits, sink_logits), dim=-1)

    @staticmethod
    def gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply BF16 sigmoid and multiplication before CANN's MXFP8 quantizer."""
        product = value * gate_logits.sigmoid()
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            product, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT
        )
        return quantized, scale.view(torch.uint8)


@triton.jit
def _prepare_indexpool_geometry(
    visible,
    used,
    residual,
    cutoff,
    offsets,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    RATIO: tl.constexpr,
    MIN_USED: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    index = tl.program_id(0) * BLOCK + lane
    position = tl.load(visible + index * STRIDE, index < ROWS, other=0)
    # Arithmetic shift is floor division for signed integers, including -1
    # padding. Keep the original int32 cast BEFORE the used-length clamp.
    quotient = position >> LOG2_RATIO
    tl.store(cutoff + index, quotient, index < ROWS)
    if tl.program_id(0) == 0:
        last_position = tl.load(visible + (ROWS - 1) * STRIDE)
        last_cutoff = (last_position >> LOG2_RATIO).to(tl.int32)
        tl.store(used, tl.maximum(last_cutoff, MIN_USED))
        tl.store(residual, (last_position & (RATIO - 1)).to(tl.int32))
        tl.store(offsets + lane, lane.to(tl.int64), lane < RATIO)


def _indexpool_selection_geometry(visible):
    if (
        visible.device.type == "npu"
        and is_950()
        and visible.ndim == 1
        and 0 < visible.numel() <= _SELECTION_BLOCK
        and visible.dtype in (torch.int32, torch.int64)
    ):
        cutoff = torch.empty_like(visible)
        used = torch.empty(1, dtype=torch.int32, device=visible.device)
        residual = torch.empty_like(used)
        offsets = torch.empty(_SELECTION_RATIO, dtype=torch.int64, device=visible.device)
        _prepare_indexpool_geometry[(1,)](
            visible,
            used,
            residual,
            cutoff,
            offsets,
            visible.numel(),
            visible.stride(0),
            _SELECTION_BLOCK,
            _SELECTION_LOG2_RATIO,
            _SELECTION_RATIO,
            _SELECTION_BUDGET + 1,
            num_warps=1,
        )
        return used, residual, cutoff, offsets
    cutoff = visible // _SELECTION_RATIO
    used = cutoff[-1:].to(torch.int32).clamp_min(_SELECTION_BUDGET + 1)
    residual = (visible[-1:] % _SELECTION_RATIO).to(torch.int32)
    offsets = torch.arange(_SELECTION_RATIO, device=visible.device)
    return used, residual, cutoff, offsets


@triton.jit
def _compact_c8_metadata(
    selected,
    lengths,
    used_lengths,
    indices,
    WIDTH: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(selected + row * ROW_STRIDE + lane * COLUMN_STRIDE, lane < WIDTH, other=-1)
    length = tl.sum((position >= 0).to(tl.int32), 0)
    tl.store(lengths + row, length)
    tl.store(used_lengths + row, tl.maximum(length, 1))
    tl.store(indices + row * WIDTH + lane, lane, lane < WIDTH)


def compact_c8_metadata(selected):
    queries, width = selected.shape
    lengths = torch.empty((queries,), dtype=torch.int32, device=selected.device)
    used_lengths = torch.empty_like(lengths)
    indices = torch.empty((queries, 1, 1, width), dtype=torch.int32, device=selected.device)
    _compact_c8_metadata[(queries,)](
        selected,
        lengths,
        used_lengths,
        indices,
        width,
        *selected.stride(),
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return lengths, used_lengths, indices


@triton.jit
def _window_c8_selection(
    logical,
    selected,
    lengths,
    used_lengths,
    indices,
    QUERIES: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(logical + row // QUERIES * ROW_STRIDE + row % QUERIES * COLUMN_STRIDE).to(tl.int64)
    length = tl.minimum(tl.maximum(position + 1, 0), WINDOW).to(tl.int32)
    start = tl.maximum(position + 1 - WINDOW, 0)
    value = tl.where(lane < length, start + lane, -1)
    tl.store(selected + row * WINDOW + lane, value, lane < WINDOW)
    tl.store(indices + row * WINDOW + lane, lane, lane < WINDOW)
    tl.store(lengths + row, length)
    tl.store(used_lengths + row, tl.maximum(length, 1))


def window_c8_selection(logical, window):
    batch, queries = logical.shape
    selected = torch.empty((batch, queries, window), dtype=torch.int64, device=logical.device)
    lengths = torch.empty((batch * queries,), dtype=torch.int32, device=logical.device)
    used_lengths = torch.empty_like(lengths)
    indices = torch.empty((batch * queries, 1, 1, window), dtype=torch.int32, device=logical.device)
    _window_c8_selection[(batch * queries,)](
        logical,
        selected,
        lengths,
        used_lengths,
        indices,
        queries,
        *logical.stride(),
        window,
        triton.next_power_of_2(window),
        num_warps=4,
    )
    return selected, (lengths, used_lengths, indices)


BANDED_HEADS = 16
BANDED_FUSED_HEADS = 4 * BANDED_HEADS
BANDED_MIN_QUERIES = 512
BANDED_MAX_QUERIES = 4096
C8_DENSE_NATIVE_HEAD_GROUPS = (64, 32)

GATE_BLOCK_SIZE = 1024
_SELECTION_RATIO = 4
_SELECTION_LOG2_RATIO = 2
_SELECTION_BUDGET = 511
_SELECTION_BLOCK = 128
