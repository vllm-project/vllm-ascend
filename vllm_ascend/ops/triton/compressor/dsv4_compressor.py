# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 C4/C128 compression after adapter-aware FP32 projections."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton

# Limit the C128 pooling tile to 128 x 32 FP32 elements per intermediate.
POOL_HEAD_BLOCK = 32
# Fixed request chunk for prefix-summing completed group counts without
# specializing on request-count buckets.
OWNER_REQUEST_CHUNK = 256
# Disjoint aligned slice width for mapping output/token rows to owning requests.
OWNER_MAP_BLOCK = 64


@dataclass(frozen=True)
class ProjectedCompressorOwners:
    """Device-side owner maps shared across projected compressor layers."""

    output_request: torch.Tensor
    output_begins: torch.Tensor
    token_request: torch.Tensor


@triton.jit(do_not_specialize=["num_requests"])
def _compute_output_bounds(
    cu_ptr,
    start_ptr,
    output_begins_ptr,
    output_ends_ptr,
    num_requests,
    RATIO: tl.constexpr,
    REQUEST_CHUNK: tl.constexpr,
):
    prefix = tl.zeros((), dtype=tl.int32)
    for base in range(0, num_requests, REQUEST_CHUNK):
        requests = base + tl.arange(0, REQUEST_CHUNK)
        mask = requests < num_requests
        query_begin = tl.load(cu_ptr + requests, mask, 0)
        query_end = tl.load(cu_ptr + requests + 1, mask, 0)
        starts = tl.load(start_ptr + requests, mask, -1)
        counts = tl.where(
            mask & (starts >= 0),
            (starts + query_end - query_begin) // RATIO - starts // RATIO,
            0,
        )
        ends = prefix + tl.cumsum(counts)
        begins = ends - counts
        tl.store(output_begins_ptr + requests, begins, mask)
        tl.store(output_ends_ptr + requests, ends, mask)
        prefix += tl.sum(counts, 0)


@triton.jit(do_not_specialize=["num_requests", "num_outputs", "num_tokens", "output_blocks"])
def _map_projected_owners(
    cu_ptr,
    start_ptr,
    output_ends_ptr,
    output_request_ptr,
    token_request_ptr,
    num_requests,
    num_outputs,
    num_tokens,
    output_blocks,
    MAP_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < output_blocks:
        rows = pid * MAP_BLOCK + tl.arange(0, MAP_BLOCK)
        valid = rows < num_outputs
        lo = tl.zeros((MAP_BLOCK,), dtype=tl.int32)
        hi = tl.full((MAP_BLOCK,), num_requests, dtype=tl.int32)
        span = num_requests
        while span > 0:
            mid = lo + ((hi - lo) >> 1)
            active = valid & (lo < hi)
            end_val = tl.load(output_ends_ptr + mid, active, 0)
            go_right = active & (end_val <= rows)
            go_left = active & (end_val > rows)
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_left, mid, hi)
            span = span >> 1
        owners = tl.where(lo < num_requests, lo, -1)
        tl.store(output_request_ptr + rows, owners, valid)
    else:
        token_block = pid - output_blocks
        rows = token_block * MAP_BLOCK + tl.arange(0, MAP_BLOCK)
        valid = rows < num_tokens
        lo = tl.zeros((MAP_BLOCK,), dtype=tl.int32)
        hi = tl.full((MAP_BLOCK,), num_requests, dtype=tl.int32)
        span = num_requests
        while span > 0:
            mid = lo + ((hi - lo) >> 1)
            active = valid & (lo < hi)
            end_val = tl.load(cu_ptr + mid + 1, active, 0)
            go_right = active & (end_val <= rows)
            go_left = active & (end_val > rows)
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_left, mid, hi)
            span = span >> 1
        in_range = valid & (lo < num_requests)
        begin_val = tl.load(cu_ptr + lo, in_range, 0)
        start_val = tl.load(start_ptr + lo, in_range, -1)
        owners = tl.where(in_range & (rows >= begin_val) & (start_val >= 0), lo, -1)
        tl.store(token_request_ptr + rows, owners, valid)


@triton.jit(do_not_specialize=["state_stride", "table_stride"])
def _pool_projected(
    kv_ptr,
    score_ptr,
    state_ptr,
    ape_ptr,
    table_ptr,
    cu_ptr,
    start_ptr,
    output_request_ptr,
    output_begins_ptr,
    pooled_ptr,
    state_stride,
    table_stride,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    COEFFICIENT: tl.constexpr,
    STATE_BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    output_row = tl.program_id(0)
    columns = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    request = tl.load(output_request_ptr + output_row)
    if request >= 0:
        start = tl.load(start_ptr + request)
        input_begin = tl.load(cu_ptr + request)
        output_begin = tl.load(output_begins_ptr + request)
        group = start // RATIO + output_row - output_begin
        rows = tl.arange(0, COEFFICIENT * RATIO)
        # C4 joins the previous group's first head and current group's second
        # head; the first group has no previous head and masks it from softmax.
        positions = (group - COEFFICIENT + 1) * RATIO + rows
        head_offsets = rows // RATIO * HEAD_DIM
        valid = positions >= 0
        current = positions >= start
        # Keep both history bounds explicit. Triton-Ascend can miscompile
        # valid & ~current for the masked page-table gather.
        history = valid & (positions < start)
        width = COEFFICIENT * HEAD_DIM
        projection_rows = input_begin + tl.maximum(positions - start, 0)
        projection_offsets = projection_rows[:, None] * width + head_offsets[:, None] + columns[None, :]
        kv = tl.load(kv_ptr + projection_offsets, (valid & current)[:, None], 0)
        scores = tl.load(score_ptr + projection_offsets, (valid & current)[:, None], 0)
        ape = tl.load(
            ape_ptr + (tl.maximum(positions, 0) % RATIO)[:, None] * width + head_offsets[:, None] + columns[None, :],
            valid[:, None],
            0,
        )
        page = tl.load(
            table_ptr + request * table_stride + tl.maximum(positions, 0) // STATE_BLOCK_SIZE,
            history,
            0,
        ).to(tl.int64)
        state_offsets = (
            page[:, None] * state_stride
            + (tl.maximum(positions, 0) % STATE_BLOCK_SIZE)[:, None] * 2 * width
            + head_offsets[:, None]
            + columns[None, :]
        )
        # The compressor state's sliding window (coff * ratio) keeps every
        # historical row read here on an allocated page in production. Reading
        # page zero mirrors the native operator for parity; writes skip page zero.
        history_kv = tl.load(state_ptr + state_offsets, history[:, None], 0)
        history_scores = tl.load(state_ptr + state_offsets + width, history[:, None], 0)
        kv = tl.where(current[:, None], kv, history_kv)
        scores = tl.where(current[:, None], scores + ape, history_scores)
        scores = tl.where(valid[:, None], scores, -float("inf"))
        probabilities = tl.exp(scores - tl.max(scores, 0)[None, :])
        pooled = tl.sum(probabilities * kv, 0) / tl.sum(probabilities, 0)
        tl.store(pooled_ptr + output_row * HEAD_DIM + columns, pooled)


@triton.jit(do_not_specialize=["norm_eps"])
def _normalize_projected(
    pooled_ptr,
    output_request_ptr,
    norm_ptr,
    sin_ptr,
    cos_ptr,
    output_ptr,
    norm_eps,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    norm_columns = tl.arange(0, HEAD_DIM)
    if tl.load(output_request_ptr + row) >= 0:
        values = tl.load(pooled_ptr + row * HEAD_DIM + norm_columns)
        inverse_rms = tl.rsqrt(tl.sum(values * values, 0) / HEAD_DIM + norm_eps)
        normalized = values * inverse_rms * tl.load(norm_ptr + norm_columns)
        rope_columns = tl.arange(0, ROPE_DIM)
        rope_start = HEAD_DIM - ROPE_DIM
        rope_values = tl.load(pooled_ptr + row * HEAD_DIM + rope_start + rope_columns)
        rope_values *= inverse_rms * tl.load(norm_ptr + rope_start + rope_columns)
        partner_columns = rope_columns ^ 1
        partners = tl.load(pooled_ptr + row * HEAD_DIM + rope_start + partner_columns)
        partners *= inverse_rms * tl.load(norm_ptr + rope_start + partner_columns)
        signs = tl.where(rope_columns % 2 == 0, -1.0, 1.0)
        rotated = rope_values * tl.load(cos_ptr + row * ROPE_DIM + rope_columns) + partners * signs * tl.load(
            sin_ptr + row * ROPE_DIM + rope_columns
        )
        tl.store(output_ptr + row * HEAD_DIM + norm_columns, normalized, norm_columns < rope_start)
        tl.store(output_ptr + row * HEAD_DIM + rope_start + rope_columns, rotated)
    else:
        tl.store(output_ptr + row * HEAD_DIM + norm_columns, tl.zeros((HEAD_DIM,), dtype=tl.float32))


@triton.jit(do_not_specialize=["state_stride", "table_stride"])
def _write_projected_state(
    kv_ptr,
    score_ptr,
    state_ptr,
    ape_ptr,
    table_ptr,
    cu_ptr,
    start_ptr,
    token_request_ptr,
    state_stride,
    table_stride,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    COEFFICIENT: tl.constexpr,
    STATE_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(token_request_ptr + row)
    if request >= 0:
        begin = tl.load(cu_ptr + request)
        start = tl.load(start_ptr + request)
        position = start + row - begin
        page = tl.load(table_ptr + request * table_stride + position // STATE_BLOCK_SIZE).to(tl.int64)
        # Page zero denotes evicted/unallocated state and must stay intact.
        if page > 0:
            width = COEFFICIENT * HEAD_DIM
            state_columns = tl.arange(0, 2 * COEFFICIENT * HEAD_DIM)
            projection_columns = state_columns % width
            state_offset = page * state_stride + (position % STATE_BLOCK_SIZE) * 2 * width + state_columns
            kv = tl.load(kv_ptr + row * width + projection_columns)
            scores = tl.load(score_ptr + row * width + projection_columns)
            scores += tl.load(ape_ptr + (position % RATIO) * width + projection_columns)
            # Write KV and scores together as one contiguous state row.
            tl.store(state_ptr + state_offset, tl.where(state_columns < width, kv, scores))


def build_projected_compressor_owners(
    cu_seqlens: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    num_tokens: int,
    num_outputs: int,
    compress_ratio: int,
) -> ProjectedCompressorOwners:
    """Build fixed-length output and token owner maps on device without host sync."""
    if compress_ratio not in (4, 128):
        raise ValueError("DeepSeek V4 compression requires ratio 4 or 128")
    if num_tokens < 0 or num_outputs < 0:
        raise ValueError("Compressor token and output counts must be non-negative")
    if cu_seqlens.ndim != 1 or start_pos.ndim != 1 or cu_seqlens.numel() != start_pos.numel() + 1:
        raise ValueError("Query offsets must delimit every request")
    if cu_seqlens.dtype != torch.int32 or start_pos.dtype != torch.int32:
        raise ValueError("Compressor controls must use INT32")
    if not cu_seqlens.is_contiguous() or not start_pos.is_contiguous():
        raise ValueError("Projection metadata tensors must be contiguous")
    if cu_seqlens.device != start_pos.device:
        raise ValueError("Compressor controls must reside on the same device")
    num_requests = start_pos.numel()
    device = cu_seqlens.device
    if not num_tokens or not num_requests:
        return ProjectedCompressorOwners(
            output_request=torch.full((num_outputs,), -1, dtype=torch.int32, device=device),
            output_begins=torch.zeros((num_requests,), dtype=torch.int32, device=device),
            token_request=torch.full((num_tokens,), -1, dtype=torch.int32, device=device),
        )
    output_begins = torch.empty((num_requests,), dtype=torch.int32, device=device)
    output_request = torch.empty((num_outputs,), dtype=torch.int32, device=device)
    token_request = torch.empty((num_tokens,), dtype=torch.int32, device=device)
    if num_outputs:
        output_ends = torch.empty((num_requests,), dtype=torch.int32, device=device)
        _compute_output_bounds[(1,)](
            cu_seqlens,
            start_pos,
            output_begins,
            output_ends,
            num_requests=num_requests,
            RATIO=compress_ratio,
            REQUEST_CHUNK=OWNER_REQUEST_CHUNK,
        )
    else:
        output_begins.zero_()
        output_ends = output_begins
    output_blocks = triton.cdiv(num_outputs, OWNER_MAP_BLOCK)
    token_blocks = triton.cdiv(num_tokens, OWNER_MAP_BLOCK)
    _map_projected_owners[(output_blocks + token_blocks,)](
        cu_seqlens,
        start_pos,
        output_ends,
        output_request,
        token_request,
        num_requests=num_requests,
        num_outputs=num_outputs,
        num_tokens=num_tokens,
        output_blocks=output_blocks,
        MAP_BLOCK=OWNER_MAP_BLOCK,
    )
    return ProjectedCompressorOwners(
        output_request=output_request,
        output_begins=output_begins,
        token_request=token_request,
    )


def _validate_owners(
    owners: ProjectedCompressorOwners,
    *,
    num_outputs: int,
    num_requests: int,
    num_tokens: int,
    device: torch.device,
) -> None:
    if not isinstance(owners, ProjectedCompressorOwners):
        raise ValueError("Compressor owners must be a ProjectedCompressorOwners instance")
    expected = (
        (owners.output_request, (num_outputs,)),
        (owners.output_begins, (num_requests,)),
        (owners.token_request, (num_tokens,)),
    )
    for tensor, shape in expected:
        if tensor.shape != shape or tensor.dtype != torch.int32:
            raise ValueError("Compressor owner maps must match batch shapes with INT32 dtype")
        if not tensor.is_contiguous() or tensor.device != device:
            raise ValueError("Compressor owner maps must be contiguous on the projection device")


def compressor_from_projected(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    *,
    state_block_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    start_pos: torch.Tensor,
    compress_ratio: int,
    norm_eps: float,
    output_dtype: torch.dtype,
    owners: ProjectedCompressorOwners | None = None,
) -> torch.Tensor:
    """Compress FP32 projections and update paged ``[kv, score+APE]`` state.

    Returns compact request-major BF16/FP16 rows followed by zero padding, with
    the row count supplied by the fused compressor's RoPE metadata. Controls stay on device;
    padded requests have zero query length or a negative start. State pages may
    have padding in their outer stride. Page zero is never modified. Pooling
    completes before cache writes, preserving leading history during prefill.
    Optional precomputed ``owners`` avoid rebuilding the owner maps across layers.
    """
    if compress_ratio not in (4, 128):
        raise ValueError("DeepSeek V4 compression requires ratio 4 or 128")
    coefficient = 2 if compress_ratio == 4 else 1
    head_dim = norm_weight.numel()
    if head_dim not in (128, 512) or kv.ndim != 2 or kv.shape[1] != coefficient * head_dim:
        raise ValueError("Unsupported DeepSeek V4 projection shape")
    if kv.shape != scores.shape or kv.dtype != torch.float32 or scores.dtype != torch.float32:
        raise ValueError("KV and score projections must have matching shapes and FP32 dtype")
    if not kv.is_contiguous() or not scores.is_contiguous():
        raise ValueError("KV and score projections must be contiguous")
    if state_cache.ndim != 3:
        raise ValueError("Compressor state must have shape [pages, block_size, state_width]")
    if state_cache.dtype != torch.float32 or state_cache.shape[-1] != 2 * coefficient * head_dim:
        raise ValueError("Compressor state must contain FP32 KV and score planes")
    if state_cache.stride(-1) != 1 or state_cache.stride(-2) != state_cache.shape[-1]:
        raise ValueError("Compressor state rows must be contiguous")
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Compressed output must be BF16 or FP16")
    if ape.shape != (compress_ratio, coefficient * head_dim) or ape.dtype != torch.float32:
        raise ValueError("APE must contain FP32 biases for every compression position")
    if norm_weight.dtype != torch.float32 or norm_weight.ndim != 1:
        raise ValueError("Compressor normalization weights must be a FP32 vector")
    if cu_seqlens.ndim != 1 or start_pos.ndim != 1 or cu_seqlens.numel() != start_pos.numel() + 1:
        raise ValueError("Query offsets must delimit every request")
    if state_block_table.ndim != 2 or state_block_table.shape[0] != start_pos.numel():
        raise ValueError("State block table must contain one row per request")
    if any(tensor.dtype != torch.int32 for tensor in (state_block_table, cu_seqlens, start_pos)):
        raise ValueError("Compressor controls must use INT32")
    if rope_cos.ndim != 2 or rope_cos.shape[-1] != 64 or rope_cos.shape != rope_sin.shape:
        raise ValueError("Compressor RoPE metadata must contain matching 64-column tables")
    if rope_cos.dtype not in (torch.float32, torch.bfloat16, torch.float16) or rope_cos.dtype != rope_sin.dtype:
        raise ValueError("Unsupported compressor RoPE dtype")
    if any(not tensor.is_contiguous() for tensor in (ape, norm_weight, rope_sin, rope_cos, cu_seqlens, start_pos)):
        raise ValueError("Projection metadata tensors must be contiguous")
    if state_block_table.stride(-1) != 1:
        raise ValueError("State block table rows must be contiguous")
    num_tokens, num_requests = kv.shape[0], start_pos.numel()
    num_outputs = rope_sin.shape[0]
    if owners is not None:
        _validate_owners(
            owners,
            num_outputs=num_outputs,
            num_requests=num_requests,
            num_tokens=num_tokens,
            device=kv.device,
        )
    if not num_tokens or not num_requests:
        return torch.zeros((num_outputs, head_dim), dtype=output_dtype, device=kv.device)
    if owners is None:
        owners = build_projected_compressor_owners(
            cu_seqlens,
            start_pos,
            num_tokens=num_tokens,
            num_outputs=num_outputs,
            compress_ratio=compress_ratio,
        )
    output = torch.empty((num_outputs, head_dim), dtype=output_dtype, device=kv.device)
    common = dict(
        state_stride=state_cache.stride(0),
        table_stride=state_block_table.stride(0),
        HEAD_DIM=head_dim,
        RATIO=compress_ratio,
        COEFFICIENT=coefficient,
        STATE_BLOCK_SIZE=state_cache.shape[1],
    )
    if num_outputs:
        pooled = torch.empty((num_outputs, head_dim), dtype=torch.float32, device=kv.device)
        _pool_projected[(num_outputs, triton.cdiv(head_dim, POOL_HEAD_BLOCK))](
            kv,
            scores,
            state_cache,
            ape,
            state_block_table,
            cu_seqlens,
            start_pos,
            owners.output_request,
            owners.output_begins,
            pooled,
            HEAD_BLOCK=POOL_HEAD_BLOCK,
            **common,
        )
        _normalize_projected[(num_outputs,)](
            pooled,
            owners.output_request,
            norm_weight,
            rope_sin,
            rope_cos,
            output,
            norm_eps=norm_eps,
            HEAD_DIM=head_dim,
            ROPE_DIM=rope_cos.shape[-1],
        )
    _write_projected_state[(num_tokens,)](
        kv,
        scores,
        state_cache,
        ape,
        state_block_table,
        cu_seqlens,
        start_pos,
        owners.token_request,
        **common,
    )
    return output
