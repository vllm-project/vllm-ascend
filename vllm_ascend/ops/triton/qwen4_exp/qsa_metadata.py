# SPDX-License-Identifier: Apache-2.0
"""Ascend-native Triton metadata builders for Qwen4Exp QSA, GBSA, and PLE."""

from __future__ import annotations

import math
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_mapped_tokens",
        "num_tokens",
        "num_search_steps",
    ]
)
def _build_qsa_token_metadata_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    common_slot_mapping_ptr,
    block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    visible_blocks_ptr,
    slot_mapping_ptr,
    block_table_stride_0: tl.constexpr,
    block_table_stride_1: tl.constexpr,
    num_reqs,
    num_mapped_tokens,
    num_tokens,
    num_search_steps,
    storage_block_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    circular_buffer_size: tl.constexpr,
    num_block_table_columns: tl.constexpr,
    pad_slot: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    store_mask = token_idx < num_tokens
    mapped = (token_idx < num_mapped_tokens) & (num_mapped_tokens > 0)
    search_token_idx = tl.minimum(token_idx, tl.maximum(num_mapped_tokens - 1, 0))
    request_idx = tl.zeros((TOKEN_BLOCK_SIZE,), tl.int32)
    for step in tl.range(0, num_search_steps):
        candidate = request_idx + (1 << (num_search_steps - step - 1))
        valid_candidate = candidate < num_reqs
        candidate_start = tl.load(
            query_start_loc_ptr + candidate,
            mask=valid_candidate,
            other=num_mapped_tokens + 1,
        )
        advance = valid_candidate & (candidate_start <= search_token_idx)
        request_idx = tl.where(advance, candidate, request_idx)

    query_start = tl.load(query_start_loc_ptr + request_idx, mask=mapped, other=0).to(tl.int64)
    query_end = tl.load(query_start_loc_ptr + request_idx + 1, mask=mapped, other=0).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + request_idx, mask=mapped, other=0).to(tl.int64)
    logical_position = seq_len - (query_end - query_start) + token_idx.to(tl.int64) - query_start
    logical_position = tl.where(mapped, logical_position, -1)

    tl.store(
        token_to_req_ptr + token_idx,
        tl.where(mapped, request_idx, 0),
        mask=store_mask,
    )
    tl.store(
        logical_positions_ptr + token_idx,
        logical_position,
        mask=store_mask,
    )
    pos_plus_1 = tl.maximum(logical_position + 1, 0)
    safe_seq_len = tl.maximum(seq_len, 0)
    visible_blocks = tl.minimum(
        pos_plus_1 // compress_ratio,
        safe_seq_len // compress_ratio,
    ).to(tl.int32)
    tl.store(visible_blocks_ptr + token_idx, visible_blocks, mask=store_mask)

    if circular_buffer_size > 0:
        valid = (
            mapped
            & (logical_position >= 0)
            & (token_idx.to(tl.int64) + circular_buffer_size >= query_end)
            & (num_block_table_columns > 0)
        )
        physical_block = tl.load(
            block_table_ptr + request_idx.to(tl.int64) * block_table_stride_0,
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= physical_block > 0
        safe_pos = tl.maximum(logical_position, 0)
        slot = physical_block * circular_buffer_size + (safe_pos % circular_buffer_size)
        tl.store(
            slot_mapping_ptr + token_idx,
            tl.where(valid, slot, pad_slot),
            mask=store_mask,
        )
    elif compress_ratio != 1:
        compressed_position = tl.maximum(logical_position, 0) // compress_ratio
        logical_block = compressed_position // storage_block_size
        valid = (
            mapped
            & (logical_position >= 0)
            & ((tl.maximum(logical_position, 0) + 1) % compress_ratio == 0)
            & (logical_block < num_block_table_columns)
        )
        physical_block = tl.load(
            block_table_ptr + request_idx.to(tl.int64) * block_table_stride_0 + logical_block * block_table_stride_1,
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= physical_block >= 0
        common_slot = tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1)
        valid &= common_slot >= 0
        slot = physical_block * storage_block_size + (compressed_position % storage_block_size)
        tl.store(
            slot_mapping_ptr + token_idx,
            tl.where(valid, slot, pad_slot),
            mask=store_mask,
        )


@triton.jit(do_not_specialize=["num_reqs"])
def _build_qsa_k_start_loc_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    k_start_loc_ptr,
    num_reqs,
    compress_ratio: tl.constexpr,
    REQUEST_SCAN_SIZE: tl.constexpr,
):
    requests = tl.arange(0, REQUEST_SCAN_SIZE)
    valid = requests < num_reqs
    q_start = tl.load(query_start_loc_ptr + requests, mask=valid, other=0).to(tl.int32)
    q_end = tl.load(query_start_loc_ptr + requests + 1, mask=valid, other=0).to(tl.int32)
    seq_len = tl.load(seq_lens_ptr + requests, mask=valid, other=0).to(tl.int32)
    q_len = q_end - q_start
    chunk_start = tl.maximum(seq_len - q_len, 0)
    safe_seq = tl.maximum(seq_len, 0)
    num_groups = (safe_seq // compress_ratio) - (chunk_start // compress_ratio)
    work_counts = tl.where(valid & (q_len > 0), tl.maximum(num_groups, 1), 0)
    work_ends = tl.cumsum(work_counts, axis=0)
    tl.store(k_start_loc_ptr, 0)
    tl.store(k_start_loc_ptr + 1 + requests, work_ends, mask=valid)


@triton.jit(do_not_specialize=["num_reqs", "max_num_work", "work_search_steps"])
def _build_qsa_k_work_metadata_kernel(
    k_start_loc_ptr,
    k_work_metadata_ptr,
    num_reqs,
    max_num_work,
    work_search_steps,
    WORK_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    work = pid * WORK_BLOCK_SIZE + tl.arange(0, WORK_BLOCK_SIZE)
    in_bounds = work < max_num_work
    total_work = tl.load(k_start_loc_ptr + num_reqs)
    active = in_bounds & (work < total_work)
    request = tl.zeros((WORK_BLOCK_SIZE,), dtype=tl.int32)
    # Binary search on k_start_loc in GM/UB via tl.load (avoids tl.gather miscompilation on Triton-Ascend).
    for step_idx in tl.range(0, work_search_steps):
        step = 1 << (work_search_steps - step_idx - 1)
        candidate = request + step
        valid_candidate = candidate < num_reqs
        candidate_start = tl.load(
            k_start_loc_ptr + candidate,
            mask=valid_candidate,
            other=total_work + 1,
        )
        advance = active & valid_candidate & (candidate_start <= work)
        request = tl.where(advance, candidate, request)

    owner_start = tl.load(k_start_loc_ptr + request, mask=active, other=0)
    work_in_request = work - owner_start
    tl.store(
        k_work_metadata_ptr + work * 2,
        tl.where(active, request, -1),
        mask=in_bounds,
    )
    tl.store(
        k_work_metadata_ptr + work * 2 + 1,
        tl.where(active, work_in_request, -1),
        mask=in_bounds,
    )


_K_START_LOC_SCRATCH: dict[tuple[torch.device, int], torch.Tensor] = {}


def _get_k_start_loc_scratch(device: torch.device, min_size: int) -> torch.Tensor:
    cap = max(257, 1 << int(math.ceil(math.log2(max(min_size, 2)))))
    key = (device, cap)
    buf = _K_START_LOC_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((cap,), dtype=torch.int32, device=device)
        _K_START_LOC_SCRATCH[key] = buf
    return buf


def build_qsa_metadata_ascend(
    common_attn_metadata: CommonAttentionMetadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    visible_blocks_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    request_capacity: int | None = None,
    fallback_fn: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build QSA indexer metadata on Ascend AIV without AICPU SearchSorted/MaskedFill."""
    from vllm_ascend.models.qwen4_exp.capabilities import use_fused_step_metadata

    device = token_to_req_buffer.device
    if not use_fused_step_metadata() or device.type != "npu" or not HAS_TRITON:
        if fallback_fn is not None:
            return fallback_fn(
                common_attn_metadata,
                token_to_req_buffer,
                logical_positions_buffer,
                visible_blocks_buffer,
                slot_mapping_buffer,
                storage_block_size=storage_block_size,
                compress_ratio=compress_ratio,
                circular_buffer_size=circular_buffer_size,
                k_work_metadata_buffer=k_work_metadata_buffer,
                request_capacity=request_capacity,
            )

    num_tokens = common_attn_metadata.num_actual_tokens
    num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
    token_to_req = token_to_req_buffer[:num_tokens]
    logical_positions = logical_positions_buffer[:num_tokens]
    visible_blocks = visible_blocks_buffer[:num_tokens]
    slot_mapping = slot_mapping_buffer[:num_tokens]
    num_reqs = common_attn_metadata.query_start_loc.shape[0] - 1
    assert num_reqs > 0

    if num_tokens > 0:
        block_table = common_attn_metadata.block_table_tensor
        num_search_steps = max(1, int(math.ceil(math.log2(max(num_reqs, 2)))))
        _build_qsa_token_metadata_kernel[(cdiv(num_tokens, 128),)](
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            common_attn_metadata.slot_mapping,
            block_table,
            token_to_req,
            logical_positions,
            visible_blocks,
            slot_mapping,
            block_table.stride(0),
            block_table.stride(1),
            num_reqs,
            num_mapped_tokens,
            num_tokens,
            num_search_steps,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            num_block_table_columns=block_table.shape[1],
            pad_slot=PAD_SLOT_ID,
            TOKEN_BLOCK_SIZE=128,
            num_warps=1,
        )
        if common_attn_metadata._token_to_req_indices_cache is None and num_tokens >= num_mapped_tokens:
            common_attn_metadata._token_to_req_indices_cache = token_to_req

    if circular_buffer_size == 0 and compress_ratio == 1:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]

    if k_work_metadata_buffer is not None and k_work_metadata_buffer.shape[0] > 0:
        cap = max(request_capacity or num_reqs, num_reqs)
        request_scan_size = max(16, 1 << int(math.ceil(math.log2(max(cap, 2)))))
        k_start_loc = _get_k_start_loc_scratch(device, num_reqs + 1)
        _build_qsa_k_start_loc_kernel[(1,)](
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            k_start_loc,
            num_reqs,
            compress_ratio=compress_ratio,
            REQUEST_SCAN_SIZE=request_scan_size,
            num_warps=1,
        )
        max_num_work = k_work_metadata_buffer.shape[0]
        work_search_steps = max(1, int(math.ceil(math.log2(max(num_reqs, 2)))))
        _build_qsa_k_work_metadata_kernel[(cdiv(max_num_work, 256),)](
            k_start_loc,
            k_work_metadata_buffer,
            num_reqs,
            max_num_work,
            work_search_steps,
            WORK_BLOCK_SIZE=256,
            num_warps=1,
        )

    return token_to_req, logical_positions, visible_blocks, slot_mapping


@triton.jit(do_not_specialize=["num_reqs", "num_rows"])
def _prepare_ple_ngram_context_kernel(
    idx_mapping_ptr,
    num_computed_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    context_ptr,
    all_tokens_stride_0,
    num_reqs,
    num_rows,
    eos_token_id,
    USE_SEGMENT_STARTS: tl.constexpr,
    CONTEXT_LEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    col_mask = cols < CONTEXT_LEN
    out_ptr = context_ptr + row * CONTEXT_LEN + cols
    if row >= num_reqs:
        tl.store(out_ptr, eos_token_id, mask=col_mask)
        return
    req = tl.load(idx_mapping_ptr + row).to(tl.int64)
    if USE_SEGMENT_STARTS:
        seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
        q_start = tl.load(query_start_loc_ptr + row).to(tl.int64)
        q_end = tl.load(query_start_loc_ptr + row + 1).to(tl.int64)
        start = seq_len - (q_end - q_start)
    else:
        start = tl.load(num_computed_ptr + req).to(tl.int64)
    offsets = cols.to(tl.int64) - CONTEXT_LEN
    token_pos = start + offsets
    valid = col_mask & (token_pos >= 0)
    safe_pos = tl.maximum(token_pos, 0)
    tok = tl.load(
        all_token_ids_ptr + req * all_tokens_stride_0 + safe_pos,
        mask=valid,
        other=eos_token_id,
    ).to(tl.int32)
    tl.store(out_ptr, tl.where(valid, tok, eos_token_id), mask=col_mask)


def prepare_ple_ngram_context_ascend(
    context: torch.Tensor,
    idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    *,
    num_reqs: int,
    eos_token_id: int,
    num_computed_tokens: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Populate PLE ngram_context without 2D advanced-indexing AICPU fallback."""
    num_rows, context_len = context.shape
    if num_rows == 0:
        return context
    use_segment_starts = seq_lens is not None and query_start_loc is not None
    if context.device.type == "npu" and HAS_TRITON:
        block_c = max(16, triton.next_power_of_2(context_len))
        _prepare_ple_ngram_context_kernel[(num_rows,)](
            idx_mapping,
            num_computed_tokens if num_computed_tokens is not None else idx_mapping,
            seq_lens if seq_lens is not None else idx_mapping,
            query_start_loc if query_start_loc is not None else idx_mapping,
            all_token_ids,
            context,
            all_token_ids.stride(0),
            num_reqs,
            num_rows,
            eos_token_id,
            USE_SEGMENT_STARTS=use_segment_starts,
            CONTEXT_LEN=context_len,
            BLOCK_C=block_c,
            num_warps=1,
        )
        return context

    # CPU / non-Triton exact 1D index_select fallback (also avoids 2D Index).
    context.fill_(eos_token_id)
    if num_reqs <= 0:
        return context
    reqs = idx_mapping[:num_reqs].to(torch.int64)
    if use_segment_starts:
        assert seq_lens is not None and query_start_loc is not None
        starts = (seq_lens[:num_reqs] - query_start_loc[: num_reqs + 1].diff()).to(torch.int64)
    else:
        assert num_computed_tokens is not None
        starts = num_computed_tokens.index_select(0, reqs).to(torch.int64)
    offsets = torch.arange(-context_len, 0, dtype=torch.int64, device=context.device)
    token_indices = starts.unsqueeze(1) + offsets.unsqueeze(0)
    valid = token_indices >= 0
    flat_idx = reqs.unsqueeze(1) * all_token_ids.stride(0) + token_indices.clamp_min(0)
    gathered = all_token_ids.reshape(-1).index_select(0, flat_idx.reshape(-1)).view(num_reqs, context_len)
    context[:num_reqs].copy_(torch.where(valid, gathered.to(context.dtype), eos_token_id))
    return context


@triton.jit(do_not_specialize=["rows", "requests_count", "max_groups"])
def _prepare_gbsa_visible_and_counts_kernel(
    positions_ptr,
    seq_lens_ptr,
    token_to_req_ptr,
    visible_ptr,
    sparse_count_ptr,
    position_stride,
    seq_len_stride,
    req_stride,
    rows,
    requests_count,
    max_groups,
    COMPRESS_RATIO: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < rows
    req = tl.load(token_to_req_ptr + offsets * req_stride, mask=mask, other=0).to(tl.int64)
    req = tl.where(req < 0, req + requests_count, req)
    safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(requests_count - 1, 0))
    pos = tl.load(positions_ptr + offsets * position_stride, mask=mask, other=-1).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + safe_req * seq_len_stride, mask=mask, other=0).to(tl.int64)
    vis = tl.minimum(tl.maximum(pos + 1, 0), tl.maximum(seq_len, 0)).to(tl.int32)
    cnt = tl.minimum(vis // COMPRESS_RATIO, max_groups)
    tl.store(visible_ptr + offsets, vis, mask=mask)
    for h in tl.static_range(KV_HEADS):
        tl.store(sparse_count_ptr + h * rows + offsets, cnt, mask=mask)


def prepare_gbsa_visible_and_counts(
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_out: torch.Tensor,
    sparse_count_out: torch.Tensor,
    *,
    rows: int,
    max_groups: int,
    compress_ratio: int,
    num_kv_heads: int,
) -> None:
    """Compute GBSA visible KV lengths and clamped group counts in one kernel."""
    if rows <= 0:
        return
    if logical_positions.device.type == "npu" and HAS_TRITON:
        block = 128
        _prepare_gbsa_visible_and_counts_kernel[(cdiv(rows, block),)](
            logical_positions,
            seq_lens,
            token_to_req,
            visible_out,
            sparse_count_out,
            logical_positions.stride(0),
            seq_lens.stride(0),
            token_to_req.stride(0),
            rows,
            seq_lens.shape[0],
            max_groups,
            COMPRESS_RATIO=compress_ratio,
            KV_HEADS=num_kv_heads,
            BLOCK=block,
            num_warps=1,
        )
        return

    req = token_to_req[:rows].to(torch.int64)
    pos = logical_positions[:rows]
    vis = torch.minimum(pos.add(1).clamp_min(0), seq_lens[req]).to(torch.int32)
    cnt = vis.floor_divide(compress_ratio).clamp_max(max_groups)
    visible_out[:rows].copy_(vis)
    sparse_count_out[:, :rows].copy_(cnt.unsqueeze(0).expand(num_kv_heads, -1))
