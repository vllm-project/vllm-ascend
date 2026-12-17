# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Input preparation, attention masks and KV transfers for tree speculative decoding."""

import math
from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


@triton.jit
def _prepare_tree_decode_inputs_kernel(
    # inputs (read-only)
    idx_mapping_ptr,  # [num_reqs] int64: batch_idx -> req_state_idx
    cu_num_logits_ptr,  # [num_reqs + 1] int32
    query_start_loc_ptr,  # [num_reqs + 1] int32
    num_computed_tokens_ptr,  # [num_req_states] req_states.num_computed_tokens.gpu
    prefill_len_ptr,  # [num_req_states] req_states.prefill_len.gpu
    last_sampled_tokens_ptr,  # [num_req_states] int32
    draft_tokens_ptr,  # [num_req_states, S] int32
    draft_tokens_stride,
    tree_depths_ptr,  # [num_req_states, S] int32
    tree_depths_stride,
    # outputs
    expanded_idx_mapping_ptr,  # [total_num_logits] int64
    expanded_local_pos_ptr,  # [total_num_logits] int32
    positions_ptr,  # [max_num_tokens] int64 (RoPE, depth-based)
    kv_cache_positions_ptr,  # [max_num_tokens] int64 (unique KV token index)
    seq_lens_ptr,  # [max_num_reqs] int32
    input_ids_ptr,  # [max_num_tokens] int32
    logits_indices_ptr,  # [total_num_logits] int64
    max_num_reqs,
    NUM_NEW_SAMPLED_TOKENS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req_id = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_id == num_reqs:
        # Pad unused seq_lens as 0 for full CUDA graphs (same as the
        # standalone prepare kernels).
        for i in tl.range(num_reqs, max_num_reqs, 1024):
            block = i + tl.arange(0, 1024)
            tl.store(seq_lens_ptr + block, 0, mask=block < max_num_reqs)
        return

    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    start = tl.load(query_start_loc_ptr + req_id)
    end = tl.load(query_start_loc_ptr + req_id + 1)
    query_len = end - start

    # ---- _prepare_tree_spec_pos_seq_lens_kernel body (decode branch) ----
    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)
    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + req_id, seq_len)

    # RoPE: root at num_computed; drafts use tree depth (siblings may share).
    # KV slots: unique token index so reshape_and_cache does not collide.
    tl.store(positions_ptr + start, num_computed_tokens)
    tl.store(kv_cache_positions_ptr + start, num_computed_tokens)
    for i in tl.range(1, query_len, BLOCK_T):
        block = i + tl.arange(0, BLOCK_T)
        mask = block < query_len
        depth = tl.load(tree_depths_ptr + req_state_idx * tree_depths_stride + block - 1, mask=mask)
        tl.store(positions_ptr + start + block, depth + num_computed_tokens, mask=mask)
        tl.store(kv_cache_positions_ptr + start + block, num_computed_tokens + block, mask=mask)

    # ---- _expand_idx_mapping_kernel body ----
    logits_start = tl.load(cu_num_logits_ptr + req_id)
    logits_end = tl.load(cu_num_logits_ptr + req_id + 1)
    num_logits = logits_end - logits_start
    for i in tl.range(0, num_logits, BLOCK_T):
        block = i + tl.arange(0, BLOCK_T)
        mask = block < num_logits
        tl.store(expanded_idx_mapping_ptr + logits_start + block, req_state_idx, mask=mask)
        tl.store(expanded_local_pos_ptr + logits_start + block, block, mask=mask)

    # ---- _combine_sampled_and_draft_tokens_kernel body ----
    # Logits indices: always written, even for prefill-like rows (the
    # standalone kernel writes them before the prefill early-out).
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    token_logits_start = end - num_logits
    for i in tl.range(0, num_logits, BLOCK_T):
        block = i + tl.arange(0, BLOCK_T)
        mask = block < num_logits
        tl.store(logits_indices_ptr + logits_start + block, token_logits_start + block, mask=mask)

    if seq_len > prefill_len:
        # Keep prompt-tail slots intact; only rewrite generated-token slots.
        first_logit_seq_pos = seq_len - num_logits
        if NUM_NEW_SAMPLED_TOKENS > 0 and first_logit_seq_pos >= prefill_len:
            # Write the last sampled token ID to input_ids.
            last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
            tl.store(input_ids_ptr + token_logits_start, last_token_id)

        num_draft_tokens = num_logits - NUM_NEW_SAMPLED_TOKENS
        if num_draft_tokens > 0:
            for i in tl.range(0, num_draft_tokens, BLOCK_T):
                block = i + tl.arange(0, BLOCK_T)
                mask = block < num_draft_tokens
                draft_tokens = tl.load(draft_tokens_ptr + req_state_idx * draft_tokens_stride + block, mask=mask)
                tl.store(input_ids_ptr + end - num_draft_tokens + block, draft_tokens, mask=mask)


class PrepareTreeDecodeInputsKernel(AscendTritonJitKernel["PrepareTreeDecodeInputsKernel.CompileKey"]):
    kernel = _prepare_tree_decode_inputs_kernel

    @dataclass(frozen=True)
    class CompileKey:
        draft_tokens_stride: int
        tree_depths_stride: int
        max_num_reqs: int
        num_new_sampled_tokens: int
        block_t: int

    def get_warmup_keys(
        self, draft_tokens_stride, tree_depths_stride, max_num_reqs, num_new_sampled_tokens, block_t
    ) -> list[CompileKey]:
        return [self.CompileKey(draft_tokens_stride, tree_depths_stride, max_num_reqs, num_new_sampled_tokens, block_t)]

    def warmup_inputs(self, compile_key: CompileKey) -> dict:
        i32 = TritonWarmupTensor(torch.int32)
        i64 = TritonWarmupTensor(torch.int64)
        return dict(
            idx_mapping_ptr=i64,
            cu_num_logits_ptr=i32,
            query_start_loc_ptr=i32,
            num_computed_tokens_ptr=i32,
            prefill_len_ptr=i32,
            last_sampled_tokens_ptr=i32,
            draft_tokens_ptr=i32,
            draft_tokens_stride=compile_key.draft_tokens_stride,
            tree_depths_ptr=i32,
            tree_depths_stride=compile_key.tree_depths_stride,
            expanded_idx_mapping_ptr=i64,
            expanded_local_pos_ptr=i32,
            positions_ptr=i64,
            kv_cache_positions_ptr=i64,
            seq_lens_ptr=i32,
            input_ids_ptr=i32,
            logits_indices_ptr=i64,
            max_num_reqs=compile_key.max_num_reqs,
            NUM_NEW_SAMPLED_TOKENS=compile_key.num_new_sampled_tokens,
            BLOCK_T=compile_key.block_t,
        )

    @kernel_launcher
    def __call__(
        self,
        idx_mapping_ptr,
        cu_num_logits_ptr,
        query_start_loc_ptr,
        num_computed_tokens_ptr,
        prefill_len_ptr,
        last_sampled_tokens_ptr,
        draft_tokens_ptr,
        draft_tokens_stride: int,
        tree_depths_ptr,
        tree_depths_stride: int,
        expanded_idx_mapping_ptr,
        expanded_local_pos_ptr,
        positions_ptr,
        kv_cache_positions_ptr,
        seq_lens_ptr,
        input_ids_ptr,
        logits_indices_ptr,
        max_num_reqs: int,
        NUM_NEW_SAMPLED_TOKENS: int,
        BLOCK_T: int,
    ) -> LaunchSpec:
        return (idx_mapping_ptr.shape[0] + 1,), {}


fused_tree_spec_prep = PrepareTreeDecodeInputsKernel()


def prepare_tree_decode_inputs(
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    tree_depths: torch.Tensor,
    positions: torch.Tensor,
    kv_cache_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    input_ids: torch.Tensor,
    total_num_logits: int,
    num_new_sampled_tokens: int,
    block_t: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch the fused prep kernel; return (expanded_idx_mapping,
    expanded_local_pos, logits_indices) — the same fresh outputs the
    standalone kernels would have produced."""
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(total_num_logits, dtype=torch.int32, device=idx_mapping.device)
    logits_indices = torch.empty(total_num_logits, dtype=torch.int64, device=input_ids.device)
    fused_tree_spec_prep(
        idx_mapping,
        cu_num_logits,
        query_start_loc,
        num_computed_tokens,
        prefill_len,
        last_sampled_tokens,
        draft_tokens,
        draft_tokens.stride(0),
        tree_depths,
        tree_depths.stride(0),
        expanded_idx_mapping,
        expanded_local_pos,
        positions,
        kv_cache_positions,
        seq_lens,
        input_ids,
        logits_indices,
        seq_lens.shape[0],
        NUM_NEW_SAMPLED_TOKENS=num_new_sampled_tokens,
        BLOCK_T=block_t,
    )
    return expanded_idx_mapping, expanded_local_pos, logits_indices


@triton.jit
def _prepare_tree_spec_pos_seq_lens_kernel(
    pos_ptr,
    kv_cache_positions_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    is_prefilling_ptr,
    num_computed_tokens_ptr,
    tree_depths_ptr,
    tree_depths_stride,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    req_id = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_id == num_reqs:
        # Pad unused seq_lens as 0 for full CUDA graphs.
        for i in tl.range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)

    start = tl.load(query_start_loc_ptr + req_id)
    end = tl.load(query_start_loc_ptr + req_id + 1)
    query_len = end - start

    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + req_id, seq_len)

    is_prefill = tl.load(is_prefilling_ptr + req_id).to(tl.int32)
    if is_prefill == 1:
        for i in tl.range(0, query_len, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < query_len
            linear = num_computed_tokens + block
            tl.store(pos_ptr + start + block, linear, mask=mask)
            tl.store(kv_cache_positions_ptr + start + block, linear, mask=mask)
        return

    # RoPE: root at num_computed; drafts use tree depth (siblings may share).
    # KV slots: unique token index so reshape_and_cache does not collide.
    tl.store(pos_ptr + start, num_computed_tokens)
    tl.store(kv_cache_positions_ptr + start, num_computed_tokens)
    for i in tl.range(1, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        depth = tl.load(tree_depths_ptr + req_state_idx * tree_depths_stride + block - 1, mask=mask)
        rope_pos = depth + num_computed_tokens
        kv_cache_positions = num_computed_tokens + block
        tl.store(pos_ptr + start + block, rope_pos, mask=mask)
        tl.store(kv_cache_positions_ptr + start + block, kv_cache_positions, mask=mask)


def prepare_tree_spec_pos_seq_lens(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    is_prefilling: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    tree_depths: torch.Tensor,
    pos: torch.Tensor,
    kv_cache_positions: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    """Fill RoPE ``pos`` and unique KV ``kv_cache_positions`` on device."""
    num_reqs = idx_mapping.shape[0]
    _prepare_tree_spec_pos_seq_lens_kernel[(num_reqs + 1,)](
        pos,
        kv_cache_positions,
        seq_lens,
        idx_mapping,
        query_start_loc,
        is_prefilling,
        num_computed_tokens,
        tree_depths,
        tree_depths.stride(0),
        seq_lens.shape[0],
        BLOCK_SIZE=1024,
    )


# Tree attention masks.
@triton.jit(do_not_specialize=["num_tree_mask_reqs", "query_len", "kv_len", "max_nodes"])
def tree_attention_mask_kernel(
    mask_ptr,  # [R, 1, Q, Kv] int8
    visibility_ptr,  # [R, B, B] int8
    root_kv_positions_ptr,  # [R] int32
    num_tree_mask_reqs,
    query_len,
    kv_len,
    max_nodes,
    stride_mask_r,
    stride_mask_q,
    stride_mask_k,
    stride_vis_r,
    stride_vis_i,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 3D grid (q_block, k_block, req): each program fills one BLOCK_Q x BLOCK_K
    # tile of the per-request [Q, Kv] mask. This replaces the scalar Q*Kv double
    # loop (one int8 op per element, fully serial inside each program) with a
    # handful of vectorized 2D load/where/store block ops, and exposes
    # parallelism across the K-tile axis as well as the request axis instead of
    # only grid-striding over requests. The produced mask values are bit-ident
    # to the scalar reference (committed KV -> 0; draft k>prev visible iff
    # visibility[req, q-1, k-prev-1] != 0), so acceptance length is unchanged.
    pid_q = tl.program_id(0)
    pid_k = tl.program_id(1)
    req = tl.program_id(2)
    if req >= num_tree_mask_reqs:
        return

    prev = tl.load(root_kv_positions_ptr + req)

    q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)  # [BQ]
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)  # [BK]
    q_valid = q_offs < query_len
    k_valid = k_offs < kv_len

    # Default: masked out (1). Committed KV (k <= prev) is always visible (0).
    result = tl.full([BLOCK_Q, BLOCK_K], 1, tl.int8)
    result = tl.where(k_offs[None, :] <= prev, 0, result)

    # Draft columns k > prev  ->  draft_col = k - prev - 1, valid in [0, max_nodes).
    draft_col = k_offs - prev - 1
    col_in_range = (draft_col >= 0) & (draft_col < max_nodes)
    draft_col_safe = tl.where(col_in_range, draft_col, 0)

    # visibility[req, q-1, draft_col] is read only for query rows q >= 1.
    vis_q = q_offs - 1
    q_can_draft = (q_offs >= 1) & q_valid
    vis_q_safe = tl.where(q_can_draft, vis_q, 0)

    in_draft = q_can_draft[:, None] & col_in_range[None, :] & k_valid[None, :]

    vis = tl.load(
        visibility_ptr + req * stride_vis_r + vis_q_safe[:, None] * stride_vis_i + draft_col_safe[None, :],
        mask=in_draft,
        other=0,
    )  # [BQ, BK] int8

    # vis != 0 -> can attend -> 0 ; vis == 0 -> masked -> 1
    result = tl.where(in_draft & (vis != 0), 0, result)
    result = tl.where(in_draft & (vis == 0), 1, result)

    out_offs = req * stride_mask_r + q_offs[:, None] * stride_mask_q + k_offs[None, :] * stride_mask_k
    tl.store(mask_ptr + out_offs, result, mask=q_valid[:, None] & k_valid[None, :])


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def fill_tree_attention_mask_triton(
    attn_mask,
    tree_visibility,
    root_kv_positions,
) -> None:
    import torch

    num_tree_mask_reqs = root_kv_positions.shape[0]
    max_nodes = tree_visibility.shape[-1]
    query_len = attn_mask.shape[2]
    kv_len = attn_mask.shape[3]
    # Bool view must share storage with attn_mask (in-place FIA mask).
    mask_i8 = attn_mask.view(torch.int8)
    vis_i8 = tree_visibility.to(torch.int8).contiguous()
    prev = root_kv_positions.to(torch.int32).contiguous()

    # Tile the (Q, Kv) plane. query_len is ~max_nodes+1 (typically 64-ish) so a
    # single 64-wide Q block covers it; kv_len is align_up(...,128) so 128-wide
    # K blocks divide evenly. Both are powers of two (tl.arange requirement).
    BLOCK_Q = 64
    BLOCK_K = 128
    grid = (
        max(_cdiv(query_len, BLOCK_Q), 1),
        max(_cdiv(kv_len, BLOCK_K), 1),
        num_tree_mask_reqs,
    )
    tree_attention_mask_kernel[grid](
        mask_i8,
        vis_i8,
        prev,
        num_tree_mask_reqs,
        query_len,
        kv_len,
        max_nodes,
        mask_i8.stride(0),
        mask_i8.stride(2),
        mask_i8.stride(3),
        vis_i8.stride(0),
        vis_i8.stride(1),
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
    )


# Bounded tree KV transfers over caches with padded physical page strides.
@triton.jit
def _gather_tree_cache_rows_kernel(
    cache_ptr,
    indices_ptr,
    output_ptr,
    index_stride_row,
    index_stride_axis,
    CACHE_STRIDES: tl.constexpr,
    CACHE_SIZES: tl.constexpr,
    ROW_ELEMENTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = tl.full((), 0, tl.int64)
    valid = tl.full((), True, tl.int1)
    for axis in tl.static_range(len(CACHE_STRIDES)):
        index = tl.load(indices_ptr + row * index_stride_row + axis * index_stride_axis).to(tl.int64)
        valid = valid & (index >= 0) & (index < CACHE_SIZES[axis])
        base += index * CACHE_STRIDES[axis]
    values = tl.load(cache_ptr + base + offsets, mask=valid & (offsets < ROW_ELEMENTS), other=0)
    tl.store(output_ptr + row * ROW_ELEMENTS + offsets, values, mask=offsets < ROW_ELEMENTS)


def _validate_tree_cache_rows(cache, indices, rows):
    if indices.ndim != 2 or not 0 < indices.shape[1] < cache.ndim:
        raise ValueError("indices must have shape [rows, indexed cache dimensions]")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must have int32 or int64 dtype")
    dimensions = indices.shape[1]
    expected = (indices.shape[0], *cache.shape[dimensions:])
    if rows.shape != expected:
        raise ValueError(f"rows must have shape {expected}, got {tuple(rows.shape)}")
    if rows.dtype != cache.dtype or rows.device != cache.device or indices.device != cache.device:
        raise ValueError("cache, indices and rows must have matching devices and payload dtypes")
    if not rows.is_contiguous() or not cache[(0,) * dimensions].is_contiguous():
        raise ValueError("cache inner dimensions and transfer rows must be contiguous")
    return dimensions, math.prod(cache.shape[dimensions:])


def gather_tree_cache_rows(cache: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> None:
    """Read selected rows directly, without materializing the full cache.

    Only indexed outer dimensions may have physical padding. Invalid indices
    produce zero rows; no invalid address is read. The caller owns dense output
    storage so graph capture and parameter updates can retain its address.
    """
    dimensions, row_elements = _validate_tree_cache_rows(cache, indices, out)
    if indices.shape[0] == 0 or row_elements == 0:
        return
    block_size = 1024
    _gather_tree_cache_rows_kernel[(triton.cdiv(row_elements, block_size), indices.shape[0])](
        cache,
        indices,
        out,
        indices.stride(0),
        indices.stride(1),
        CACHE_STRIDES=tuple(cache.stride()[:dimensions]),
        CACHE_SIZES=tuple(cache.shape[:dimensions]),
        ROW_ELEMENTS=row_elements,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
