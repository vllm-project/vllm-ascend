# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Tree position correction and attention masks for speculative decoding."""

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


@triton.jit
def _prepare_tree_spec_pos_seq_lens_kernel(
    parents_by_req,
    counts_by_req,
    idx_mapping,
    query_start_loc,
    cu_num_logits,
    positions,
    parents,
    num_nodes,
    depths,
    BUDGET: tl.constexpr,
    BLOCK: tl.constexpr,
    JUMPS: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(idx_mapping + row)
    begin = tl.load(query_start_loc + row)
    end = tl.load(query_start_loc + row + 1)
    logits = tl.load(cu_num_logits + row + 1) - tl.load(cu_num_logits + row)
    # The root and drafts occupy the logit-producing tail of the query.
    width = tl.minimum(end - begin, logits)
    count = tl.minimum(tl.load(counts_by_req + req), tl.minimum(BUDGET, width - 1))
    count = tl.maximum(count, 0)
    tl.store(num_nodes + row, count)

    slot = tl.arange(0, BLOCK)
    node = slot + 1
    valid = slot < count
    parent = tl.load(parents_by_req + req * BUDGET + slot, valid, other=-1)
    # A missing proposal, padding or a non-preceding parent falls back to a chain.
    parent = tl.where((parent >= 0) & (parent < node), parent, slot)
    tl.store(parents + row * BUDGET + slot, parent, slot < BUDGET)

    # Each round doubles the distance covered towards the root. Root ID 0
    # has no column in the parent table and contributes zero to the depth.
    ancestor = parent
    depth = tl.full((BLOCK,), 1, tl.int32)
    for _ in tl.static_range(JUMPS):
        idx = tl.maximum(ancestor - 1, 0)
        depth += tl.where(ancestor > 0, tl.gather(depth, idx, 0), 0)
        ancestor = tl.where(ancestor > 0, tl.gather(ancestor, idx, 0), 0)
    tl.store(depths + row * BUDGET + slot, tl.where(valid, depth, node), slot < BUDGET)

    pos = positions + end - width + node
    linear = tl.load(pos, valid, other=0)
    tl.store(pos, linear + depth - node, valid)


class PrepareTreeSpecPositions(AscendTritonJitKernel[int]):
    """Correct RoPE in place and emit the batch's rootless parent, count and depth tables."""

    kernel = _prepare_tree_spec_pos_seq_lens_kernel

    def get_warmup_keys(self, budget: int) -> list[int]:
        return [budget]

    def warmup_inputs(self, compile_key: int) -> dict:
        i32 = TritonWarmupTensor(torch.int32)
        i64 = TritonWarmupTensor(torch.int64)
        table = TritonWarmupTensor(torch.int32, shape=(1, compile_key))
        return dict(
            parents_by_req=table,
            counts_by_req=i32,
            idx_mapping=i64,
            query_start_loc=i32,
            cu_num_logits=i32,
            positions=i64,
            parents=table,
            num_nodes=i32,
            depths=table,
        )

    @kernel_launcher
    def __call__(
        self,
        parents_by_req,
        counts_by_req,
        idx_mapping,
        query_start_loc,
        cu_num_logits,
        positions,
        parents,
        num_nodes,
        depths,
    ) -> LaunchSpec:
        budget = parents_by_req.shape[1]
        return (idx_mapping.shape[0],), {
            "BUDGET": budget,
            "BLOCK": max(32, triton.next_power_of_2(budget)),
            "JUMPS": (budget - 1).bit_length(),
        }


prepare_tree_spec_pos_seq_lens = PrepareTreeSpecPositions()


# Tree attention masks.
@triton.jit(do_not_specialize=["num_tree_mask_reqs", "query_len", "kv_len", "max_nodes"])
def tree_attention_mask_kernel(
    mask_ptr,  # [R, 1, Q, Kv] int8
    parents_ptr,  # [R, B] int32
    root_kv_positions_ptr,  # [R] int32
    num_tree_mask_reqs,
    query_len,
    kv_len,
    max_nodes,
    stride_mask_r,
    stride_mask_q,
    stride_mask_k,
    stride_parents_r,
    CAUSAL: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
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
    out_offs = req * stride_mask_r + q_offs[:, None] * stride_mask_q + k_offs[None, :] * stride_mask_k
    if CAUSAL:
        blocked = k_offs[None, :] > prev + q_offs[:, None]
        tl.store(mask_ptr + out_offs, blocked.to(tl.int8), mask=q_valid[:, None] & k_valid[None, :])
        return

    # Only tiles overlapping the draft need the parent walk. Prefix tiles
    # are visible to every query and the unused KV suffix stays masked.
    columns = k_offs - prev
    blocked = tl.full((BLOCK_Q, BLOCK_K), 1, tl.int8)
    blocked = tl.where(columns[None, :] <= 0, 0, blocked).to(tl.int8)
    if (pid_k * BLOCK_K <= prev + max_nodes) & ((pid_k + 1) * BLOCK_K > prev + 1):
        node = tl.where(q_valid & (q_offs <= max_nodes), q_offs, 0)
        while tl.max(node, 0) > 0:
            blocked = tl.where(node[:, None] == columns[None, :], 0, blocked).to(tl.int8)
            parent = tl.load(parents_ptr + req * stride_parents_r + node - 1, node > 0, other=0)
            node = tl.where((parent >= 0) & (parent < node), parent, 0)
    tl.store(mask_ptr + out_offs, blocked, mask=q_valid[:, None] & k_valid[None, :])


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def fill_tree_attention_mask_triton(
    attn_mask,
    tree_parents,
    root_kv_positions,
    *,
    causal: bool = False,
) -> None:
    """Fill [R, 1, Q, KV] in place, blocking 1 for invisible keys.

    Root positions count cached prefix tokens. Causal rows in mixed batches
    see that prefix and their query prefix, independent of the tree table. Tree rows see their ancestors and themselves.
    """
    num_tree_mask_reqs = root_kv_positions.shape[0]
    max_nodes = tree_parents.shape[-1]
    query_len = attn_mask.shape[2]
    kv_len = attn_mask.shape[3]
    # Bool view must share storage with attn_mask (in-place FIA mask).
    mask_i8 = attn_mask.view(torch.int8)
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
        tree_parents,
        prev,
        num_tree_mask_reqs,
        query_len,
        kv_len,
        max_nodes,
        mask_i8.stride(0),
        mask_i8.stride(2),
        mask_i8.stride(3),
        tree_parents.stride(0),
        CAUSAL=causal,
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
    )
