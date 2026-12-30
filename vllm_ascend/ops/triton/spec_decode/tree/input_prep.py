# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Prepare tree token IDs, linear positions and request mappings."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.block_table import _load_ptr

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.block_table import AscendBlockTables


# TODO(vllm-project/vllm#71940): Use upstream preparation when it fuses the decode helpers and linear KV slots.
@triton.jit
def _prepare_linear_decode_inputs_kernel(
    # inputs (read-only)
    idx_mapping_ptr,  # [num_reqs] int64: batch_idx -> req_state_idx
    cu_num_logits_ptr,  # [num_reqs + 1] int32
    query_start_loc_ptr,  # [num_reqs + 1] int32
    num_computed_tokens_ptr,  # [num_req_states] req_states.num_computed_tokens.gpu
    prefill_len_ptr,  # [num_req_states] req_states.prefill_len.gpu
    last_sampled_tokens_ptr,  # [num_req_states, 1] int64
    draft_tokens_ptr,  # [num_req_states, S] int64
    draft_tokens_stride,
    # outputs
    expanded_idx_mapping_ptr,  # [total_num_logits] int64
    expanded_local_pos_ptr,  # [total_num_logits] int32
    positions_ptr,  # [max_num_tokens] int64 (linear, before RoPE remapping)
    seq_lens_ptr,  # [max_num_reqs] int32
    input_ids_ptr,  # [max_num_tokens] int32
    logits_indices_ptr,  # [total_num_logits] int64
    max_num_reqs,
    table_ptrs,
    table_strides_ptr,
    slot_mappings_ptr,
    NUM_GROUPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SLOT_CAPACITY: tl.constexpr,
    PAD_ID: tl.constexpr,
    NUM_NEW_SAMPLED_TOKENS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req_id = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_id == num_reqs:
        # Pad unused seq_lens as 0 for full graphs (same as the
        # standalone prepare kernels).
        for i in tl.range(num_reqs, max_num_reqs, 1024):
            block = i + tl.arange(0, 1024)
            tl.store(seq_lens_ptr + block, 0, mask=block < max_num_reqs)
        if NUM_GROUPS > 0:
            # A smaller batch must clear stale slots across the entire graph buffer.
            live = tl.load(query_start_loc_ptr + num_reqs)
            for i in tl.range(live, SLOT_CAPACITY, 1024):
                tail = i + tl.arange(0, 1024)
                for group in tl.static_range(NUM_GROUPS):
                    tl.store(slot_mappings_ptr + group * SLOT_CAPACITY + tail, PAD_ID, tail < SLOT_CAPACITY)
        return

    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    start = tl.load(query_start_loc_ptr + req_id)
    end = tl.load(query_start_loc_ptr + req_id + 1)
    query_len = end - start

    if NUM_GROUPS > 0:
        # Dummy rows have no request state or physical KV pages.
        if req_state_idx < 0:
            tl.store(seq_lens_ptr + req_id, 0)
            for i in tl.range(start, end, BLOCK_T):
                offsets = i + tl.arange(0, BLOCK_T)
                for group in tl.static_range(NUM_GROUPS):
                    tl.store(slot_mappings_ptr + group * SLOT_CAPACITY + offsets, PAD_ID, offsets < end)
            return

    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)
    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + req_id, seq_len)

    # Slot mapping consumes linear positions before the parent pass applies RoPE.
    for i in tl.range(0, query_len, BLOCK_T):
        block = i + tl.arange(0, BLOCK_T)
        tl.store(positions_ptr + start + block, num_computed_tokens + block, mask=block < query_len)
        if NUM_GROUPS > 0:
            # Each tile spans at most two pages. Look up both physical IDs
            # independently, clamping the last lookup to the live query.
            page = (num_computed_tokens + i) // PAGE_SIZE
            last_page = (num_computed_tokens + tl.minimum(i + BLOCK_T, query_len) - 1) // PAGE_SIZE
            offset = num_computed_tokens + block - page * PAGE_SIZE
            for group in tl.static_range(NUM_GROUPS):
                table = _load_ptr(table_ptrs + group, tl.int32)
                row = table + req_state_idx * tl.load(table_strides_ptr + group)
                first = tl.load(row + page)
                second = tl.load(row + last_page)
                # Offsets on the second page still include one page of displacement.
                base = tl.where(offset < PAGE_SIZE, first, second - 1)
                slots = slot_mappings_ptr + group * SLOT_CAPACITY + start
                tl.store(slots + block, base * PAGE_SIZE + offset, mask=block < query_len)

    # Expand the batch mapping once per logit.
    logits_start = tl.load(cu_num_logits_ptr + req_id)
    logits_end = tl.load(cu_num_logits_ptr + req_id + 1)
    num_logits = logits_end - logits_start
    for i in tl.range(0, num_logits, BLOCK_T):
        block = i + tl.arange(0, BLOCK_T)
        mask = block < num_logits
        tl.store(expanded_idx_mapping_ptr + logits_start + block, req_state_idx, mask=mask)
        tl.store(expanded_local_pos_ptr + logits_start + block, block, mask=mask)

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


class PrepareLinearDecodeInputsKernel(AscendTritonJitKernel["PrepareLinearDecodeInputsKernel.CompileKey"]):
    kernel = _prepare_linear_decode_inputs_kernel
    # Warmup and runtime already supply the kernel's named arguments.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        draft_tokens_stride: int
        max_num_reqs: int
        num_new_sampled_tokens: int
        block_t: int
        slot_layout: tuple[int, int, int]

    def get_warmup_keys(
        self, draft_tokens_stride, max_num_reqs, num_new_sampled_tokens, block_t, slot_layout
    ) -> list[CompileKey]:
        return [self.CompileKey(draft_tokens_stride, max_num_reqs, num_new_sampled_tokens, block_t, slot_layout)]

    def warmup_inputs(self, compile_key: CompileKey) -> dict:
        i32 = TritonWarmupTensor(torch.int32)
        i64 = TritonWarmupTensor(torch.int64)
        groups, page_size, capacity = compile_key.slot_layout
        return dict(
            idx_mapping_ptr=i64,
            cu_num_logits_ptr=i32,
            query_start_loc_ptr=i32,
            num_computed_tokens_ptr=i32,
            prefill_len_ptr=i32,
            last_sampled_tokens_ptr=i64,
            draft_tokens_ptr=i64,
            draft_tokens_stride=compile_key.draft_tokens_stride,
            expanded_idx_mapping_ptr=i64,
            expanded_local_pos_ptr=i32,
            positions_ptr=i64,
            seq_lens_ptr=i32,
            input_ids_ptr=i32,
            logits_indices_ptr=i64,
            max_num_reqs=compile_key.max_num_reqs,
            table_ptrs=TritonWarmupTensor(torch.uint64) if groups else None,
            table_strides_ptr=i64 if groups else None,
            slot_mappings_ptr=i32 if groups else None,
            NUM_GROUPS=groups,
            PAGE_SIZE=page_size,
            SLOT_CAPACITY=capacity,
            PAD_ID=PAD_SLOT_ID,
            NUM_NEW_SAMPLED_TOKENS=compile_key.num_new_sampled_tokens,
            BLOCK_T=compile_key.block_t,
        )

    @kernel_launcher
    def __call__(self, **inputs) -> LaunchSpec:
        return (inputs["idx_mapping_ptr"].shape[0] + 1,), inputs


fused_linear_spec_prep = PrepareLinearDecodeInputsKernel()


def slot_layout(tables: "AscendBlockTables | None") -> tuple[int, int, int]:
    """Return the group count, common manager page size and persistent row capacity."""
    if tables is None:
        return 0, 1, 0
    return tables.num_kv_cache_groups, tables.block_sizes[0], tables.slot_mappings.shape[1]


def prepare_linear_decode_inputs(
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    input_ids: torch.Tensor,
    total_num_logits: int,
    num_new_sampled_tokens: int,
    block_t: int,
    slot_tables: "AscendBlockTables | None" = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand live decode requests and write positions, lengths, IDs and optional KV slots in place."""
    if slot_tables is not None and not slot_tables.supports_tree_slot_fusion(block_t):
        raise ValueError("Tree slot fusion requires unsharded token tables with compatible page and tile sizes")
    groups, page_size, capacity = slot_layout(slot_tables)
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(total_num_logits, dtype=torch.int32, device=idx_mapping.device)
    logits_indices = torch.empty(total_num_logits, dtype=torch.int64, device=input_ids.device)
    fused_linear_spec_prep(
        idx_mapping_ptr=idx_mapping,
        cu_num_logits_ptr=cu_num_logits,
        query_start_loc_ptr=query_start_loc,
        num_computed_tokens_ptr=num_computed_tokens,
        prefill_len_ptr=prefill_len,
        last_sampled_tokens_ptr=last_sampled_tokens,
        draft_tokens_ptr=draft_tokens,
        draft_tokens_stride=draft_tokens.stride(0),
        expanded_idx_mapping_ptr=expanded_idx_mapping,
        expanded_local_pos_ptr=expanded_local_pos,
        positions_ptr=positions,
        seq_lens_ptr=seq_lens,
        input_ids_ptr=input_ids,
        logits_indices_ptr=logits_indices,
        max_num_reqs=seq_lens.shape[0],
        table_ptrs=slot_tables.block_table_ptrs if slot_tables is not None else None,
        table_strides_ptr=slot_tables.block_table_strides if slot_tables is not None else None,
        slot_mappings_ptr=slot_tables.slot_mappings if slot_tables is not None else None,
        NUM_GROUPS=groups,
        PAGE_SIZE=page_size,
        SLOT_CAPACITY=capacity,
        PAD_ID=PAD_SLOT_ID,
        NUM_NEW_SAMPLED_TOKENS=num_new_sampled_tokens,
        BLOCK_T=block_t,
    )
    return expanded_idx_mapping, expanded_local_pos, logits_indices
