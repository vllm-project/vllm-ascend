# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused QSA indexer metadata construction for Ascend.

The upstream builder emits four per-token tensors from one Triton launch on
CUDA. Its kernel also writes the AMD pre-compression work list and uses CUDA
PDL intrinsics; Ascend compresses QSA groups directly from per-token metadata
so the work list is never read, and PDL has no NPU equivalent. The kernel here
produces the four tensors the Ascend indexer consumes in a single launch,
replacing the ~25 small Torch ops of ``_build_qsa_metadata_torch``.

See ``docs/qsa_metadata.md`` for the operator description.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

# One program builds one token tile. The tile is small because the per-token
# work is scalar index arithmetic, and a decode step only has a few tokens.
_TOKEN_BLOCK_SIZE = 128


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_mapped_tokens",
        "num_tokens",
        "num_search_steps",
        "search_stride",
    ]
)
def _build_qsa_metadata_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    common_slot_mapping_ptr,
    block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    visible_blocks_ptr,
    slot_mapping_ptr,
    block_table_stride_0,
    block_table_stride_1,
    num_reqs,
    num_mapped_tokens,
    num_tokens,
    num_search_steps,
    search_stride,
    storage_block_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    circular_buffer_size: tl.constexpr,
    num_block_table_columns: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    store_mask = token_idx < num_tokens
    # Triton-Ascend can validate addresses before applying a mask, so every
    # lane uses an in-bounds address even when its result is discarded.
    token_slot = tl.minimum(token_idx, num_tokens - 1)
    mapped = token_idx < num_mapped_tokens
    search_token = tl.minimum(token_idx, num_mapped_tokens - 1)

    # The last query start at or before a token names its request. The
    # descending binary search visits at most ceil(log2(num_reqs)) steps while
    # every runtime scalar is do_not_specialize, so each cache owner compiles
    # one kernel variant regardless of the live batch.
    request = tl.zeros((TOKEN_BLOCK_SIZE,), tl.int32)
    stride = search_stride
    for _ in tl.range(0, num_search_steps):
        candidate = request + stride
        valid_candidate = candidate < num_reqs
        # query_start_loc has num_reqs + 1 entries; clamp the masked lane to the
        # terminal offset so Triton-Ascend never sees an out-of-range address.
        safe_candidate = tl.minimum(candidate, num_reqs)
        candidate_start = tl.load(
            query_start_loc_ptr + safe_candidate,
            mask=valid_candidate,
            other=num_mapped_tokens + 1,
        ).to(tl.int32)
        advance = valid_candidate & (candidate_start <= search_token)
        request = tl.where(advance, candidate, request)
        stride = stride // 2
    request = tl.minimum(tl.maximum(request, 0), num_reqs - 1)

    query_start = tl.load(query_start_loc_ptr + request, mask=mapped, other=0).to(tl.int32)
    query_end = tl.load(query_start_loc_ptr + request + 1, mask=mapped, other=0).to(tl.int32)
    seq_len = tl.load(seq_lens_ptr + request, mask=mapped, other=0).to(tl.int32)
    logical_position = seq_len - (query_end - query_start) + token_idx - query_start
    logical_position = tl.where(mapped, logical_position, -1)

    tl.store(
        token_to_req_ptr + token_slot,
        tl.where(mapped, request, 0),
        mask=store_mask,
    )
    tl.store(
        logical_positions_ptr + token_slot,
        logical_position.to(tl.int64),
        mask=store_mask,
    )
    # Complete compression groups visible to each query, clamped to the
    # request's own length. Unmapped rows keep logical position -1 and fall out
    # as zero.
    visible_blocks = tl.maximum(
        0,
        tl.minimum(
            (logical_position + 1) // compress_ratio,
            seq_len // compress_ratio,
        ),
    ).to(tl.int32)
    tl.store(visible_blocks_ptr + token_slot, visible_blocks, mask=store_mask)

    # circular_buffer_size is constexpr, so each cache owner compiles out the
    # other owner's slot-mapping rule. A zero-width block table has no physical
    # block to load; skip the load entirely and emit PAD slots.
    if circular_buffer_size > 0:
        if num_block_table_columns > 0:
            clamped_position = tl.maximum(logical_position, 0)
            valid = mapped & (logical_position >= 0) & (token_idx + circular_buffer_size >= query_end)
            physical_block = tl.load(
                block_table_ptr + request * block_table_stride_0,
                mask=valid,
                other=-1,
            ).to(tl.int32)
            # Dummy and padding requests own no ring and sit on the null block,
            # which must never be written.
            valid &= physical_block > 0
            slot = physical_block * circular_buffer_size + clamped_position % circular_buffer_size
            tl.store(
                slot_mapping_ptr + token_slot,
                tl.where(valid, slot, -1).to(tl.int64),
                mask=store_mask,
            )
        else:
            tl.store(
                slot_mapping_ptr + token_slot,
                tl.full((TOKEN_BLOCK_SIZE,), -1, tl.int64),
                mask=store_mask,
            )
    elif compress_ratio != 1:
        if num_block_table_columns > 0:
            compressed_position = tl.maximum(logical_position, 0) // compress_ratio
            logical_block = compressed_position // storage_block_size
            valid = (
                mapped
                & (logical_position >= 0)
                & ((logical_position + 1) % compress_ratio == 0)
                & (logical_block < num_block_table_columns)
            )
            safe_block = tl.minimum(logical_block, num_block_table_columns - 1)
            physical_block = tl.load(
                block_table_ptr + request * block_table_stride_0 + safe_block * block_table_stride_1,
                mask=valid,
                other=-1,
            ).to(tl.int32)
            valid &= physical_block >= 0
            # The main cache writes a token only when its own slot is live.
            valid &= tl.load(common_slot_mapping_ptr + token_slot, mask=mapped, other=-1) >= 0
            slot = physical_block * storage_block_size + compressed_position % storage_block_size
            tl.store(
                slot_mapping_ptr + token_slot,
                tl.where(valid, slot, -1).to(tl.int64),
                mask=store_mask,
            )
        else:
            tl.store(
                slot_mapping_ptr + token_slot,
                tl.full((TOKEN_BLOCK_SIZE,), -1, tl.int64),
                mask=store_mask,
            )


def build_qsa_metadata_npu(
    common_attn_metadata,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the per-token QSA indexer metadata with one NPU kernel launch.

    Replacement for ``vllm.models.qwen4_exp.common.qsa_indexer``'s
    ``build_qsa_metadata``. The four returned tensors are views of the caller's
    buffers. The Ascend metadata builder drops the AMD pre-compression work-list
    argument before calling this function and publishes an empty
    ``k_work_metadata`` field; a direct caller may still pass a buffer for
    signature compatibility, but it is ignored. Ascend has no consumer for the
    work list and compresses groups from the per-token tensors in
    ``qsa_compress_groups_with_ratio``. Falls back to the upstream Torch builder
    off NPU.
    """
    num_tokens = common_attn_metadata.num_actual_tokens
    num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
    token_to_req = token_to_req_buffer[:num_tokens]
    logical_positions = logical_positions_buffer[:num_tokens]
    visible_blocks = visible_blocks_buffer[:num_tokens]
    slot_mapping = slot_mapping_buffer[:num_tokens]
    if compress_ratio == 1 and circular_buffer_size == 0:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
    if num_tokens == 0:
        if common_attn_metadata._token_to_req_indices_cache is None:
            common_attn_metadata._token_to_req_indices_cache = token_to_req
        return token_to_req, logical_positions, visible_blocks, slot_mapping
    if not HAS_TRITON or token_to_req.device.type != "npu":
        from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch

        return _build_qsa_metadata_torch(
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

    query_start_loc = common_attn_metadata.query_start_loc
    num_reqs = query_start_loc.shape[0] - 1
    if num_reqs <= 0:
        raise ValueError("QSA metadata requires at least one request")
    block_table = common_attn_metadata.block_table_tensor
    # ceil(log2(num_reqs)) descending search steps, starting at the largest
    # power of two below that count.
    num_search_steps = (num_reqs - 1).bit_length()
    search_stride = 1 << max(num_search_steps - 1, 0)
    _build_qsa_metadata_kernel[(triton.cdiv(num_tokens, _TOKEN_BLOCK_SIZE),)](
        query_start_loc,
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
        search_stride,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        num_block_table_columns=block_table.shape[1],
        TOKEN_BLOCK_SIZE=_TOKEN_BLOCK_SIZE,
        num_warps=1,
    )
    # The Torch builder populated this cache as a side effect of
    # ``token_to_req_indices``. Keep the same contract so a later consumer does
    # not launch the separate request-mapping kernel this builder replaced.
    if common_attn_metadata._token_to_req_indices_cache is None:
        common_attn_metadata._token_to_req_indices_cache = token_to_req
    return token_to_req, logical_positions, visible_blocks, slot_mapping
