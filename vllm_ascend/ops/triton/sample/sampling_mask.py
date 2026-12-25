# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend kernel for request-major sampling-mask packing."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.output import MAX_COMPACT_SUPPORT, SamplingMaskTensors

_BLOCK_SIZE = 4096
_BITS_PER_BYTE = 8
_KEY_BYTES_PER_ELEMENT = 4
# Bound the temporary float32 token-ID keys; chunks reuse this buffer.
_MAX_KEY_BUFFER_BYTES = 64 * 1024 * 1024


@triton.jit
def _pack_sampling_mask_kernel_ascend(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    token_id_keys_ptr,
    token_id_keys_stride,
    packed_mask_ptr,
    packed_mask_row_stride,
    counts_ptr,
    vocab_size,
    row_start,
    WRITE_KEYS: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    local_row = tl.program_id(0)
    output_row = row_start + local_row
    req_idx = output_row // ROWS_PER_REQUEST
    slot_idx = output_row % ROWS_PER_REQUEST
    is_active = slot_idx < tl.load(num_sampled_tokens_ptr + req_idx)
    source_row = tl.load(cu_num_logits_ptr + req_idx) + slot_idx
    count = tl.zeros((), dtype=tl.int32)

    for start_idx in range(0, vocab_size, BLOCK_SIZE):
        offsets = start_idx + tl.arange(0, BLOCK_SIZE)
        # Guard the load: inactive slots may have no source logits row.
        load_mask = (offsets < vocab_size) & is_active
        logits = tl.load(
            logits_ptr + source_row * logits_row_stride + offsets * logits_col_stride,
            mask=load_mask,
            other=-float("inf"),
        )
        keep = (logits > -float("inf")) & (logits < float("inf"))
        keep_i32 = keep.to(tl.int32)
        if WRITE_KEYS:
            # Rank by token ID, independent of the sampled logit magnitude.
            # Real vocabularies are far below float32's exact-integer limit
            # (2**24), so -token_id keys are unique and exact.
            # Every lane in the logical row must be initialized, even for
            # inactive slots. Only the first min(count, width) IDs are valid.
            # Use float32's lowest finite value instead of -inf for invalid lanes:
            # CANN's fused TopKV2 can fault (ACL 507035) on -inf keys at some
            # non-aligned widths. Every valid -token_id key is far above this
            # sentinel, so invalid lanes still rank below every finite token ID.
            key = tl.where(keep, -offsets.to(tl.float32), -3.4028234663852886e38)
            tl.store(
                token_id_keys_ptr + local_row * token_id_keys_stride + offsets,
                key,
                mask=offsets < vocab_size,
            )
        # Triton-Ascend reduces an i1 tensor as a boolean. Cast before the sum
        # so counts contains the number of finite logits, not the tile count.
        count += tl.sum(keep_i32)

        bits = tl.trans(tl.reshape(keep_i32, (BLOCK_SIZE // 8, 8)))
        bit_weights = (1 << tl.arange(0, 8))[:, None]
        packed = tl.sum(bits * bit_weights, axis=0).to(tl.uint8)
        byte_offsets = start_idx // 8 + tl.arange(0, BLOCK_SIZE // 8)
        tl.store(
            packed_mask_ptr + output_row * packed_mask_row_stride + byte_offsets,
            packed,
            mask=byte_offsets < tl.cdiv(vocab_size, 8),
        )

    tl.store(counts_ptr + output_row, count)


def sampling_mask_from_logits_npu(
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled_tokens: torch.Tensor,
    max_num_kept: int,
    rows_per_request: int = 1,
) -> SamplingMaskTensors:
    """Pack compact token IDs and exact bitmasks into request-major slots.

    The caller supplies valid device-side row offsets and sampled counts,
    with each count bounded by rows_per_request and its logits span.
    """
    # Registered as a class-mount kernel override. KernelOverride is not a
    # descriptor, so unlike the retired classmethod() mount no implicit `cls`
    # is passed at call time.
    num_reqs = num_sampled_tokens.shape[0]
    if logits.stride(1) != 1:
        logits = logits.contiguous()

    vocab_size = logits.shape[1]
    compact_width = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    num_output_rows = num_reqs * rows_per_request
    # Static shapes only: no device-to-host reads of counts during capture.
    write_keys = num_output_rows > 0 and compact_width > 0
    packed_width = triton.cdiv(vocab_size, _BITS_PER_BYTE)
    packed_mask = torch.empty(
        (num_output_rows, packed_width),
        dtype=torch.uint8,
        device=logits.device,
    )
    counts = torch.empty(num_output_rows, dtype=torch.int32, device=logits.device)
    token_ids = torch.empty(
        (num_output_rows, compact_width),
        dtype=torch.int32,
        device=logits.device,
    )

    if write_keys:
        rows_per_chunk = max(1, _MAX_KEY_BUFFER_BYTES // (vocab_size * _KEY_BYTES_PER_ELEMENT))
        chunk_capacity = min(num_output_rows, rows_per_chunk)
        token_id_keys = torch.empty(
            (chunk_capacity, vocab_size),
            dtype=torch.float32,
            device=logits.device,
        )
        for row_start in range(0, num_output_rows, rows_per_chunk):
            chunk_rows = min(rows_per_chunk, num_output_rows - row_start)
            _pack_sampling_mask_kernel_ascend[(chunk_rows,)](
                logits,
                logits.stride(0),
                logits.stride(1),
                cu_num_logits,
                num_sampled_tokens,
                token_id_keys,
                token_id_keys.stride(0),
                packed_mask,
                packed_mask.stride(0),
                counts,
                vocab_size,
                row_start,
                WRITE_KEYS=True,
                ROWS_PER_REQUEST=rows_per_request,
                BLOCK_SIZE=_BLOCK_SIZE,
            )
            chunk_indices = torch.topk(
                token_id_keys[:chunk_rows],
                compact_width,
                dim=1,
                largest=True,
                sorted=True,
            ).indices
            # TopK indices are int64; copy_ casts them to the int32 output.
            token_ids[row_start : row_start + chunk_rows].copy_(chunk_indices)
    elif num_output_rows:
        # Compact IDs disabled: retain the packed-mask-only path.
        token_id_keys = torch.empty(
            (num_output_rows, 1),
            dtype=torch.float32,
            device=logits.device,
        )
        _pack_sampling_mask_kernel_ascend[(num_output_rows,)](
            logits,
            logits.stride(0),
            logits.stride(1),
            cu_num_logits,
            num_sampled_tokens,
            token_id_keys,
            token_id_keys.stride(0),
            packed_mask,
            packed_mask.stride(0),
            counts,
            vocab_size,
            0,
            WRITE_KEYS=False,
            ROWS_PER_REQUEST=rows_per_request,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    return SamplingMaskTensors(token_ids, packed_mask, counts, vocab_size, rows_per_request)
