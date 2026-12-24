# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend kernel for request-major sampling-mask packing."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.output import MAX_COMPACT_SUPPORT, SamplingMaskTensors

_BLOCK_SIZE = 4096
_BITS_PER_BYTE = 8


@triton.jit
def _pack_sampling_mask_kernel_ascend(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    ids_or_keys_ptr,
    ids_or_keys_stride,
    packed_mask_ptr,
    packed_mask_row_stride,
    counts_ptr,
    vocab_size,
    max_num_kept,
    WRITE_KEYS: tl.constexpr,
    WRITE_IDS: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_row = tl.program_id(0)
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
            # Every lane in the logical row must be initialized, even for
            # inactive slots. Only the first min(count, width) IDs are valid.
            key = tl.where(keep, -offsets.to(tl.float32), -float("inf"))
            tl.store(
                ids_or_keys_ptr + output_row * ids_or_keys_stride + offsets,
                key,
                mask=offsets < vocab_size,
            )
        elif WRITE_IDS:
            # Very large vocabularies cannot use exact float32 ID keys.
            pos = count + tl.cumsum(keep_i32, axis=0) - keep_i32
            tl.store(
                ids_or_keys_ptr + output_row * ids_or_keys_stride + pos,
                offsets.to(tl.int32),
                mask=keep & (pos < max_num_kept),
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
    max_num_kept = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    num_output_rows = num_reqs * rows_per_request
    # Static shapes only: no device-to-host reads of counts during capture.
    use_keys = num_output_rows > 0 and max_num_kept > 0 and vocab_size <= (1 << 24)
    ids_or_keys = torch.empty(
        (num_output_rows, vocab_size if use_keys else max_num_kept),
        dtype=torch.float32 if use_keys else torch.int32,
        device=logits.device,
    )
    packed_width = triton.cdiv(vocab_size, _BITS_PER_BYTE)
    packed_mask = torch.empty(
        (num_output_rows, packed_width),
        dtype=torch.uint8,
        device=logits.device,
    )
    counts = torch.empty(num_output_rows, dtype=torch.int32, device=logits.device)
    if num_output_rows:
        _pack_sampling_mask_kernel_ascend[(num_output_rows,)](
            logits,
            logits.stride(0),
            logits.stride(1),
            cu_num_logits,
            num_sampled_tokens,
            ids_or_keys,
            ids_or_keys.stride(0),
            packed_mask,
            packed_mask.stride(0),
            counts,
            vocab_size,
            max_num_kept,
            WRITE_KEYS=use_keys,
            WRITE_IDS=not use_keys and max_num_kept > 0,
            ROWS_PER_REQUEST=rows_per_request,
            BLOCK_SIZE=_BLOCK_SIZE,
        )

    if use_keys:
        # Finite keys are unique. Ties at -inf affect only the unused tail.
        token_ids = torch.topk(ids_or_keys, max_num_kept, dim=1, largest=True, sorted=True).indices.to(torch.int32)
    else:
        token_ids = ids_or_keys
    return SamplingMaskTensors(token_ids, packed_mask, counts, vocab_size, rows_per_request)
