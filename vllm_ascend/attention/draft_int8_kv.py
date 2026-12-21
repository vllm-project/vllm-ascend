# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""INT8 per-token/head KV storage for eager Qwen3 draft attention."""

from collections.abc import Sequence
from itertools import pairwise

import torch
import torch_npu
from vllm.v1.kv_cache_interface import AttentionSpec

DRAFT_INT8_CACHE_DTYPE = "int8_per_token_head"
SCALE_DTYPE = torch.float32


def draft_kv_cache_shape(
    spec: AttentionSpec, num_blocks: int, block_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    shape = (num_blocks, block_size, spec.num_kv_heads)
    return (
        ((*shape, spec.head_size), (*shape, spec.head_size_v), shape, shape),
        (torch.int8, torch.int8, SCALE_DTYPE, SCALE_DTYPE),
    )


def write_draft_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: Sequence[torch.Tensor],
    slot_mapping: torch.Tensor,
) -> None:
    key_cache, value_cache, key_scale_cache, value_scale_cache = cache
    block_size = key_cache.shape[1]
    # Draft context writes include discarded or padded positions with slot -1.
    # Filtering them avoids overwriting a live slot or the reserved null page.
    flat_slots = slot_mapping.flatten()
    valid = flat_slots >= 0
    slots = flat_slots[valid].long()
    if slots.numel() == 0:
        return
    page_ids = slots // block_size
    offsets = slots % block_size
    for states, codes, scales in ((key, key_cache, key_scale_cache), (value, value_cache, value_scale_cache)):
        active = states.reshape(-1, *codes.shape[2:])[valid].contiguous()
        quantized, scale = torch_npu.npu_dynamic_quant(active, dst_type=torch.int8)
        codes.index_put_((page_ids, offsets), quantized)
        scales.index_put_((page_ids, offsets), scale)


def read_draft_kv_window(
    cache: Sequence[torch.Tensor],
    block_table: torch.Tensor,
    query_ends: Sequence[int],
    sequence_lengths: Sequence[int],
    lookback: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, list[int]]:
    key, value, key_scale, value_scale = cache
    block_size = key.shape[1]
    query_lengths = [end - start for start, end in pairwise([0, *query_ends])]
    first_pages = [
        max(length - query_length - lookback, 0) // block_size
        for length, query_length in zip(sequence_lengths, query_lengths, strict=True)
    ]
    lengths = [
        length - first * block_size for first, length in zip(first_pages, sequence_lengths, strict=True)
    ]
    page_counts = [(length + block_size - 1) // block_size for length in lengths]
    width = max(page_counts, default=0)
    columns = torch.arange(width, device=block_table.device)
    starts = torch.tensor(first_pages, device=block_table.device)
    counts = torch.tensor(page_counts, device=block_table.device)
    active = columns[None, :] < counts[:, None]
    source_columns = (starts[:, None] + columns[None, :]).masked_fill(~active, 0)
    page_ids = block_table[: len(lengths)].gather(1, source_columns).masked_fill(~active, 0).flatten()
    local_table = torch.arange(page_ids.numel(), device=block_table.device, dtype=torch.int32)
    local_table = local_table.view(len(lengths), width)

    def dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        selected = codes.index_select(0, page_ids).float()
        scale = scales.index_select(0, page_ids).unsqueeze(-1)
        return (selected * scale).to(dtype).flatten(2)

    return dequantize(key, key_scale), dequantize(value, value_scale), block_size, local_table, lengths

