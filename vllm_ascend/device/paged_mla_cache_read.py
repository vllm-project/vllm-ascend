# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Read individual tokens from strided ND MLA caches without repacking the full cache."""

import torch
import torch_npu

from vllm_ascend.ops.triton.pcp_kv_cache import copy_pcp_kv_cache

PCP_COPY_MAX_TILE_ROWS = 8


def load_mla_cache_rows_by_slots(cache_k, cache_v, slots):
    """Read selected ND MLA rows without making the source cache contiguous."""
    slots = slots.reshape(-1).to(torch.int64)
    num_tokens = slots.numel()
    if cache_k.ndim == 5:
        # The indexed result contains only the requested FP8 rows, even for a padded page stride.
        block_size = cache_k.size(-2)
        valid = slots >= 0
        safe_slots = slots.clamp_min(0)
        pages = safe_slots // block_size
        offsets = safe_slots % block_size

        def read_fragments(cache):
            rows = cache.view(torch.int8)[pages, 0, :, offsets, :]
            return rows.flatten(1)

        rows = torch.cat((read_fragments(cache_k), read_fragments(cache_v)), dim=1)
        return rows.masked_fill_(~valid[:, None], 0).view(cache_k.dtype)
    # The existing A3 batched copy can raise MTE errors on a partial final tile.
    # Repeat the first slot to fill the tile; the kernel zero-fills negative
    # slots and clamps their addresses, including when every slot is -1.
    padded_tokens = (num_tokens + PCP_COPY_MAX_TILE_ROWS - 1) // PCP_COPY_MAX_TILE_ROWS * PCP_COPY_MAX_TILE_ROWS
    if padded_tokens != num_tokens:
        slots = torch.cat((slots, slots[:1].expand(padded_tokens - num_tokens)))
    return copy_pcp_kv_cache((cache_k, cache_v), slots)[:num_tokens]


def load_mla_cache_context_rows(cache_k, cache_v, block_table, seq_lens, seq_offset, num_tokens):
    """Read the requested history rows in request order, preserving source strides."""
    if num_tokens == 0:
        width = cache_k.size(-1) + cache_v.size(-1)
        if cache_k.ndim == 5:
            width = (cache_k.size(2) + cache_v.size(2)) * cache_k.size(-1)
        return cache_k.new_empty((0, width))
    # Device lengths describe local rows for both base and DCP paths.
    # Do not use global cumulative lengths from the CPU.
    lengths = seq_lens.to(torch.int64)
    requests = torch.repeat_interleave(
        torch.arange(seq_lens.numel(), device=seq_lens.device, dtype=torch.int64),
        lengths,
        output_size=num_tokens,
    )
    prefix_starts = torch.cumsum(lengths, dim=0) - lengths
    positions = torch.arange(num_tokens, device=seq_lens.device, dtype=torch.int64)
    positions = positions - prefix_starts.index_select(0, requests)
    if seq_offset is not None:
        positions = positions + seq_offset.to(torch.int64).index_select(0, requests)
    block_size = cache_k.size(-2) if cache_k.ndim == 5 else cache_k.size(1)
    physical_blocks = block_table[requests, positions // block_size].to(torch.int64)
    slots = physical_blocks * block_size + positions % block_size

    return load_mla_cache_rows_by_slots(cache_k, cache_v, slots)


def try_load_strided_mla_cache(cache_k, cache_v, block_table, seq_lens, seq_offset, key, value) -> bool:
    """Handle validated strided 4D FP16/BF16 ND caches with one physical head."""
    if (
        cache_k.ndim != 4
        or cache_v.ndim != 4
        or cache_k.shape[2] != 1
        or cache_v.shape[:3] != cache_k.shape[:3]
        or cache_k.dtype not in (torch.float16, torch.bfloat16)
        or cache_v.dtype != cache_k.dtype
        or cache_k.device.type != "npu"
        or (cache_k.is_contiguous() and cache_v.is_contiguous())
    ):
        return False
    # Formats 0/2 are NCHW/ND; keep NZ and other layouts on the native reader path.
    if int(torch_npu.get_npu_format(cache_k)) not in (0, 2) or int(torch_npu.get_npu_format(cache_v)) not in (0, 2):
        return False
    num_sequences = seq_lens.numel()
    num_tokens = key.shape[0]
    if (
        seq_lens.ndim != 1
        or block_table.ndim != 2
        or block_table.shape[0] < num_sequences
        or (seq_offset is not None and (seq_offset.ndim != 1 or seq_offset.numel() < num_sequences))
        or key.ndim != 3
        or value.ndim != 3
        or key.shape != (num_tokens, 1, cache_k.shape[-1])
        or value.shape != (num_tokens, 1, cache_v.shape[-1])
        or key.dtype != cache_k.dtype
        or value.dtype != cache_v.dtype
        or any(tensor.device != cache_k.device for tensor in (cache_v, block_table, seq_lens, key, value))
        or (seq_offset is not None and seq_offset.device != cache_k.device)
        or cache_k.shape[1] <= 0
    ):
        raise ValueError("Strided MLA cache reader received incompatible metadata or output buffers.")
    if num_tokens == 0:
        return True
    packed = load_mla_cache_context_rows(cache_k, cache_v, block_table, seq_lens, seq_offset, num_tokens)
    # Split views retain a row stride spanning both components. Copy into the
    # original TND outputs to preserve the consumer's layout contract.
    key.copy_(packed[:, : cache_k.shape[-1]].unsqueeze(1))
    value.copy_(packed[:, cache_k.shape[-1] :].unsqueeze(1))
    return True
