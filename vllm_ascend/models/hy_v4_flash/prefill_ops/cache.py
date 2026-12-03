# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash prefill ops cache."""

import torch
from torch.nn.functional import pad
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.models.hy_v4_flash.cache import gather_c8_rows_torch as gather_c8_rows
from vllm_ascend.models.hy_v4_flash.cache import write_c8_rows as write_c8_rows_triton


def write_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, index_norm=None):
    """Pack quantizer outputs and write them to their unique physical slots."""
    if not slots.numel():
        return
    if HAS_TRITON and cache.device.type == "npu" and cache.is_contiguous():
        if keys is not None:
            assert positions is not None
            positions = positions.to(torch.int64)
            if positions.stride(-1) != 1:
                # A singleton slice can report contiguous with a non-unit stride.
                positions = positions.clone(memory_format=torch.contiguous_format)
        return write_c8_rows_triton(
            cache, slots, latent, rope, scales, keys, positions, prefill=True, index_norm=index_norm
        )

    if index_norm is not None:
        weight, inverse = index_norm
        keys = ((keys.float() * inverse[:, None]) * weight).bfloat16()
    payload = pack_c8_components(latent, rope.contiguous(), scales)
    if keys is not None:
        assert positions is not None
        coords = positions[:, None].expand(-1, 3) if positions.ndim == 1 else positions.T
        coords = coords.to(torch.int64).contiguous().view(torch.uint8)
        payload = torch.cat((payload, keys.contiguous().view(torch.uint8), coords), dim=-1)

    rows = pad(payload, (0, cache.shape[-1] - payload.shape[-1]))
    # vLLM reserves page zero. All padding writes restore identical bytes there.
    rows = torch.where(slots[:, None] >= 0, rows, cache[:1])
    cache.index_copy_(0, slots.long().clamp_min(0), rows)
    if index_norm is not None:
        return keys


_LATENT = 512


def gather_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK scores and the selected 512-wide latent values."""
    rows = gather_c8_rows(cache, block_table, block_size, positions)
    scores = torch.bmm(query.float(), rows.transpose(1, 2))
    return scores, rows[..., :_LATENT].contiguous()


_PAGE_ROWS = 64
_CACHE_ROW_BYTES = 1000
_COPY_WORD_BYTES = 4


def supports_paged_cache_copy(cache, table, block_size):
    return (
        HAS_TRITON
        and cache.device.type == "npu"
        and is_950()
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.size(-1) == _CACHE_ROW_BYTES
        and cache.storage_offset() % _COPY_WORD_BYTES == 0
        and block_size == _PAGE_ROWS
        and table.dtype in (torch.int32, torch.int64)
        and table.ndim == 1
        and table.is_contiguous()
        and table.device == cache.device
    )


@triton.jit(do_not_specialize=["rows"])
def _copy_paged_cache_lanes(
    cache,
    table,
    output,
    rows,
    PAGE_ROWS: tl.constexpr,
    CACHE_WORDS: tl.constexpr,
    FIRST_WORD: tl.constexpr,
    WORDS: tl.constexpr,
    TILE_WORDS: tl.constexpr,
):
    logical_page = tl.program_id(0)
    physical_page = tl.load(table + logical_page).to(tl.int64)
    in_page = tl.arange(0, PAGE_ROWS)
    logical_row = logical_page * PAGE_ROWS + in_page
    physical_row = physical_page * PAGE_ROWS + in_page
    word = tl.arange(0, TILE_WORDS)
    mask = (logical_row[:, None] < rows) & (word[None, :] < WORDS)
    data = tl.load(cache + physical_row[:, None] * CACHE_WORDS + FIRST_WORD + word[None, :], mask, other=0)
    tl.store(output + logical_row[:, None] * WORDS + word[None, :], data, mask)


def copy_paged_cache_lanes(cache, table, rows, first_byte, row_bytes):
    output = torch.empty((rows, row_bytes), device=cache.device, dtype=torch.uint8)
    words = row_bytes // _COPY_WORD_BYTES
    _copy_paged_cache_lanes[(triton.cdiv(rows, _PAGE_ROWS),)](
        cache.view(torch.int32),
        table,
        output.view(torch.int32),
        rows,
        _PAGE_ROWS,
        _CACHE_ROW_BYTES // _COPY_WORD_BYTES,
        first_byte // _COPY_WORD_BYTES,
        words,
        triton.next_power_of_2(words),
        num_warps=1,
    )
    return output
