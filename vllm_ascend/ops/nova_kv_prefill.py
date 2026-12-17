# SPDX-License-Identifier: Apache-2.0
"""Reconstruct NOVA-KV history for right-aligned causal prefill attention."""

import math
from functools import lru_cache

import torch
import torch_npu

from vllm_ascend.ops.triton.nova_kv.cache import merge_attention_segments, planar_cache_views
from vllm_ascend.quantization.methods.kv_cache.nova_kv import MAX_CONTEXT_TOKENS, MAX_PREFILL_TOKENS
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import CODEBOOK_SIZE, head_transform


def _select_cold_rows(views, page_table, start, end):
    """Gather physical pages once and expose their rows in logical order."""
    key, value, scales = views
    num_pages, heads, payload, page_size = key.shape
    first = start // page_size
    stop = (end + page_size - 1) // page_size
    pages = page_table[first:stop].long()
    offset = start % page_size
    packet_size = 2 * payload + 6
    page_bytes = heads * page_size * packet_size
    page_stride = key.stride(0)
    code_bytes = heads * payload * page_size
    if (
        value.data_ptr() != key.data_ptr() + code_bytes
        or scales.data_ptr() != key.data_ptr() + 2 * code_bytes
        or value.stride(0) != page_stride
        or scales.stride(0) * scales.element_size() != page_stride
    ):
        return tuple(
            plane.index_select(0, pages)
            .permute(0, 3, 1, 2)
            .reshape(-1, *plane.shape[1:3])[offset : offset + end - start]
            for plane in views
        )
    # The planes have padding between pages. Indexing any plane directly can
    # make the backend materialize it across the entire cache allocation.
    # Index aligned rows in the underlying contiguous bytes instead.
    row_bytes = math.gcd(page_stride, page_bytes)
    cache_rows = key.as_strided(
        (((num_pages - 1) * page_stride + page_bytes) // row_bytes, row_bytes),
        (row_bytes, 1),
    )
    rows = pages * (page_stride // row_bytes)
    if row_bytes != page_bytes:
        offsets = torch.arange(page_bytes // row_bytes, device=key.device, dtype=torch.long)
        rows = rows[:, None] + offsets
    selected = cache_rows.index_select(0, rows.flatten()).view(-1, page_size, heads, packet_size)
    return tuple(
        plane.permute(0, 3, 1, 2).reshape(-1, *plane.shape[1:3])[offset : offset + end - start]
        for plane in planar_cache_views(selected)
    )


def planar_cold_reader(key_codes, value_codes, scales, page_table, codec):
    """Decode a requested history interval from allocator-owned compressed pages."""
    if key_codes.ndim != 4 or value_codes.shape != key_codes.shape:
        raise ValueError("invalid compressed code planes")
    pages, heads, _, page_size = key_codes.shape
    if scales.shape != (pages, heads, 3, page_size) or page_table.ndim != 1:
        raise ValueError("invalid compressed scales or page table")
    if any(x.device != key_codes.device for x in (value_codes, scales, page_table)):
        raise ValueError("compressed inputs must be on the same device")

    def read(start, end):
        if start < 0 or end <= start or end > page_table.numel() * page_size:
            raise ValueError("cold interval is outside the page table")
        rows = _select_cold_rows((key_codes, value_codes, scales), page_table, start, end)
        return codec.decode(*rows)

    return read


@lru_cache(maxsize=8)
def _mask(device):
    return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu_(1)


def tiled_fia_prefill(query, key, value, history_tokens, views, block_table, codec, kv_tile, scale):
    """Attend to history tiles in codec space and to the current chunk in BF16."""
    count, heads, groups, dim = query.shape
    codes, payloads, scales = views
    q = query.permute(1, 0, 2, 3).float()
    projected = torch.bmm(q.reshape(heads, count * groups, dim), codec.key_inverse.transpose(-1, -2))
    projected = projected.reshape(heads, count, groups, dim).transpose(1, 2)
    history_query = projected.reshape(1, heads * groups, count, dim).to(query.dtype).contiguous()
    mean = (q * codec.key_mean[:, None, None, :]).sum(-1).permute(1, 0, 2) * scale
    group_base = (codec._head_index[:, None] * (dim // 4) + codec._group_index) * CODEBOOK_SIZE
    books = codec.codebooks.reshape(-1, 4)

    history = None
    for start in range(0, history_tokens, kv_tile):
        stop = min(start + kv_tile, history_tokens)
        indices, packed, row_scales = _select_cold_rows((codes, payloads, scales), block_table, start, stop)
        indices = indices.long().add_(group_base)
        row_scales = row_scales.float()
        rotated_key = books.index_select(0, indices.flatten()).view(-1, heads, dim).float()
        rotated_key.mul_(row_scales[..., :1])
        rotated_value = codec.decode_rotated_value(packed, row_scales)
        result, lse = torch_npu.npu_fused_infer_attention_score(
            history_query,
            rotated_key.transpose(0, 1).unsqueeze(0).to(query.dtype).contiguous(),
            rotated_value.transpose(0, 1).unsqueeze(0).to(query.dtype).contiguous(),
            input_layout="BNSD",
            actual_seq_lengths=[count],
            actual_seq_lengths_kv=[stop - start],
            num_heads=heads * groups,
            num_key_value_heads=heads,
            scale=scale,
            sparse_mode=0,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            inner_precise=1,
            softmax_lse_flag=True,
        )
        segment = (
            result.reshape(heads, groups, count, dim).permute(2, 0, 1, 3).float(),
            lse.reshape(heads, groups, count).permute(2, 0, 1).float(),
        )
        history = segment if history is None else merge_attention_segments(*history, *segment)

    history_output, history_lse = history
    history_output = (
        head_transform(
            history_output.transpose(1, 2).reshape(count * groups, heads, dim), codec.value_transform.transpose(-1, -2)
        )
        .reshape(count, groups, heads, dim)
        .transpose(1, 2)
    )
    current, current_lse = bounded_fia_prefill(query, key, value, 0, None, scale=scale)
    return merge_attention_segments(history_output, history_lse + mean, current.float(), current_lse.float())


def bounded_fia_prefill(
    query,
    new_key,
    new_value,
    old_length,
    read_cold,
    kv_tile=16384,
    scale=None,
):
    count, heads, groups, dim = query.shape
    if new_key.shape != (count, heads, dim) or new_value.shape != new_key.shape:
        raise ValueError("invalid new K/V geometry")
    if not 0 <= count <= MAX_PREFILL_TOKENS or old_length < 0 or kv_tile < 1:
        raise ValueError("invalid prefill chunk, history or tile size")
    if not count:
        return query.float(), query[..., 0].float()

    total = old_length + count
    if total > MAX_CONTEXT_TOKENS:
        raise ValueError(f"NOVA-KV prefill requires an attention context of at most {MAX_CONTEXT_TOKENS} tokens")

    q = query.permute(1, 2, 0, 3).reshape(1, heads * groups, count, dim).contiguous()
    if old_length:
        # Each layer reuses the allocator's temporary space; nothing is added to the KV cache.
        k = torch.empty((1, heads, total, dim), dtype=q.dtype, device=q.device)
        v = torch.empty_like(k)

        def put(start, end, key, value):
            k[0, :, start:end, :].copy_(key.transpose(0, 1))
            v[0, :, start:end, :].copy_(value.transpose(0, 1))

        for pos in range(0, old_length, kv_tile):
            stop = min(pos + kv_tile, old_length)
            put(pos, stop, *read_cold(pos, stop))
        put(old_length, total, new_key, new_value)
    else:
        k = new_key.transpose(0, 1).unsqueeze(0).to(q.dtype).contiguous()
        v = new_value.transpose(0, 1).unsqueeze(0).to(q.dtype).contiguous()

    # Right-aligned causal masking shifts the diagonal by total - count.
    mask = _mask(q.device) if count > 1 else None
    part, part_lse = torch_npu.npu_fused_infer_attention_score(
        q,
        k,
        v,
        atten_mask=mask,
        input_layout="BNSD",
        actual_seq_lengths=[count],
        actual_seq_lengths_kv=[total],
        num_key_value_heads=heads,
        num_heads=heads * groups,
        scale=1 / math.sqrt(dim) if scale is None else scale,
        sparse_mode=3 if mask is not None else 0,
        pre_tokens=2147483647,
        next_tokens=0,
        inner_precise=1,
        softmax_lse_flag=True,
    )
    return (
        part.reshape(heads, groups, count, dim).permute(2, 0, 1, 3),
        part_lse.reshape(heads, groups, count).permute(2, 0, 1),
    )
