# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.qfa_int8_cache import (
    qfa_cache_views_for_spec,
    qfa_int8_page_size_bytes,
    qfa_physical_block_table,
)


@pytest.mark.parametrize("grains", [(128, 128), (128, 384), (128, 1664)])
def test_noncontiguous_packet_reads_after_pd_transfer(grains):
    table_size, physical_size = grains
    heads, dim, blocks = 2, 32, 6
    packet_bytes = qfa_int8_page_size_bytes(heads, physical_size, dim)
    spec = SimpleNamespace(block_size=physical_size, num_kv_heads=heads, head_size=dim, page_size_bytes=packet_bytes)
    ratio = physical_size // table_size
    producer_ids, consumer_ids = [4, 1, 3], [2, 5, 1]

    def allocate(offset, stride):
        # The last layer window ends at the end of its last page, without an extra stride of padding.
        storage = torch.full((offset + (blocks - 1) * stride + packet_bytes + 16,), 29, dtype=torch.int8)
        return storage, qfa_cache_views_for_spec(storage[offset:-16], spec, table_size, blocks, stride)

    src_storage, src = allocate(128, 2 * packet_bytes + 64)
    dst_offset, dst_stride = 64, 3 * packet_bytes + 128
    dst_storage, dst = allocate(dst_offset, dst_stride)
    seq_len = 2 * physical_size + 11
    generator = torch.Generator().manual_seed(17)
    dense_k, dense_v = (
        torch.randint(-7, 8, (seq_len, heads, dim), dtype=torch.int8, generator=generator) for _ in range(2)
    )
    dense_k_scale = torch.rand((seq_len, heads), generator=generator) * 0.125
    v_scale = torch.tensor([0.19, 0.37])
    logical = torch.arange(seq_len)
    pages = torch.tensor(producer_ids)[logical // physical_size]
    slots = logical % physical_size
    for values, plane in ((dense_k, src[0]), (dense_v, src[2])):
        plane[pages, :, :, slots, :] = values.reshape(seq_len, heads, dim // 32, 32)
    src[1][pages, :, slots] = dense_k_scale
    for source, target in zip(src, dst, strict=True):
        for p, d in zip(producer_ids, consumer_ids, strict=True):
            target[d].copy_(source[p])

    kernel_table = torch.tensor([[b * ratio + i for b in consumer_ids for i in range(ratio)]], dtype=torch.int32)
    # Trimming a partially filled final page must still include that physical packet.
    table = qfa_physical_block_table(
        kernel_table[:, : (seq_len + table_size - 1) // table_size], table_size, physical_size
    )
    assert table.tolist() == [consumer_ids]
    read_pages = table[0, logical // physical_size]
    k = dst[0][read_pages, :, :, slots, :].reshape(seq_len, heads, dim)
    v = dst[2][read_pages, :, :, slots, :].reshape(seq_len, heads, dim)
    k_descale = dst[1][read_pages, :, slots]
    assert torch.equal(k, dense_k) and torch.equal(v, dense_v) and torch.equal(k_descale, dense_k_scale)

    # A GQA decode consumes both scales and the logical order of the referenced KV.
    q = torch.randn((heads, 2, dim), generator=generator)

    def attend(keys, values, scales):
        logits = torch.einsum("hgd,thd->hgt", q, keys.float() * scales[..., None]) / dim**0.5
        return torch.einsum("hgt,thd->hgd", logits.softmax(-1), values.float() * v_scale[:, None])

    torch.testing.assert_close(attend(k, v, k_descale), attend(dense_k, dense_v, dense_k_scale))
    written = torch.zeros_like(dst_storage, dtype=torch.bool)
    for page in consumer_ids:
        start = dst_offset + page * dst_stride
        written[start : start + packet_bytes] = True
    assert (dst_storage[~written] == 29).all()
    assert (src_storage[:128] == 29).all()


def test_rejects_mismatched_block_grains():
    with pytest.raises(ValueError, match="multiple"):
        qfa_physical_block_table(torch.zeros((1, 3)), 128, 192)
