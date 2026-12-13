# SPDX-License-Identifier: Apache-2.0
"""Byte-level regression for MXFP4 cache writes and static V scales."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
from vllm_ascend.attention.attention_c8_mxfp import mxfp_packet_size_bytes, mxfp_paged_cache_views
from vllm_ascend.ops.triton.mxfp4_cache import quantize_mxfp4_v, scatter_v_scales, write_mxfp4_cache


@pytest.mark.parametrize("layout", ["PA_NZ", "PA_BBND", "PA_BNBD"])
@pytest.mark.parametrize(
    ("heads", "dim", "slot_dtype"),
    [(1, 128, torch.int64), (2, 256, torch.int64), (2, 256, torch.int32), (3, 256, torch.int64), (4, 256, torch.int64)],
)
def test_mxfp4_writer_targets_paged_bytes(heads, dim, slot_dtype, layout):
    pages, page_tokens, storage_offset = 4, 512, 4096
    pitch = sum(mxfp4_packet_section_sizes(heads, page_tokens, dim, dim)) + 4096
    # Keep a guard page in the allocation, outside the cache views, to catch one-past-the-end stores.
    capacity = pages * page_tokens
    raw = torch.full((storage_offset + (pages + 1) * pitch,), 19, dtype=torch.int8, device="npu")
    expected = raw.cpu()
    kwargs = {"page_stride_bytes": pitch, "layout": layout}
    views = mxfp4_paged_cache_views(raw[storage_offset:], pages, heads, dim, dim, page_tokens, **kwargs)
    ref_k, ref_v, ref_ks, _ = mxfp4_paged_cache_views(
        expected[storage_offset:], pages, heads, dim, dim, page_tokens, **kwargs
    )

    slots = torch.tensor([0, 15, 16, 63, 64, 511, 512, 1029, -1, capacity - 1, capacity], dtype=slot_dtype)
    generator = torch.Generator().manual_seed(8)
    key = torch.randint(256, (len(slots), heads, dim // 2), dtype=torch.uint8, generator=generator)
    key_scale = torch.randint(115, 125, (len(slots), heads, dim // 64, 2), dtype=torch.uint8, generator=generator)
    codes = torch.randint(16, (len(slots), heads, dim), dtype=torch.uint8, generator=generator)
    magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[(codes & 7).long()]
    signed = torch.where((codes & 8) != 0, -magnitudes, magnitudes)
    reciprocal = torch.exp2((torch.arange(heads * dim).reshape(heads, dim) % 5 - 2).float())
    # A strided BF16 source covers both V addressing and quantization.
    value = torch.empty((len(slots), heads, dim * 2), dtype=torch.bfloat16, device="npu")[..., ::2]
    value.copy_(signed / reciprocal)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    device_key, device_scale = key.npu(), key_scale.npu()
    device_reciprocal = torch.empty((heads, dim * 2), dtype=reciprocal.dtype, device="npu")[:, ::2]
    device_reciprocal.copy_(reciprocal)
    slot_backing = torch.empty((len(slots), 2), dtype=slot_dtype, device="npu")
    device_slots = slot_backing[:, 1]
    device_slots.copy_(slots)

    def invoke():
        write_mxfp4_cache(device_key, value, device_scale, device_reciprocal, views, device_slots, kv_layout=layout)

    def update_reference(assignments):
        for token, slot in enumerate(assignments.tolist()):
            if 0 <= slot < capacity:
                page, offset = divmod(slot, page_tokens)
                if layout == "PA_NZ":
                    ref_k[page, :, :, offset, :] = key[token].view(heads, dim // 64, 32)
                    ref_v[page, :, :, offset, :] = packed[token].view(heads, dim // 64, 32)
                    ref_ks[page, :, offset // 16, :, offset % 16, :] = key_scale[token]
                elif layout == "PA_BBND":
                    ref_k[page, offset], ref_v[page, offset], ref_ks[page, offset] = (
                        key[token],
                        packed[token],
                        key_scale[token],
                    )
                else:
                    ref_k[page, :, offset], ref_v[page, :, offset], ref_ks[page, :, offset] = (
                        key[token],
                        packed[token],
                        key_scale[token],
                    )

    invoke()
    update_reference(slots)
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        invoke()
    reassigned = torch.where(slots >= 0, slots + page_tokens, slots)
    reassigned[-2:] = slots[-2:].flip(0)
    device_slots.copy_(reassigned)
    graph.replay()
    update_reference(reassigned)
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)


def test_mxfp4_v_contiguous_tile_accepts_strided_reciprocal():
    value = torch.ones((8192, 1, 128), dtype=torch.bfloat16, device="npu")
    reciprocal = torch.ones((256,), dtype=torch.float32, device="npu")[::2]
    reciprocal[::2] = 0.5
    packed = quantize_mxfp4_v(value, reciprocal)
    # Low nibble is E2M1(0.5)=1; high nibble is E2M1(1.0)=2.
    torch.testing.assert_close(packed.cpu(), torch.full((8192, 1, 64), 0x21, dtype=torch.uint8))


@pytest.mark.parametrize(("heads", "dim"), [(3, 192), (4, 256), (3, 78)])
def test_mxfp4_v_nonstandard_widths(heads, dim):
    codes = torch.arange(heads * dim, dtype=torch.int64).reshape(heads, dim) % 16
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    magnitudes = levels[codes % 8]
    value = torch.where(codes < 8, magnitudes, -magnitudes)
    reciprocal = torch.exp2(torch.arange(heads, dtype=torch.float32) - 1)[:, None].expand(heads, dim)
    value = (value / reciprocal).expand(8193, -1, -1).contiguous().bfloat16().npu()
    reciprocal = reciprocal.contiguous().bfloat16().npu()
    result = quantize_mxfp4_v(value, reciprocal)
    expected = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    torch.testing.assert_close(result.cpu(), expected.expand(value.size(0), -1, -1))


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("heads,dim", [(1, 128), (1, 256), (2, 256)])
@pytest.mark.parametrize("padding", [0, 4096])
def test_shared_owners_recycle_and_graph(bits, heads, dim, padding):
    blocks, page, offset = 8, 512, 4096
    payload = (
        sum(mxfp4_packet_section_sizes(heads, page, dim, dim))
        if bits == 4
        else mxfp_packet_size_bytes(heads, page, dim, dim)
    )
    pitch = payload + padding
    factory = mxfp4_paged_cache_views if bits == 4 else mxfp_paged_cache_views
    raw = torch.full((offset + blocks * pitch,), 13, dtype=torch.int8, device="npu")
    cache = factory(raw[offset:], blocks, heads, dim, dim, page, page_stride_bytes=pitch)[3]
    expected = raw.cpu()
    ref = factory(expected[offset:], blocks, heads, dim, dim, page, page_stride_bytes=pitch)[3]
    scale_a = (torch.arange(heads * dim) % 5 + 120).to(torch.uint8)
    scale_b = (torch.arange(heads * dim) % 7 + 115).to(torch.uint8)
    slots_a = torch.tensor([519, 520, 543, 544, 1023, -1, 0, 1569], dtype=torch.int64)
    slots_b = torch.tensor([1031, 1032, 1055, 1056, 1535, -1, -1, 2081], dtype=torch.int64)
    a, b = slots_a.npu(), slots_b.npu()
    sa, sb = scale_a.npu(), scale_b.npu()

    def reference(slots, scale):
        for slot in slots.tolist():
            if slot < 0:
                continue
            block, token = divmod(slot, page)
            ref[block, :, :, token // 64, :, :] = scale.reshape(heads, dim // 16, 16, 1)

    def invoke():
        scatter_v_scales(sa, cache, a)
        scatter_v_scales(sb, cache, b)

    invoke()
    reference(slots_a, scale_a)
    reference(slots_b, scale_b)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        invoke()
    # Fresh owner assignments, changed scale contents, and a padded token.
    slots_a = torch.where(slots_a >= 0, slots_a + 1536, slots_a)
    slots_b = torch.where(slots_b >= 0, slots_b + 1536, slots_b)
    a.copy_(slots_a.npu())
    b.copy_(slots_b.npu())
    scale_a = scale_a + 1
    sa.copy_(scale_a.npu())
    graph.replay()
    reference(slots_a, scale_a)
    reference(slots_b, scale_b)
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)
    # Recycle A's slots to B. Remaining cache bytes must remain unchanged.
    scatter_v_scales(sb, cache, a)
    reference(slots_a, scale_b)
    scatter_v_scales(sa, cache, a[:0])
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("layout", "slot_stride", "slot_dtype"),
    [
        ("PA_BBND", 2, torch.int64),
        ("PA_BNBD", 1, torch.int32),
        ("PA_NZ", 2, torch.int64),
        ("PA_NZ", 1, torch.int32),
        ("PA_NZ", 1, torch.int64),
    ],
)
def test_prefill_scale_tiles_replay_with_changed_padded_slots(layout, slot_stride, slot_dtype):
    blocks, page, heads, dim = 8, 512, 2, 256
    # Leave physical padding between pages in both layouts.
    pitch = 8192 + 4096
    raw = torch.full((blocks * pitch,), 255, dtype=torch.uint8, device="npu")
    expected = raw.cpu()

    def view(storage):
        pairs = page // 64
        if layout == "PA_BNBD":
            return storage.as_strided((blocks, heads, pairs, dim, 2), (pitch, pairs * dim * 2, dim * 2, 2, 1))
        if layout == "PA_BBND":
            return storage.as_strided((blocks, pairs, heads, dim, 2), (pitch, heads * dim * 2, dim * 2, 2, 1))
        return storage.as_strided(
            (blocks, heads, dim // 16, pairs, 16, 2), (pitch, dim * pairs * 2, pairs * 32, 32, 2, 1)
        )

    cache = view(raw)
    cache_ref = view(expected)
    rows = torch.arange(1091)
    first_slots = rows // 273 * page + rows % 273 + 37
    first_slots[64:128] = -1
    first_slots[161::83] = -1
    scale = (torch.arange(heads * dim).view(heads, dim) % 7 + 120).to(torch.uint8)
    slots_backing = torch.empty(slot_stride * rows.numel(), dtype=slot_dtype, device="npu")
    slots = slots_backing[::slot_stride]
    slots.copy_(first_slots.npu())
    scales = scale.npu()

    def reference(slot_mapping, layer_scales):
        for slot in slot_mapping[slot_mapping >= 0].div(64, rounding_mode="floor").unique().tolist():
            block, pair = divmod(slot, page // 64)
            if layout == "PA_NZ":
                cache_ref[block, :, :, pair, :, :] = layer_scales.view(heads, dim // 16, 16, 1)
            elif layout == "PA_BNBD":
                cache_ref[block, :, pair, :, :] = layer_scales.unsqueeze(-1)
            else:
                cache_ref[block, pair, :, :, :] = layer_scales.unsqueeze(-1)

    scatter_v_scales(scales, cache, slots, kv_layout=layout)
    reference(first_slots, scale)
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        scatter_v_scales(scales, cache, slots, kv_layout=layout)
    # Revisit pairs out of order, repeat pairs after gaps, and use new pages.
    next_slots = rows.remainder(63) * 64 + 67
    next_slots[64:128] = -1
    next_slots[-3:] = -1
    slots.copy_(next_slots.npu())
    scales.copy_((scale + 8).npu())
    graph.replay()
    reference(next_slots, scale + 8)
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)
