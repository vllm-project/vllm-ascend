# SPDX-License-Identifier: Apache-2.0
"""Byte-level regression for MXFP4 cache writes and static V scales."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.mxfp4_cache import quantize_mxfp4_v, write_mxfp4_cache

pytestmark = pytest.mark.skipif(not is_950(), reason="requires Ascend 950")


def _quantize_mxfp4_v_cpu(value, reciprocal):
    """Multiply in FP32 and find the closest E2M1 code by exhaustive search on CPU."""
    scaled = value.cpu().float() * reciprocal.cpu().float().reshape(value.shape[1:])
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cpu")
    # argmin takes the first minimum, so even codes win halfway ties.
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device="cpu")
    distances = (scaled.abs().clamp_max(6).unsqueeze(-1) - levels[order]).abs()
    magnitude = order[distances.argmin(dim=-1)].to(torch.uint8)
    codes = magnitude | (scaled.signbit().byte() << 3)
    # The earlier channel occupies the low nibble of each byte.
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def _v_inputs(shape, dtype, case):
    if case == "rounding":
        midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        below = torch.nextafter(midpoints, torch.zeros_like(midpoints))
        above = torch.nextafter(midpoints, torch.full_like(midpoints, 6))
        positive = torch.cat((below, midpoints, above, torch.tensor([0.0, 6.0, 100.0])))
        return torch.stack((positive, -positive), dim=1).reshape(shape), torch.ones(shape[-1])
    if case == "fp32-product":
        # The first product exceeds 1.25 but would round to a tie in BF16.
        value = torch.tensor([129 / 128, 1.25], dtype=dtype).repeat(shape[-1] // 2)
        reciprocal = torch.tensor([159 / 128, 1.0], dtype=dtype).repeat(shape[-1] // 2)
        return value.reshape(shape), reciprocal
    if case == "strided":
        reciprocal = torch.ones(shape[-1], dtype=torch.float32)
        reciprocal[::2] = 0.5
        return torch.ones(shape, dtype=dtype), reciprocal

    channels = shape[-1] if case == "missing-scales" else shape[-2] * shape[-1]
    value = torch.randn(shape, generator=torch.Generator().manual_seed(42)).to(dtype)
    reciprocal = torch.exp2((torch.arange(channels) % 9 - 4).float())
    return value, reciprocal.to(dtype) if dtype.is_floating_point else reciprocal


@pytest.mark.parametrize(
    ("shape", "dtype", "case", "error"),
    [
        pytest.param((0, 2, 256), torch.bfloat16, "random", None, id="empty"),
        pytest.param((1, 2, 256), torch.bfloat16, "random", None, id="qwen36-tp1-decode"),
        pytest.param((4, 1, 256), torch.bfloat16, "random", None, id="qwen36-tp2-mtp"),
        pytest.param((32, 2, 256), torch.bfloat16, "random", None, id="tp1-small-tile-end"),
        pytest.param((33, 2, 256), torch.bfloat16, "random", None, id="tp1-middle-tile-tail"),
        pytest.param((64, 1, 256), torch.bfloat16, "random", None, id="tp2-small-tile-end"),
        pytest.param((65, 1, 256), torch.bfloat16, "random", None, id="tp2-middle-tile-tail"),
        pytest.param((4095, 2, 256), torch.bfloat16, "random", None, id="tp1-middle-tile-end"),
        pytest.param((4096, 2, 256), torch.bfloat16, "random", None, id="tp1-large-tile-start"),
        pytest.param((4097, 2, 256), torch.bfloat16, "random", None, id="tp1-large-tile-tail"),
        pytest.param((8191, 1, 256), torch.bfloat16, "random", None, id="tp2-middle-tile-end"),
        pytest.param((8192, 1, 256), torch.bfloat16, "random", None, id="tp2-large-tile-start"),
        pytest.param((8193, 1, 256), torch.bfloat16, "random", None, id="tp2-large-tile-tail"),
        pytest.param((7, 3, 128), torch.float16, "random", None, id="non-power-of-two-width"),
        pytest.param((3, 33, 256), torch.float32, "random", None, id="second-channel-tile"),
        pytest.param((1, 1, 48), torch.float32, "rounding", None, id="rounding-and-saturation"),
        pytest.param((1, 1, 256), torch.bfloat16, "fp32-product", None, id="fp32-product"),
        pytest.param((8192, 1, 128), torch.bfloat16, "strided", None, id="strided-reciprocal-replay"),
        pytest.param((2, 128), torch.bfloat16, "random", "expects", id="invalid-rank"),
        pytest.param((1, 1, 127), torch.bfloat16, "random", "even D", id="odd-dim"),
        pytest.param((1, 2, 128), torch.bfloat16, "missing-scales", "one scale per channel", id="missing-scales"),
        pytest.param((1, 1, 128), torch.int32, "random", "floating-point", id="integer-value"),
    ],
)
def test_quantize_mxfp4_v(shape, dtype, case, error):
    value, reciprocal = _v_inputs(shape, dtype, case)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            quantize_mxfp4_v(value, reciprocal)
        return

    device_value = value.npu()
    if case == "strided":
        device_reciprocal = torch.empty(2 * reciprocal.numel(), dtype=reciprocal.dtype, device="npu")[::2]
        device_reciprocal.copy_(reciprocal)
    else:
        device_reciprocal = reciprocal.npu()

    packed = quantize_mxfp4_v(device_value, device_reciprocal)
    assert packed.is_contiguous()
    torch.testing.assert_close(packed.cpu(), _quantize_mxfp4_v_cpu(value, reciprocal), atol=0, rtol=0)

    if case == "strided":
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replayed = quantize_mxfp4_v(device_value, device_reciprocal)
        # Change both inputs in place so replay must refresh its contiguous copy.
        value.fill_(-1)
        reciprocal.fill_(2)
        device_value.copy_(value)
        device_reciprocal.copy_(reciprocal)
        graph.replay()
        torch.testing.assert_close(replayed.cpu(), _quantize_mxfp4_v_cpu(value, reciprocal), atol=0, rtol=0)


@pytest.mark.parametrize(
    ("layout", "heads", "dim", "slot_dtype"),
    [
        ("PA_NZ", 2, 256, torch.int32),
        ("PA_NZ", 1, 256, torch.int32),
        ("PA_NZ", 1, 128, torch.int64),
        ("PA_BBND", 2, 256, torch.int64),
        ("PA_BNBD", 2, 256, torch.int32),
    ],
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
    ref_k, ref_v, ref_ks = mxfp4_paged_cache_views(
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
    device_reciprocal = torch.empty((heads, dim * 2), dtype=torch.bfloat16, device="npu")[:, ::2]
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
    # Replay must overwrite the reused slots with new data and preserve the rest.
    key.bitwise_xor_(0x55)
    key_scale.add_(1)
    device_key.copy_(key)
    device_scale.copy_(key_scale)
    value.copy_(-signed / reciprocal)
    packed.bitwise_xor_(0x88)
    graph.replay()
    update_reference(reassigned)
    torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)
