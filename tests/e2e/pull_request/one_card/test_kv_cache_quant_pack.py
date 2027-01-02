# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Check A2 page selection, exact packed codes, BF16 scales and output bounds."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.kv_cache_quant_pack import quantize_and_pack_kv_cache

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="A2-only MX packer")


def _rows(layout, count):
    # Each group reaches its exact format maximum. Each page has a distinct
    # power-of-two scale so that a repeated or reordered address is detected.
    if layout == "mxfp4_g16_bf16":
        values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]
        codes = [0x10, 0x32, 0x54, 0x76, 0xA9, 0xCB, 0xED, 0x0F] * 32
        groups = 32
    else:
        values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, -4.0, 448.0]
        codes = [0, 0x30, 0x38, 0x3C, 0x40, 0x44, 0xC8, 0x7E] * 64
        groups = 16
    scales = torch.tensor([[2.0 ** (i - 3)] for i in range(count)], dtype=torch.bfloat16)
    x = torch.tensor(values, dtype=torch.bfloat16).repeat(512 // len(values)) * scales
    data = torch.tensor(codes, dtype=torch.uint8).repeat(count, 1)
    return x, torch.cat((data, scales.repeat(1, groups).view(torch.uint8)), dim=1)


@pytest.mark.parametrize("layout,rows", [("mxfp4_g16_bf16", 64), ("mxfp4_g16_bf16", 128), ("mxfp8_g32_bf16", 128)])
@pytest.mark.parametrize("count", [1, 7, 8])
def test_a2_mx_pages(layout, rows, count):
    x, expected = _rows(layout, count)
    # Use distinct pages with a gap and pass the offsets in reverse order.
    storage = torch.empty(count, rows + 1, 512, dtype=torch.bfloat16, device="npu")
    storage[:, :rows].copy_(x.flip(0)[:, None, :].expand(-1, rows, -1))
    offsets = [i * (rows + 1) * 1024 for i in reversed(range(count))]
    src = storage.view(torch.uint8).flatten()
    before = src.cpu()
    result = quantize_and_pack_kv_cache(src, layout=layout, offsets=offsets, rows=[rows] * count)
    assert result.ndim == 1 and result.dtype == torch.uint8 and result.device == src.device
    assert result.numel() == count * rows * expected.shape[1]
    assert torch.equal(result.cpu().view(count, rows, -1), expected[:, None, :].expand(-1, rows, -1))
    assert torch.equal(src.cpu(), before)


def _g16_reference(src):
    """CPU oracle for G16 groups with a normal, nonzero scale."""
    src = src.reshape(-1, 512)
    groups = src.float().reshape(-1, 32, 16)
    peaks = groups.abs().amax(dim=-1)
    scales = torch.exp2(torch.floor(torch.log2(peaks)) - 2)
    assert torch.all(scales.isfinite() & (scales >= torch.finfo(torch.bfloat16).tiny))
    magnitude = (groups.abs() / scales.unsqueeze(-1)).reshape_as(src)
    codes = torch.signbit(src).to(torch.uint8) << 3
    for i, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        codes += magnitude > midpoint if i % 2 == 0 else magnitude >= midpoint
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return torch.cat((packed, scales.bfloat16().view(torch.uint8)), dim=1)


def test_a2_mxfp4_rounding_and_sign():
    # A 1.5 anchor in every G16 fixes the scale at 0.25. Sweep both signs,
    # covering every BF16 mantissa across five exponents, including ties.
    raw = torch.arange(123 * 128, 128 * 128, dtype=torch.int16).view(torch.bfloat16)
    values = torch.cat((raw, -raw)).repeat(3).reshape(-1, 15)
    groups = torch.full((len(values), 16), 1.5, dtype=torch.bfloat16)
    groups[:, :15] = values
    src = groups.reshape(-1, 512).repeat(32, 1)
    assert src.shape == (256, 512)
    expected = _g16_reference(src)
    x = src.view(torch.uint8).flatten().npu()
    y = quantize_and_pack_kv_cache(
        x, layout="mxfp4_g16_bf16", offsets=[i * 1024 for i in range(0, 256, 64)], rows=[64] * 4
    )
    assert torch.equal(y.cpu(), expected.flatten())


def test_mxfp4_g16_scale_underflow():
    # At biased exponents 0, 1 and 2 the stored scale is zero. For 1 and 2
    # the target still forms codes with a reciprocal of 2**127.
    bits = torch.tensor([0, 1, 127, 128, 256, 384], dtype=torch.int16)
    src = bits[:, None].expand(-1, 512).contiguous().view(torch.uint8).flatten().npu()
    output = quantize_and_pack_kv_cache(src, layout="mxfp4_g16_bf16", offsets=[0], rows=[len(bits)]).cpu().view(-1, 320)
    codes = torch.tensor([0, 0, 0, 0x44, 0x66, 0x66], dtype=torch.uint8)
    assert torch.equal(output[:, :256], codes[:, None].expand(-1, 256))
    scale_bits = torch.tensor([0, 0, 0, 0, 0, 0x80], dtype=torch.int16)
    assert torch.equal(output[:, 256:].view(torch.int16), scale_bits[:, None].expand(-1, 32))


def test_mxfp8_g32_scale_floor_and_ties():
    # At the minimum scale 2**-22, 2**-32 is halfway between codes 0 and 1.
    # Include a second tie and check that the sign of negative zero survives.
    values = [0.0, -0.0, 2.0**-32, -(2.0**-32), 2.0**-31, 3 * 2.0**-32, 5 * 2.0**-32, 7 * 2.0**-32]
    src = torch.tensor(values * 64, dtype=torch.bfloat16).view(torch.uint8).npu()
    output = quantize_and_pack_kv_cache(src, layout="mxfp8_g32_bf16", offsets=[0], rows=[1]).cpu()
    assert torch.equal(output[:512], torch.tensor([0, 128, 0, 128, 1, 2, 2, 4] * 64, dtype=torch.uint8))
    assert torch.equal(output[512:].view(torch.bfloat16), torch.full((16,), 2.0**-22, dtype=torch.bfloat16))


def _pack_keys(keys, scales, spans):
    source = torch.cat((keys.view(torch.uint8).flatten(), scales.view(torch.uint8).flatten()))
    offsets = [start * 128 for start, _ in spans]
    scale_offsets = [keys.numel() + start * 2 for start, _ in spans]
    return quantize_and_pack_kv_cache(
        source.npu(),
        layout="mxfp4_g32_e8m0",
        offsets=offsets,
        rows=[count for _, count in spans],
        scale_offsets=scale_offsets,
    )


def _requant_reference(keys, scales):
    """Round to BF16 before grouping. Requantization ties choose the smaller magnitude."""
    values = (keys.float() * scales.float().reshape(-1, 1)).bfloat16().float().reshape(-1, 4, 32)
    peaks = values.abs().amax(dim=-1)
    exponents = torch.ceil(torch.log2(peaks.clamp_min(6.0 * 2.0**-126) / 6.0))
    magnitude = values.abs() / torch.exp2(exponents).unsqueeze(-1)
    codes = (values < 0).to(torch.uint8) << 3
    for midpoint in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        codes += magnitude > midpoint
    codes = codes.view(-1, 128)
    return codes[:, 0::2] | (codes[:, 1::2] << 4), (exponents + 127).to(torch.uint8)


def test_mxfp4_g32_partial_pages():
    # A 24 anchor with scale 1/4 makes every positive and negative E2M1
    # midpoint exactly representable after restoring the INT8 keys.
    values = [0, 1, 3, 5, 7, 10, 14, 20, 24, -1, -3, -5, -7, -10, -14, -20]
    keys = torch.tensor(values * 8, dtype=torch.int8).repeat(135, 1)
    keys[4].zero_()
    keys[5:7] = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 128)
    scales = torch.full((135, 1), 0.25, dtype=torch.float16)
    expected = []
    spans = [(73, 61), (1, 1), (3, 65)]
    for start, count in spans:
        k = keys[start : start + count]
        s = scales[start : start + count]
        data, scale = _requant_reference(k, s)
        expected.extend((data.flatten(), scale.flatten()))
    result = _pack_keys(keys, scales, spans)
    assert torch.equal(result.cpu(), torch.cat(expected))


def test_mxfp4_g32_scale_encodings():
    """Include every finite FP16 row scale, signed zeros and all-zero groups."""
    rows = 128
    scales = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16)
    scales[~scales.isfinite()] = 0
    pages = scales.numel() // rows
    keys = torch.randint(
        -128, 128, (scales.numel(), 128), dtype=torch.int8, generator=torch.Generator().manual_seed(41)
    )
    keys[::7, :32] = 0
    data, exponents = _requant_reference(keys, scales)
    reference = torch.cat((data.view(pages, -1), exponents.view(pages, -1)), dim=1)
    output = _pack_keys(keys, scales, [(i, rows) for i in range(0, scales.numel(), rows)])
    assert torch.equal(output.cpu(), reference.flatten())


@pytest.mark.parametrize("layout", ["mxfp4_g16_bf16", "mxfp8_g32_bf16"])
def test_a2_mx_partial_spans(layout):
    """A cropped BF16 range may start between two 32-byte DMA blocks."""
    values, expected = _rows(layout, 8)
    source = values.repeat(16, 1).view(torch.uint8).flatten()
    expected = expected.repeat(16, 1)
    x = torch.cat((torch.zeros(2, dtype=torch.uint8), source)).npu()
    for rows in range(1, 128):
        offset = 2 + (128 - rows) * 1024
        if layout == "mxfp4_g16_bf16" and rows == 64:
            with pytest.raises(RuntimeError, match="alignment"):
                quantize_and_pack_kv_cache(x, layout=layout, offsets=[offset], rows=[rows])
            continue
        result = quantize_and_pack_kv_cache(x, layout=layout, offsets=[offset], rows=[rows])
        assert torch.equal(result.cpu(), expected[-rows:].flatten())
    assert torch.equal(x.cpu()[2:], source)


@pytest.mark.parametrize("count", [31, 32, 33, 65])
@pytest.mark.parametrize("rows", [64, 128])
def test_mxfp4_g16_table(rows, count):
    """Check both sides of the table threshold against independent CPU bytes."""
    generator = torch.Generator().manual_seed(4033)
    host = torch.randn(count, rows + 1, 512, dtype=torch.bfloat16, generator=generator)
    src = host.to("npu")
    order = torch.randperm(count, generator=generator)
    offsets = [i * (rows + 1) * 1024 for i in order.tolist()]
    expected = _g16_reference(host[order, :rows]).flatten()
    output = quantize_and_pack_kv_cache(
        src.view(torch.uint8).flatten(), layout="mxfp4_g16_bf16", offsets=offsets, rows=[rows] * count
    )
    assert torch.equal(output.cpu(), expected)
    assert torch.equal(src.cpu(), host)


@pytest.mark.parametrize("device", ["meta", "npu"])
def test_a2_mx_descriptor_bounds(device):
    src = torch.zeros(128 * 1024 + 64, dtype=torch.uint8, device=device)[32:-32]
    assert quantize_and_pack_kv_cache(src, layout="mxfp8_g32_bf16", offsets=[0], rows=[128]).shape == (544 * 128,)
    bad = [
        ("other", [0], [1], []),
        ("mxfp4_g16_bf16", [], [], []),
        ("mxfp4_g16_bf16", [0], [129], []),
        ("mxfp8_g32_bf16", [0], [0], []),
        ("mxfp4_g16_bf16", [0, 1 << 62], [1, 1], []),
        ("mxfp4_g16_bf16", [0, 127 * 1024 + 2], [1, 1], []),
        ("mxfp8_g32_bf16", [2], [128], []),
        ("mxfp4_g16_bf16", [2], [64], []),
        ("mxfp4_g16_bf16", [-32], [1], []),
        ("mxfp4_g16_bf16", [0], [1], [0]),
        ("mxfp4_g32_e8m0", [0, 128], [1], [128]),
        ("mxfp4_g32_e8m0", [0], [1], []),
        ("mxfp4_g32_e8m0", [1], [1], [128]),
        ("mxfp4_g32_e8m0", [0], [1], [129]),
        ("mxfp4_g32_e8m0", [0], [1], [-2]),
        ("mxfp4_g32_e8m0", [0, 128], [1, 1], [128, src.numel()]),
    ]
    for layout, offsets, rows, scale_offsets in bad:
        with pytest.raises(RuntimeError):
            quantize_and_pack_kv_cache(src, layout=layout, offsets=offsets, rows=rows, scale_offsets=scale_offsets)
    with pytest.raises(RuntimeError, match="contiguous"):
        quantize_and_pack_kv_cache(src[::2], layout="mxfp4_g16_bf16", offsets=[0], rows=[1])
    if device == "meta":
        count = 2**32 // (544 * 128) + 1
        with pytest.raises(RuntimeError, match="capacity"):
            quantize_and_pack_kv_cache(src, layout="mxfp8_g32_bf16", offsets=[0] * count, rows=[128] * count)


def test_layout_contract():
    src = torch.empty(1024, dtype=torch.uint8, device="meta")
    with pytest.raises(TypeError):
        quantize_and_pack_kv_cache(src, "mxfp4_g16_bf16", [0], [1])
    with pytest.raises(RuntimeError, match="unsupported KV cache layout"):
        quantize_and_pack_kv_cache(src, layout="long", offsets=[0], rows=[1])
    with pytest.raises(RuntimeError, match="descriptor lengths"):
        quantize_and_pack_kv_cache(src, layout="mxfp4_g32_e8m0", offsets=[0], rows=[1])
    packed = torch.ops._C_ascend.quantize_and_pack_kv_cache(src, layout="mxfp4_g16_bf16", offsets=[0], rows=[1])
    assert packed.shape == (320,)
