# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_qsa_mxfp4_kv
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 MXFP4 GBSA"
)


def _decode(packed):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    return levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)


@pytest.mark.parametrize("is_hnd", [False, True])
@pytest.mark.parametrize(("dim", "channel_stride"), [(192, 1), (256, 1), (192, 2)])
def test_c4_fused_store_preserves_page_gaps_and_invalid_slots(dim, channel_stride, is_hnd):
    heads = 2
    axes = (heads, 128) if is_hnd else (128, heads)
    widths = (dim // 2, dim // 2, dim // 32)
    generator = torch.Generator().manual_seed(75)
    key = torch.randn(4, heads, dim * 2, generator=generator, dtype=torch.bfloat16).npu()[..., ::2]
    inv = torch.exp2(torch.arange(heads * dim).reshape(heads, dim) % 5 - 2)
    # Exercise independent source strides, per-head scales and exact E2M1 midpoint ties.
    midpoint = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -8.0])
    value = (midpoint.repeat(dim // 8) / inv).bfloat16().npu().expand(4, -1, -1)
    packed, scales = quantize_qsa_mxfp4(key)
    expected_v = torch.tensor([0xA1, 0xC3, 0xE5, 0xF7], dtype=torch.uint8).repeat(4, heads, dim // 8)
    rows = (packed.cpu(), expected_v, scales.view(torch.uint8).flatten(-2).cpu())
    backings = [
        torch.zeros((3, pitch, heads, width * channel_stride), dtype=torch.uint8, device="npu")
        for pitch, width in zip((129, 130, 131), widths)
    ]

    def cache_view(backing):
        return backing[1:, :128].view(2, *axes, backing.shape[-1])[..., ::channel_stride]

    caches = [cache_view(backing) for backing in backings]
    slots = torch.tensor([127, 0, -1, 0, 256, 0, 128, 0], device="npu")[::2]
    store_qsa_mxfp4_kv(key, value, inv.npu(), *caches, slots, is_hnd=is_hnd)
    for backing, row in zip(backings, rows):
        expected = torch.zeros(backing.shape, dtype=torch.uint8)
        expected_cache = cache_view(expected)
        tokens = expected_cache.transpose(1, 2) if is_hnd else expected_cache
        tokens[0, 127], tokens[1, 0] = row[0], row[3]
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [192, 256])
@pytest.mark.parametrize("interleaved", [False, True], ids=["dense", "interleaved"])
def test_c4_cache_and_union_history(dim, interleaved):
    value = torch.tensor([0xA1, 0xC3, 0xE5, 0xF7], dtype=torch.uint8).repeat(dim // 8).npu()
    exponents = (torch.arange(dim) % 3 + 126).to(torch.uint8)
    scales = torch.exp2(exponents.float() - 127)

    generator = torch.Generator().manual_seed(75)
    k = torch.randn(2, 128, 1, dim, dtype=torch.bfloat16, generator=generator)
    # Check the higher FA3 exponent and exact midpoints at several scales.
    powers = torch.exp2(torch.arange(-16, 17)).unsqueeze(1)
    k[1, : len(powers), 0, :32] = 0
    k[1, : len(powers), 0, :4] = powers * torch.tensor([1.875, 0.125, -0.625, 1.25])
    packed_k, ks = quantize_qsa_mxfp4(k.npu())
    ks_bytes = ks.view(torch.uint8).flatten(-2)
    packed_v = value.expand(2, 128, 1, -1).contiguous()
    packed_v[0].zero_()
    if interleaved:
        backing = torch.stack((packed_k, packed_v), dim=1)
        packed_k, packed_v = backing[:, 0], backing[:, 1]
    v_scales = exponents.repeat_interleave(2).expand(2, 2, 1, dim * 2).contiguous().npu()
    fresh_k = torch.full((1, 1, dim), 0.625, dtype=torch.bfloat16)
    fresh_v = -fresh_k
    out_k, out_v = materialize_prepared_pages(
        (packed_k, packed_v, ks_bytes, v_scales),
        (fresh_k.npu(), fresh_v.npu()),
        torch.tensor([1, 0], device="npu"),
        torch.tensor([3], device="npu"),
    )
    amax = k.abs().unflatten(-1, (-1, 32)).amax(-1)
    expected_exp = ((amax / 0.875 + 9.6e-7).log2().floor() - 2).float()
    torch.testing.assert_close(ks_bytes.cpu(), (expected_exp + 127).to(torch.uint8), rtol=0, atol=0)
    key_scales = expected_exp.exp2().repeat_interleave(32, dim=-1)
    # Larger magnitudes come first for midpoint ties in argmin.
    levels = torch.tensor([6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0])
    normalized = k.float() / key_scales
    indices = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(-1)
    quantized = levels[indices] * normalized.sign()
    torch.testing.assert_close(_decode(packed_k.cpu()), quantized, rtol=0, atol=0)
    expected_k = (quantized * key_scales).bfloat16().flip(0)
    expected_v = torch.zeros_like(expected_k)
    expected_v[0] = (_decode(value.cpu()) * scales).bfloat16()
    expected_k[0, 3], expected_v[0, 3] = fresh_k[0], fresh_v[0]
    torch.testing.assert_close(out_k.cpu(), expected_k, rtol=0, atol=0)
    torch.testing.assert_close(out_v.cpu(), expected_v, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [192, 256])
def test_c4_decode_gbsa(dim):
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    q, qs = quantize_qsa_mxfp4(torch.ones(2, 12, dim, device="npu", dtype=torch.bfloat16))
    keys = torch.full((3, 128, 1, dim), -1, dtype=torch.bfloat16)
    keys[0].fill_(1)
    keys[2, 0].fill_(1)
    k = torch.empty(3, 128, 1, dim // 2, dtype=torch.uint8, device="npu")
    v = torch.empty_like(k)
    ks_bytes = torch.empty(3, 128, 1, dim // 32, dtype=torch.uint8, device="npu")
    ks = ks_bytes.view(torch.float8_e8m0fnu).unflatten(-1, (dim // 64, 2))
    target = torch.tensor([-2, 1], dtype=torch.bfloat16).repeat(dim // 2)
    values = (-target).expand_as(keys).clone()
    values[2, 0, 0] = target
    slots = torch.arange(3 * 128, device="npu")
    keys = keys.flatten(0, 1).npu()
    values = values.flatten(0, 1).npu()
    inv = torch.ones(dim, device="npu")

    def store(key_cache, value_cache):
        store_qsa_mxfp4_kv(keys, values, inv, key_cache, value_cache, ks_bytes, slots, is_hnd=False)

    store(k, v)
    vs = torch.full((3, 2, 1, dim, 2), 127, dtype=torch.uint8, device="npu").view(torch.float8_e8m0fnu)
    indices = torch.tensor([[0, -1, -1, -1]] * 2, dtype=torch.int32, device="npu")
    table = torch.tensor([[2], [0]], dtype=torch.int32, device="npu")
    requests = torch.arange(2, device="npu")
    positions = torch.full_like(requests, 3)
    lengths = torch.full_like(requests, 4)

    def decode(key_cache, value_cache):
        out = torch.empty(2, 12, dim, dtype=torch.bfloat16, device="npu")
        return qsa_gbsa_attention(
            q,
            key_cache,
            value_cache,
            indices,
            table,
            requests,
            positions,
            lengths,
            out,
            q_scale=qs,
            k_scale=ks,
            v_scale=vs,
        ).cpu()

    # Request 0 selects the first token by its key. Request 1 has a constant V.
    dense = decode(k, v)
    expected = torch.stack((target, -target))[:, None].expand_as(dense)
    torch.testing.assert_close(dense, expected, rtol=0.18, atol=0)
    for padding_rows in (0, 2):
        # Start inside the backing, as for a layer after the first slab slot.
        backing = torch.zeros(4, 2 * 128 + padding_rows, 1, dim // 2, dtype=torch.uint8, device="npu")
        key_cache, value_cache = backing[1:, :128], backing[1:, 128:256]
        store(key_cache, value_cache)
        torch.testing.assert_close(decode(key_cache, value_cache), dense, rtol=0, atol=0)
