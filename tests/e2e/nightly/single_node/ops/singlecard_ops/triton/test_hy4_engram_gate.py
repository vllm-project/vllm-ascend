# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch
import torch_npu
from vllm.models.hy_v4_flash.common.engram_ops import gated_update

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import engram_gate as engram_gate_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("tokens", [1, 32, 512])
@torch.inference_mode()
def test_residual_matches_reference(tokens):
    generator = torch.Generator().manual_seed(1024)
    width, channels, heads = 3072, 4, 16
    eps = torch.finfo(torch.float32).eps
    value = torch.randn(tokens, width, generator=generator).bfloat16().float()
    expected_gate = torch.rand(tokens, channels, generator=generator)
    gate = expected_gate.to("npu")
    hidden = torch.randn(tokens, channels, width, generator=generator).bfloat16() * 0.1
    hashes = torch.zeros(tokens, heads, dtype=torch.int32)
    inverse = (value.square().mean(-1) + eps).rsqrt()
    gamma = torch.rand(width, generator=generator) + 0.5
    scales = torch.rand(channels, width, generator=generator) * 0.1
    hashes[0] = -1
    residual = ((expected_gate.float()[..., None] + scales) * ((gamma * value) * inverse[:, None])[:, None]).bfloat16()
    residual.masked_fill_((hashes < 0).all(-1)[:, None, None], 0)
    expected = hidden + residual
    actual = engram_gate_ops.engram_residual(
        hidden.to("npu"),
        hashes.to("npu"),
        gate,
        scales.to("npu"),
        value.to("npu"),
        gamma=gamma.to("npu"),
        inverse=inverse.to("npu"),
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1


@pytest.mark.parametrize(
    "backend,tokens,inactive",
    [
        ("decode", 1, False),
        ("decode", 1, True),
        ("decode", 32, True),
        ("decode", 512, True),
        ("decode", 2048, True),
        ("decode", 4096, True),
        ("prefill", 512, True),
        ("prefill", 4096, True),
        ("prefill", 4097, True),
        ("prefill", 8192, True),
        ("prefill", 16384, True),
    ],
)
@torch.inference_mode()
def test_gated_update_matches_reference(backend, tokens, inactive):
    generator = torch.Generator().manual_seed(1024)
    width, channels, heads = 3072, 4, 16
    eps = torch.finfo(torch.float32).eps
    packed = torch.randn(tokens, channels + 1, width, generator=generator).bfloat16()
    hidden = torch.randn(tokens, channels, width, generator=generator).bfloat16()
    key_gamma = (torch.rand(channels, width, generator=generator) + 0.5).bfloat16()
    query_gamma = (torch.rand(channels, width, generator=generator) + 0.5).bfloat16()
    pre_gamma = torch.rand(width, generator=generator) + 0.5
    scales = torch.rand(channels, width, generator=generator) * 0.1
    hashes = torch.zeros(tokens, heads, dtype=torch.int32)
    if inactive:
        hashes[-1] = -1
    key = packed[:, :channels].float()
    normalized_key = ((key * (key.square().mean(-1, keepdim=True) + eps).rsqrt()) * key_gamma.float()).bfloat16()
    query = hidden.float()
    normalized_query = (
        (query * (query.square().mean(-1, keepdim=True) + eps).rsqrt()) * query_gamma.float()
    ).bfloat16()
    dots = (normalized_key * normalized_query).sum(-1)
    scaled = dots * width**-0.5
    gate = (scaled.abs().clamp_min(1e-6).sqrt() * scaled.sign()).sigmoid()
    value = packed[:, channels].float()
    signal = (pre_gamma * value) * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
    residual = ((gate.float()[..., None] + scales) * signal[:, None]).bfloat16()
    residual.masked_fill_((hashes < 0).all(-1)[:, None, None], 0)
    expected = hidden + residual
    device_hidden, device_packed, device_hashes = hidden.to("npu"), packed.to("npu"), hashes.to("npu")
    kg, qg, pre, offsets = key_gamma.to("npu"), query_gamma.to("npu"), pre_gamma.to("npu"), scales.to("npu")
    if backend == "decode":
        actual = gated_update(device_hidden, device_packed.flatten(1), device_hashes, kg, qg, pre, offsets).cpu()
    else:
        from vllm_ascend.ops.triton.hy_v4_flash.engram_gate import engram_gate_residual, engram_gates, engram_residual

        dots = tuple(
            (
                torch_npu.npu_rms_norm(device_packed[:, channel].contiguous(), kg[channel], eps)[0]
                * torch_npu.npu_rms_norm(device_hidden[:, channel].contiguous(), qg[channel], eps)[0]
            ).sum(-1)
            for channel in range(channels)
        )
        v = device_packed[:, channels].contiguous()
        if tokens <= 4096:
            inverse = torch_npu.npu_rms_norm(v.float(), pre, eps)[1]
            actual = engram_gate_residual(
                device_hidden, device_hashes, dots, offsets, v, pre, inverse, width**-0.5
            ).cpu()
        else:
            inverse = (v.float().square().mean(-1, keepdim=True) + eps).rsqrt()
            signal = (pre * v.float()) * inverse
            previous = engram_residual(
                device_hidden, device_hashes, engram_gates(dots, width**-0.5), offsets, signal
            ).cpu()
            actual = engram_gate_residual(
                device_hidden, device_hashes, dots, offsets, v, pre, inverse, width**-0.5
            ).cpu()
            assert torch.equal(actual, previous)
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1
    if inactive:
        torch.testing.assert_close(actual[-1], hidden[-1], rtol=0, atol=0)


@torch.inference_mode()
def test_engram_residual_int64_token_offsets():
    """Regression: (token * CHANNELS + channel) * WIDTH must not overflow int32."""
    # width=5120, channels=4 -> stride=20480; crosses 2^31 at token 104,858.
    tokens, channels, width, heads = 104864, 4, 5120, 8
    hidden = torch.ones((tokens, channels, width), dtype=torch.bfloat16, device="npu")
    hashes = torch.zeros((tokens, heads), dtype=torch.int32, device="npu")
    gates = torch.ones((tokens, channels), dtype=torch.bfloat16, device="npu")
    scales = torch.zeros((channels, width), dtype=torch.bfloat16, device="npu")
    signal = torch.full((tokens, width), 2.0, dtype=torch.bfloat16, device="npu")
    actual = engram_gate_ops.engram_residual(hidden, hashes, gates, scales, signal)
    probe = [104856, 104858, 104863]
    expected = torch.full((len(probe), channels, width), 3.0, dtype=torch.bfloat16)
    torch.testing.assert_close(actual[probe].cpu(), expected, rtol=0, atol=0)
