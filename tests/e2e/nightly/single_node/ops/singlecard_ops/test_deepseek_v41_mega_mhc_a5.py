# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module

import pytest
import torch
import torch_npu

from vllm_ascend.models.deepseek_v41.input_projections import Q_A_WIDTH, SWA_KV_WIDTH, project_qkv
from vllm_ascend.models.deepseek_v41.mega_mhc import mega_mhc, mega_mhc_qkv
from vllm_ascend.ops.third_party_ops.deep_gemm import supports_deepgemm_mega_mhc


def test_bf16_mega_mhc_shifted_mix():
    if not supports_deepgemm_mega_mhc():
        pytest.skip("MegaMHC requires Ascend 950 with 32 or 36 Cube cores and the optional DeepGEMM-Ascend package")

    # Distinct post and delayed-pre mixes make interchanged arguments observable.
    generator = torch.Generator().manual_seed(41)
    rows, routes, hidden = 8, 4, 5120
    x = torch.randn(rows, hidden, generator=generator).bfloat16()
    residual = torch.randn(rows, routes, hidden, generator=generator).bfloat16()
    pre = torch.rand(rows, routes, generator=generator)
    post = torch.rand(rows, routes, generator=generator)
    comb = torch.rand(rows, routes, routes, generator=generator).softmax(-1)
    projection = torch.zeros(routes * (routes + 2), routes * hidden)
    scale = torch.ones(3)
    base = torch.linspace(-1, 1, projection.shape[0])
    gamma = torch.linspace(0.5, 1.5, hidden).bfloat16()
    eps, iterations = 1e-6, 20
    inputs = (x, residual, pre, post, comb, projection, scale, base, gamma)
    outputs = mega_mhc(*(value.npu() for value in inputs), eps, eps, iterations)

    state = (x.float().unsqueeze(1) * post.unsqueeze(-1) + comb.transpose(1, 2) @ residual.float()).bfloat16()
    collapsed = (state.float() * pre.unsqueeze(-1)).sum(1).bfloat16().float()
    norm = (collapsed * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + eps) * gamma).bfloat16()
    # With zero projection, all new coefficients come from the known bias.
    pre_logits, post_logits, comb_logits = base.split((routes, routes, routes**2))
    mixing = comb_logits.reshape(routes, routes).softmax(-1) + eps
    mixing = mixing / (mixing.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        mixing = mixing / (mixing.sum(-1, keepdim=True) + eps)
        mixing = mixing / (mixing.sum(-2, keepdim=True) + eps)
    torch.testing.assert_close(outputs[0].cpu(), state, rtol=0.008, atol=0.016)
    torch.testing.assert_close(outputs[1].cpu(), norm, rtol=0.016, atol=0.032)
    expected_mixes = (2 * post_logits.sigmoid(), mixing, pre_logits.sigmoid() + eps)
    for output, expected in zip(outputs[2:], expected_mixes, strict=True):
        torch.testing.assert_close(output.cpu(), expected.expand_as(output), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("scale_alg", [None, 0, 1], ids=["decode", "prefill-max-exponent", "prefill-ceil"])
@torch.inference_mode()
def test_flashmla_qkv_quantizes_live_rows_without_padding(monkeypatch, scale_alg):
    if not supports_deepgemm_mega_mhc():
        pytest.skip("Requires Ascend 950 and the optional DeepGEMM-Ascend package")

    quant = import_module("tile_kernels.quant")

    generator = torch.Generator().manual_seed(43)
    rows, hidden, width = 33, 5120, Q_A_WIDTH + SWA_KV_WIDTH
    x = torch.randn(rows, hidden, generator=generator).bfloat16().npu()
    padded_x = torch.nn.functional.pad(x, (0, 0, 0, -rows % 32))
    weight = torch.randn(width, hidden, generator=generator).to(torch.float8_e4m3fn).npu()
    weight_scale = torch.full((hidden // 64, width), 0x7F7F, dtype=torch.int16, device="npu").T

    tile_cast = quant.per_token_cast
    casts = []

    def record_cast(source, **kwargs):
        if scale_alg is None:
            result = tile_cast(source, **kwargs)
        else:
            result = torch_npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg)
        casts.append(result)
        return result

    if scale_alg is None:
        monkeypatch.setattr(quant, "per_token_cast", record_cast)
    prefill_quantize = record_cast if scale_alg is not None else None
    expected = project_qkv(padded_x, weight, weight_scale, prefill_quantize=prefill_quantize)
    actual = project_qkv(x, weight, weight_scale, prefill_quantize=prefill_quantize)

    (padded_fp8, padded_scale), (fp8, scale) = casts
    assert fp8.shape[0] == scale.shape[0] == rows
    torch.testing.assert_close(fp8.cpu().view(torch.uint8), padded_fp8[:rows].cpu().view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(
        scale.cpu().contiguous().view(torch.uint8),
        padded_scale[:rows].cpu().contiguous().view(torch.uint8),
        rtol=0,
        atol=0,
    )
    for candidate, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(candidate.cpu(), reference[:rows].cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "capture"), [(1, False), (8, True), (32, False), (33, False)])
@torch.inference_mode()
def test_mega_mhc_packed_input_feeds_flashmla_qkv(monkeypatch, rows, capture):
    if not supports_deepgemm_mega_mhc():
        pytest.skip("MegaMHC requires Ascend 950 with 32 or 36 Cube cores and the optional DeepGEMM-Ascend package")

    quant = import_module("tile_kernels.quant")

    generator = torch.Generator().manual_seed(42)
    routes, hidden = 4, 5120
    mix_count = routes * (routes + 2)
    inputs = (
        torch.randn(rows, hidden, generator=generator).bfloat16(),
        torch.randn(rows, routes, hidden, generator=generator).bfloat16(),
        torch.rand(rows, routes, generator=generator),
        torch.rand(rows, routes, generator=generator),
        torch.rand(rows, routes, routes, generator=generator).softmax(-1),
        torch.zeros(mix_count, routes * hidden),
        torch.ones(3),
        torch.linspace(-1, 1, mix_count),
        torch.ones(hidden, dtype=torch.bfloat16),
    )
    args = (*(value.npu() for value in inputs), 1e-6, 1e-6, 20)
    width = Q_A_WIDTH + SWA_KV_WIDTH
    weight = torch.randn(width, hidden, generator=generator).to(torch.float8_e4m3fn).npu()
    weight_scale = torch.full((hidden // 64, width), 0x7F7F, dtype=torch.int16, device="npu").T
    reference = mega_mhc(*args)
    expected_qkv = project_qkv(reference[1], weight, weight_scale)

    def unexpected_cast(*args, **kwargs):
        pytest.fail("Packed MegaMHC output must bypass the standalone QKV quantizer")

    monkeypatch.setattr(quant, "per_token_cast", unexpected_cast)

    def run():
        *outputs, activation, gemm_scale = mega_mhc_qkv(*args)
        projected = project_qkv(outputs[1], weight, weight_scale, packed_input=(activation, gemm_scale))
        return outputs, projected

    actual, actual_qkv = run()
    if capture:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual, actual_qkv = run()
        graph.replay()

    for candidate, expected in zip((*actual, *actual_qkv), (*reference, *expected_qkv), strict=True):
        torch.testing.assert_close(candidate.cpu(), expected.cpu(), rtol=0, atol=0)
