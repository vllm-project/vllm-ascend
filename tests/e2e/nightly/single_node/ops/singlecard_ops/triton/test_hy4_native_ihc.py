# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native iHC operators against independent CPU references on real model shapes."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.hy_v4_flash import ihc
from vllm_ascend.ops.triton.hy_v4_flash.ihc import fused_ihc_pre_tail

pytestmark = [
    pytest.mark.skipif(
        not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
        reason="requires Ascend A5 Triton support",
    ),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


def _check(actual, expected):
    bf16 = actual.dtype == torch.bfloat16
    actual, expected = actual.cpu().float(), expected.float()
    error = (actual - expected).abs()
    rtol, atol, limit = (2**-6, 2**-6, 1.0) if bf16 else (2**-10, 2**-16, 0.01)
    assert torch.isfinite(actual).all()
    assert ((error <= atol + rtol * expected.abs()).float().mean().item()) >= 0.99
    assert error.max().item() <= limit


@pytest.mark.parametrize("tokens", [1, 48, 96, 192])
@torch.inference_mode()
def test_ihc_decode_fusions_match_fp32_rounding_reference(tokens):
    torch.manual_seed(1024)
    hidden = torch.randn(tokens, 4, 3072).bfloat16()
    mixes = torch.randn(tokens, 24)
    inverse = torch.rand(tokens, 1)
    scales, bias = torch.randn(2), torch.randn(8)
    magnitude, epsilon = 2.0, 1e-5
    pre = torch.sigmoid((mixes[:, :4] * inverse) * scales[0] + bias[:4])
    post = torch.sigmoid((mixes[:, 4:8] * inverse) * scales[1] + bias[4:]) * magnitude + epsilon
    expected = ((pre + epsilon)[..., None] * hidden.float()).sum(1).bfloat16()
    hidden_npu = hidden.npu()
    actual, gates = fused_ihc_pre_tail(
        hidden_npu, mixes.npu(), inverse.npu(), scales.npu(), bias.npu(), magnitude, epsilon
    )
    _check(actual, expected)
    _check(gates, post)
    assert torch.equal(hidden_npu.cpu(), hidden)


@pytest.mark.parametrize(
    "rows,contiguous", [(8, True), (16, True), (32, True), (48, True), (96, True), (192, True), (192, False)]
)
@torch.inference_mode()
def test_precise_decode_mean_matches_single_row_reductions(rows, contiguous):
    torch.manual_seed(1024)
    squares = torch.randn(rows, 24576, device="npu", dtype=torch.float32).square()[:, ::2]
    if contiguous:
        squares = squares.contiguous()
    omitted = rows - 1 if rows == 192 else rows // 2
    selected = list(range(omitted)) + list(range(omitted + 1, rows))
    means = torch.full((rows, 1), -17.0, device="npu")
    expected = torch.cat([squares[row : row + 1].mean(-1, keepdim=True) for row in selected])
    workers = ihc.decode_mean_workers(torch.npu.current_device())
    result = ihc.precise_row_mean(squares, means, selected, workers)
    assert result is means
    assert torch.equal(result[selected].cpu(), expected.cpu())
    _check(result[selected], squares.cpu().double().mean(-1, keepdim=True)[selected].float())
    assert result[omitted].eq(-17).all()


@pytest.mark.parametrize("rows", [2, 6, 18, 24, 36, 63, 64, 96, 127])
@torch.inference_mode()
def test_eager_ihc_rms_matches_single_row_reductions(monkeypatch, rows):
    torch.manual_seed(29075)
    x = torch.randn(rows, 12288, device="npu", dtype=torch.float32)
    batch = SimpleNamespace(
        query_start_loc=(0, rows),
        precise_decode_reqs=(True,),
        prefill_reqs=(False,),
        eager_prompt_tokens_cpu=(1,),
    )
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lambda _: batch)
    expected = torch.cat([row.mean(-1, keepdim=True) for row in x.square().split(1)])
    assert torch.equal(ihc._inverse_rms(x, 1e-6), (expected + 1e-6).rsqrt())


@torch.inference_mode()
def test_decode_ihc_graph_replays_changed_inputs_with_stable_outputs():
    torch.manual_seed(1024)
    hidden = torch.randn(48, 4, 3072).bfloat16()
    mixes, inverse = torch.randn(48, 8), torch.rand(48, 1)
    scales, bias = torch.randn(2), torch.randn(8)
    inputs = tuple(x.npu() for x in (hidden, mixes, inverse, scales, bias))

    def run():
        return fused_ihc_pre_tail(*inputs, 2.0, 1e-5)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
        run()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual, gates = run()
    pointers = tuple(x.data_ptr() for x in (actual, gates))
    for _ in range(2):
        hidden.mul_(0.5)
        mixes.add_(0.125)
        with torch.npu.stream(stream):
            inputs[0].copy_(hidden)
            inputs[1].copy_(mixes)
            graph.replay()
        stream.synchronize()
        pre = ((mixes[:, :4] * inverse) * scales[0] + bias[:4]).sigmoid() + 1e-5
        post = ((mixes[:, 4:] * inverse) * scales[1] + bias[4:]).sigmoid() * 2.0 + 1e-5
        reduced = (hidden.float() * pre[..., None]).sum(1).bfloat16()
        _check(actual, reduced)
        _check(gates, post)
        assert pointers == tuple(x.data_ptr() for x in (actual, gates))
