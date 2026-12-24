# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm.fused_pre_fc_norms import fused_pre_fc_norms_split
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)

# Require every element to pass the operator quality bar's combined tolerance.
TOLERANCES = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


def _assert_close(actual, expected):
    rtol, atol, max_error = TOLERANCES[actual.dtype]
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert (actual - expected).abs().max().item() <= max_error


def _gemma_rms_norm_ref(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (w.float() + 1.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("num_tokens", "h_emb", "hc_count", "padding", "eps"),
    [
        pytest.param(1, 2560, 4, 0, 1e-6, id="decode"),
        pytest.param(7, 2560, 4, 16, 1e-6, id="strided"),
        pytest.param(129, 2560, 4, 0, 1e-5, id="prefill"),
        pytest.param(5, 513, 2, 16, 1e-5, id="unaligned"),
    ],
)
@torch.inference_mode()
def test_fused_pre_fc_norms_split_matches_reference(dtype, num_tokens, h_emb, hc_count, padding, eps):
    generator = torch.Generator().manual_seed(42)
    h_hid = h_emb * hc_count
    embeds = torch.randn(num_tokens, h_emb, generator=generator).to(dtype)
    hidden = torch.randn(num_tokens, h_hid, generator=generator).to(dtype)
    emb_w = torch.randn(h_emb, generator=generator).mul(0.2).to(dtype)
    hid_w = torch.randn(h_hid, generator=generator).mul(0.2).to(dtype)

    # Make a wrong epsilon, an omitted weight offset and a zero-row NaN observable.
    if num_tokens > 1:
        embeds[0].zero_()
        hidden[0].mul_(eps**0.5)
        emb_w[0] = -1
        hid_w[0] = 0

    def on_device(x, pad):
        # Slice after transfer so a device copy cannot compact the row stride.
        backing = torch.nn.functional.pad(x, (0, pad), value=42).to("npu")
        view = backing[:, : x.size(1)]
        assert view.stride() == (x.size(1) + pad, 1)
        return view

    inputs = (on_device(embeds, padding), on_device(hidden, 2 * padding), emb_w.to("npu"), hid_w.to("npu"))
    emb_out, hid_out = fused_pre_fc_norms_split(*inputs, eps)

    for actual, x, weight in ((emb_out, embeds, emb_w), (hid_out, hidden, hid_w)):
        assert actual.shape == x.shape and actual.dtype == dtype and actual.is_contiguous()
        _assert_close(actual, _gemma_rms_norm_ref(x, weight, eps))
    for device_input, original in zip(inputs, (embeds, hidden, emb_w, hid_w)):
        torch.testing.assert_close(device_input.cpu(), original, rtol=0, atol=0)


@torch.inference_mode()
def test_fused_pre_fc_norms_split_graph_replay():
    # Compare with the two production AscendGemmaRMSNorm calls using the same
    # input addresses but different values on each replay.
    if get_ascend_device_type() != AscendDeviceType.A5:
        assert enable_custom_op(), "The native Gemma RMSNorm baseline requires the Ascend extension"
    eps = 1e-6
    generator = torch.Generator().manual_seed(123)

    def randn(*shape):
        return torch.randn(*shape, generator=generator).to(dtype=torch.bfloat16, device="npu")

    embeds, hidden = randn(8, 2560), randn(8, 10240)
    emb_w, hid_w = randn(2560) * 0.2, randn(10240) * 0.2
    fused_pre_fc_norms_split(embeds, hidden, emb_w, hid_w, eps)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fused_pre_fc_norms_split(embeds, hidden, emb_w, hid_w, eps)

    for _ in range(2):
        embeds.copy_(randn(*embeds.shape))
        hidden.copy_(randn(*hidden.shape))
        expected_emb = DeviceOperator.npu_gemma_rms_norm(embeds, emb_w, eps)
        expected_hid = DeviceOperator.npu_gemma_rms_norm(hidden, hid_w, eps)
        graph.replay()
        _assert_close(outputs[0], expected_emb)
        _assert_close(outputs[1], expected_hid)


def test_fused_pre_fc_norms_split_empty():
    embeds = torch.empty(0, 2560, device="npu")
    hidden = torch.empty(0, 10240, device="npu")
    outputs = fused_pre_fc_norms_split(embeds, hidden, embeds.new_empty(2560), hidden.new_empty(10240), 1e-6)
    assert outputs[0].shape == embeds.shape
    assert outputs[1].shape == hidden.shape
