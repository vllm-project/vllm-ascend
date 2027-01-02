# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm import fused_pre_fc_norms as norms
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
        pytest.param(163, 2560, 4, 0, 1e-5, id="prefill-tail"),
        pytest.param(321, 2560, 4, 16, 1e-6, id="strided-prefill"),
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


@pytest.mark.parametrize("num_cores", [32, 40])
@pytest.mark.parametrize(
    ("delta", "emb_pad", "hid_pad", "expected"),
    [
        (-1, 0, 0, "split"),
        (0, 0, 0, "persistent"),
        (1, 0, 0, "persistent"),
        (0, 16, 0, "split"),
        (0, 0, 16, "split"),
    ],
)
def test_pre_fc_norm_dispatch(monkeypatch, num_cores, delta, emb_pad, hid_pad, expected):
    # Both schedules produce the same values, so check the actual launch and grid.
    n = 4 * num_cores + delta
    launches = []

    def launcher(name, grid_size):
        return {(grid_size,): lambda *args, **kwargs: launches.append(name)}

    monkeypatch.setattr(norms, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(norms, "get_vectorcore_num", lambda: num_cores)
    monkeypatch.setattr(norms, "_fused_pre_fc_norms_split_kernel", launcher("split", 2 * n))
    monkeypatch.setattr(norms, "_fused_pre_fc_norms_persistent_kernel", launcher("persistent", num_cores))

    def matrix(width, padding):
        return torch.empty(n, width + padding, dtype=torch.bfloat16, device="meta")[:, :width]

    embeds, hidden = matrix(2560, emb_pad), matrix(10240, hid_pad)
    fused_pre_fc_norms_split(embeds, hidden, embeds.new_empty(2560), hidden.new_empty(10240), 1e-6)
    assert launches == [expected]


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 rounds the native scale in BF16")
@pytest.mark.parametrize("delta", [-1, 0], ids=["split", "persistent"])
@torch.inference_mode()
def test_pre_fc_norm_a5_bf16_scale_rounding(delta):
    # Import after ops initialization to avoid a circular import.
    from vllm_ascend.device.device_op import DeviceOperator

    norms.init_device_properties_triton()
    n = 4 * norms.get_vectorcore_num() + delta
    eps = 1e-6
    # 1 + 1/256 is exactly halfway between adjacent BF16 values at 1.
    pair = torch.tensor([1, 2], dtype=torch.bfloat16, device="cpu")
    xs = [pair.repeat(n, width // 2) for width in (2560, 10240)]
    weights = [x.new_full((x.size(1),), 1 / 256) for x in xs]
    device_xs = [x.npu() for x in xs]
    device_weights = [w.npu() for w in weights]
    outputs = fused_pre_fc_norms_split(*device_xs, *device_weights, eps)

    for out, x, w, device_x, device_w in zip(outputs, xs, weights, device_xs, device_weights):
        native = DeviceOperator.npu_gemma_rms_norm(device_x, device_w, eps)
        _assert_close(out, native)
        _assert_close(out, _gemma_rms_norm_ref(x, w, eps))


@pytest.mark.parametrize("num_tokens", [8, 159, 160, 161, 320, 321, 322, 323])
@torch.inference_mode()
def test_fused_pre_fc_norms_split_graph_replay(num_tokens):
    # Load the native baseline after ops initialization to avoid a circular import.
    from vllm_ascend.device.device_op import DeviceOperator

    # Compare with the two production AscendGemmaRMSNorm calls using the same
    # input addresses but different values on each replay. Cover all four
    # embedding tile remainders in the persistent kernel.
    if get_ascend_device_type() != AscendDeviceType.A5:
        assert enable_custom_op(), "The native Gemma RMSNorm baseline requires the Ascend extension"
    eps = 1e-6
    generator = torch.Generator().manual_seed(123)

    def randn(*shape):
        return torch.randn(*shape, generator=generator).to(dtype=torch.bfloat16, device="npu")

    embeds, hidden = randn(num_tokens, 2560), randn(num_tokens, 10240)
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


@pytest.mark.parametrize(
    ("n", "width", "stride", "expected"),
    [
        (2, 8, 2**31 - 8, False),
        (2, 8, 2**31 - 7, True),
        (2**29, 4, 0, False),
        (2**29 + 1, 4, 0, True),
    ],
)
def test_pre_fc_norm_offset_width(n, width, stride, expected):
    assert norms._needs_wide_offsets(n, width, stride) is expected


@pytest.mark.parametrize(
    ("num_tokens", "width", "dtype", "padding", "wide"),
    [
        pytest.param(32768, 64, torch.float16, 0, False, id="capped-split"),
        pytest.param(32769, 64, torch.bfloat16, 16, False, id="capped-strided"),
        pytest.param(321, 64, torch.bfloat16, 16, True, id="strided-wide"),
        pytest.param(323, 2560, torch.bfloat16, 0, True, id="persistent-wide-tail"),
    ],
)
@torch.inference_mode()
def test_pre_fc_norm_large_layouts(monkeypatch, num_tokens, width, dtype, padding, wide):
    # Exercise both wide variants with small allocations, including a partial embedding tile.
    if wide:
        monkeypatch.setattr(norms, "_INT32_MAX", 65535)
    generator = torch.Generator().manual_seed(73)

    def randn(*shape):
        return torch.randn(*shape, generator=generator).to(dtype)

    xs = [randn(num_tokens, h + padding).npu()[:, :h] for h in (width, width * 4)]
    weights = [randn(x.size(1)).npu() for x in xs]
    outputs = fused_pre_fc_norms_split(*xs, *weights, 1e-6)
    for out, x, w in zip(outputs, xs, weights):
        _assert_close(out, _gemma_rms_norm_ref(x.cpu(), w.cpu(), 1e-6))


@pytest.mark.parametrize("eps", [0.0, -1e-6, float("inf"), float("nan")])
def test_pre_fc_norm_invalid_epsilon(eps):
    x = torch.empty(2, 32, device="npu")
    w = x.new_empty(32)
    with pytest.raises(ValueError, match="finite positive epsilon"):
        fused_pre_fc_norms_split(x, x, w, w, eps)


@pytest.mark.parametrize("branch", [0, 1])
def test_pre_fc_norm_invalid_dtype(branch):
    x = torch.empty(2, 32, device="npu", dtype=torch.float32)
    w = x.new_empty(32)
    inputs = [x, x, w, w]
    inputs[branch] = x.int()
    with pytest.raises(ValueError, match="FP16, BF16 or FP32"):
        fused_pre_fc_norms_split(*inputs, 1e-6)
    inputs[branch] = x
    inputs[branch + 2] = w.half()
    with pytest.raises(ValueError, match="match its input dtype"):
        fused_pre_fc_norms_split(*inputs, 1e-6)
