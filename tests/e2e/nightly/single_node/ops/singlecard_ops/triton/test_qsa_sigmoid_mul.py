# SPDX-License-Identifier: Apache-2.0
"""QSA gate on real devices, including the public custom-op graph boundary."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.gate import qsa_sigmoid_mul_, qsa_sigmoid_mul_quant

# Exercise semantic boundaries in each supported dtype without multiplying
# every TP width and storage layout by the dtype matrix.
CORE_CASES = [
    pytest.param(1, 768, 1, id="decode"),
    pytest.param(4, 768, 0, id="zero-live"),
    pytest.param(4, 768, 3, id="mtp3-padding"),
    pytest.param(129, 768, 128, id="prefill-tail"),
]
# Keep the TP8/TP1 width endpoints: multi-row tiles and the maximum row tile.
# BF16 covers dtype-independent empty/boundary cases, strided tiles and long prefill.
LAYOUT_CASES = [
    pytest.param(0, 768, 0, 0, id="empty-rows"),
    pytest.param(3, 0, 0, 0, id="empty-width"),
    pytest.param(127, 768, 126, 0, id="below-prefill-threshold"),
    pytest.param(128, 768, 128, 0, id="prefill-threshold"),
    pytest.param(129, 768, 128, 16, id="strided-tp8"),
    pytest.param(129, 6144, 128, 16, id="strided-tp1"),
    pytest.param(4096, 768, 4093, 0, id="long-prefill"),
    pytest.param(4, 6144, 4, 0, id="wide-decode"),
]
TOLERANCES = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


def assert_gate_close(actual, expected):
    if actual.numel() == 0:
        return
    rtol, atol, maximum = TOLERANCES[actual.dtype]
    error = (actual.float() - expected.float()).abs()
    in_tolerance = error <= atol + rtol * expected.float().abs()
    assert in_tolerance.float().mean().item() >= 0.99
    assert error.max().item() <= maximum


def _check_qsa_sigmoid_mul(rows, width, live, dtype, row_padding=0):
    torch.manual_seed(42)
    backing = torch.full((rows, width + row_padding), 19.0, dtype=dtype, device="npu")
    output = backing[:, :width]
    gate_backing = torch.empty_like(backing).uniform_(-8, 8)
    gate = gate_backing[:, :width]
    output.uniform_(-2, 2)
    if width and rows:
        gate[:, 0] = -100
        gate[:, -1] = 100
    # Invalid rows must be zero even if unused storage contains NaNs.
    output[live:] = float("nan")
    gate[live:] = float("nan")
    original_gate = gate.clone()
    expected = torch.zeros_like(output)
    expected[:live] = (output[:live].float() * torch.sigmoid(gate[:live].float())).to(dtype)
    pointer = output.data_ptr()

    assert qsa_sigmoid_mul_(output, gate, live) is None
    assert output.data_ptr() == pointer
    assert_gate_close(output, expected)
    assert torch.count_nonzero(output[live:]).item() == 0
    torch.testing.assert_close(gate, original_gate, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(backing[:, width:], torch.full_like(backing[:, width:], 19), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", TOLERANCES, ids=["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("rows,width,live", CORE_CASES)
def test_qsa_sigmoid_mul(rows, width, live, dtype):
    _check_qsa_sigmoid_mul(rows, width, live, dtype)


@pytest.mark.parametrize("rows,width,live,row_padding", LAYOUT_CASES)
def test_qsa_sigmoid_mul_layout(rows, width, live, row_padding):
    _check_qsa_sigmoid_mul(rows, width, live, torch.bfloat16, row_padding)


@pytest.mark.parametrize("rows", [32, 128])
def test_qsa_sigmoid_mul_graph_replay(rows):
    output = torch.ones((rows, 768), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros_like(output)

    def apply():
        torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(output, gate, rows)

    # Compile before capture; exercise the same registered op used by QSA.
    apply()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        apply()
    for gate_value in (-4.0, 0.0, 4.0):
        output.fill_(2)
        output[-1].zero_()  # Production attention initializes graph padding.
        gate.fill_(gate_value)
        expected = (output.float() * torch.sigmoid(gate.float())).to(output.dtype)
        graph.replay()
        torch.npu.synchronize()
        assert_gate_close(output, expected)
        assert torch.count_nonzero(output[-1]).item() == 0


def test_qsa_sigmoid_mul_compiled_custom_op():
    def apply(output, gate):
        torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(output, gate, output.shape[0])
        return output

    compiled = torch.compile(apply, backend="eager", fullgraph=True, dynamic=True)
    for rows in (1, 4, 32, 128):
        output = torch.full((rows, 768), 2.0, dtype=torch.bfloat16, device="npu")
        gate = torch.full_like(output, 0.5)
        expected = (output.float() * torch.sigmoid(gate.float())).to(output.dtype)
        assert_gate_close(compiled(output, gate), expected)


@pytest.mark.parametrize(
    "shape,gate_shape,live,error",
    [
        ((4, 768), (4, 767), 4, "same shape"),
        ((1, 8193), (1, 8193), 1, "width"),
    ],
)
def test_qsa_sigmoid_mul_invalid_shape(shape, gate_shape, live, error):
    output = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    gate = torch.empty(gate_shape, dtype=output.dtype, device=output.device)
    with pytest.raises(ValueError, match=error):
        qsa_sigmoid_mul_(output, gate, live)


def test_qsa_sigmoid_mul_invalid_inner_stride():
    output = torch.empty((4, 768), dtype=torch.bfloat16, device="npu")
    gate = torch.empty_like(output)
    with pytest.raises(ValueError, match="last dimension"):
        qsa_sigmoid_mul_(output[:, ::2], gate[:, ::2], 4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "rows,width,live",
    [
        pytest.param(1, 768, 1, id="decode-tp8"),
        pytest.param(4, 2048, 4, id="mtp3-2048"),
        pytest.param(4, 2048, 0, id="zero-live"),
        pytest.param(4, 2048, 3, id="mtp3-padding"),
        pytest.param(32, 2048, 32, id="batch32-2048"),
        pytest.param(128, 1536, 125, id="threshold-128"),
        pytest.param(129, 1536, 126, id="prefill-fallback-129"),
    ],
)
def test_qsa_sigmoid_mul_quant_accuracy(rows, width, live, dtype):
    import torch_npu

    torch.manual_seed(42)
    output = torch.empty((rows, width), dtype=dtype, device="npu").uniform_(-2, 2)
    gate = torch.empty((rows, width), dtype=dtype, device="npu").uniform_(-8, 8)
    if rows >= 2 and live >= 2:
        output[1].zero_()
    output[live:] = float("nan")
    gate[live:] = float("nan")
    orig_output = output.clone()
    orig_gate = gate.clone()

    ref_gated = output.clone()
    qsa_sigmoid_mul_(ref_gated, gate, live)
    ref_q, ref_scale = torch_npu.npu_dynamic_quant(ref_gated)

    actual_q, actual_scale = qsa_sigmoid_mul_quant(output, gate, live)

    torch.testing.assert_close(output, orig_output, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(gate, orig_gate, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(actual_scale, ref_scale, rtol=1e-5, atol=1e-6)
    assert (actual_q.int() - ref_q.int()).abs().max().item() <= 1
    if live < rows:
        assert torch.all(actual_scale[live:] == 0.0)
        assert torch.count_nonzero(actual_q[live:]).item() == 0
    if rows >= 2 and live >= 2:
        assert actual_scale[1].item() == 0.0
        assert torch.count_nonzero(actual_q[1]).item() == 0


@pytest.mark.parametrize("rows", [4, 32])
def test_qsa_sigmoid_mul_quant_graph_replay(rows):
    output = torch.ones((rows, 2048), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros_like(output)
    q_holder: list[torch.Tensor] = []
    s_holder: list[torch.Tensor] = []

    def apply():
        return torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_quant(output, gate, rows)

    apply()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q_buf, s_buf = apply()
        q_holder.append(q_buf)
        s_holder.append(s_buf)

    for gate_value in (-4.0, 0.0, 4.0):
        output.fill_(2.0)
        output[-1].zero_()
        gate.fill_(gate_value)
        ref_q, ref_s = qsa_sigmoid_mul_quant(output, gate, rows)
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(q_holder[0], ref_q)
        assert torch.equal(s_holder[0], ref_s)


def test_qsa_sigmoid_mul_quant_compiled_custom_op():
    def apply(output, gate):
        return torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_quant(output, gate, output.shape[0])

    compiled = torch.compile(apply, backend="eager", fullgraph=True, dynamic=True)
    for rows in (1, 4, 32, 128):
        output = torch.full((rows, 2048), 2.0, dtype=torch.bfloat16, device="npu")
        gate = torch.full_like(output, 0.5)
        ref_q, ref_s = qsa_sigmoid_mul_quant(output, gate, rows)
        q, s = compiled(output, gate)
        assert torch.equal(q, ref_q)
        assert torch.equal(s, ref_s)
