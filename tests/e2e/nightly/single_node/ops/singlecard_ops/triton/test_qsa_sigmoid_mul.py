# SPDX-License-Identifier: Apache-2.0
"""QSA gate on real devices, including the public custom-op graph boundary."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.broadcast_union_inputs import broadcast_union_inputs
from vllm_ascend.ops.triton.qwen4_exp.gate import (
    qsa_masked_sigmoid_mul_out,
    qsa_sigmoid_mul_,
    qsa_sigmoid_mul_out,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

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


@pytest.mark.parametrize("rows,live", [(16, 13), (257, 250)])
def test_qsa_sigmoid_mul_out_and_masked_out(rows: int, live: int) -> None:
    torch.manual_seed(17)
    width = 2048
    src = torch.empty((live, width), dtype=torch.bfloat16, device="npu").uniform_(-2.0, 2.0)
    gate = torch.empty((rows, width), dtype=torch.bfloat16, device="npu").uniform_(-6.0, 6.0)
    gate[live:] = float("nan")
    output = torch.full((rows, width), 77.0, dtype=torch.bfloat16, device="npu")

    qsa_sigmoid_mul_out(src, gate, output, live)
    expected = torch.zeros_like(output)
    expected[:live] = (src.float() * torch.sigmoid(gate[:live].float())).to(output.dtype)
    assert_gate_close(output, expected)
    assert torch.count_nonzero(output[live:]).item() == 0

    vis = (torch.arange(live, device="npu") % 3 != 1).view(live, 1, 1)
    masked_out = torch.full((rows, 8, 256), 55.0, dtype=torch.bfloat16, device="npu")
    qsa_masked_sigmoid_mul_out(src.view(live, 8, 256), gate.view(rows, 8, 256), vis, masked_out, live)
    exp_masked = expected.view(rows, 8, 256).clone()
    exp_masked[:live] = torch.where(vis, exp_masked[:live], torch.zeros_like(exp_masked[:live]))
    assert_gate_close(masked_out, exp_masked)
    assert torch.count_nonzero(masked_out[live:]).item() == 0


def test_qsa_masked_sigmoid_mul_out_non_viewable_3d_slice_updates_in_place() -> None:
    """Verify non-view-flattenable 3D output slices (e.g. base[:, :, :3]) update caller storage in place."""
    rows, live = 4, 3
    base = torch.full((rows, 2, 4), -13.0, dtype=torch.bfloat16, device="npu")
    out_slice = base[:, :, :3]
    src = torch.tensor(
        [
            [[2.0, -4.0, 6.0], [1.0, -3.0, 5.0]],
            [[-2.0, 4.0, -6.0], [3.0, 1.0, -1.0]],
            [[4.0, 2.0, 1.0], [2.0, 4.0, 8.0]],
        ],
        dtype=torch.bfloat16,
        device="npu",
    )
    gate = torch.zeros((rows, 2, 3), dtype=torch.bfloat16, device="npu")
    gate[live:] = float("nan")
    vis = torch.tensor([True, False, True], device="npu").view(live, 1, 1)

    qsa_masked_sigmoid_mul_out(src, gate, vis, out_slice, live)

    expected = torch.zeros_like(out_slice)
    gated = (src.float() * torch.sigmoid(gate[:live].float())).to(out_slice.dtype)
    expected[:live] = torch.where(vis, gated, torch.zeros_like(gated))
    assert_gate_close(out_slice, expected)
    assert torch.count_nonzero(out_slice[1]).item() == 0
    assert torch.count_nonzero(out_slice[live:]).item() == 0
    assert torch.equal(base[:, :, 3], torch.full((rows, 2), -13.0, dtype=torch.bfloat16, device="npu"))


def test_qsa_masked_sigmoid_mul_out_rejects_short_mask_or_source() -> None:
    src = torch.ones((4, 2, 16), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros((4, 2, 16), dtype=torch.bfloat16, device="npu")
    out = torch.empty_like(gate)
    short_mask = torch.tensor([True, False, True], device="npu").view(3, 1, 1)
    with pytest.raises(ValueError, match="visible_mask"):
        qsa_masked_sigmoid_mul_out(src, gate, short_mask, out, 4)
    with pytest.raises(ValueError, match="source rows"):
        qsa_masked_sigmoid_mul_out(src[:3], gate, torch.ones((4, 1, 1), dtype=torch.bool, device="npu"), out, 4)
    with pytest.raises(ValueError, match="matching row count"):
        qsa_masked_sigmoid_mul_out(src, gate[:3], torch.ones((4, 1, 1), dtype=torch.bool, device="npu"), out, 4)


@torch.inference_mode()
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("single_tile", [False, True])
def test_broadcast_union_inputs_npu(kv_heads: int, single_tile: bool) -> None:
    """Verify single-tile (1,1,1) and multi-tile NPU replication of UnionSparseGen outputs across kv_heads."""
    init_device_properties_triton()
    gen = torch.Generator(device="cpu").manual_seed(900 + kv_heads + 17 * int(single_tile))
    if single_tile:
        u_idx = torch.randint(-1, 512, (1, 4, 16), generator=gen, dtype=torch.int32).npu()
        u_cnt = torch.randint(0, 16, (1, 4), generator=gen, dtype=torch.int32).npu()
        exact = torch.randint(0, 256, (1, 32, 8), generator=gen, dtype=torch.int32).npu()
    else:
        u_idx = torch.randint(-1, 512, (1, 63, 131), generator=gen, dtype=torch.int32).npu()
        u_cnt = torch.randint(0, 131, (1, 63), generator=gen, dtype=torch.int32).npu()
        exact = torch.randint(0, 256, (1, 503, 37), generator=gen, dtype=torch.int32).npu()
    inputs = (u_idx, u_cnt, exact)
    outputs = broadcast_union_inputs(inputs, kv_heads)
    if kv_heads == 1:
        assert outputs == inputs
    else:
        for act, src in zip(outputs, inputs):
            assert act.is_contiguous()
            assert torch.equal(act, src.expand(kv_heads, *src.shape[1:]).contiguous())
