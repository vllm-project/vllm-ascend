# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.quantization.nz import cast_mxfp4_swiglu_oai_weight, mxfp8_nz
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env()

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    ("fp4", "expert_list"),
    [(True, False), (False, False), (False, True)],
    ids=["mxfp4_alg2", "mxfp8_alg1", "mxfp8_expert_list"],
)
@pytest.mark.parametrize("group_list_type", [0, 1], ids=["prefix", "count"])
@pytest.mark.parametrize(
    ("n", "padding", "has_tokens"),
    [(128, 0, True), (128, 1, True), (640, 65, True), (6144, 1600, False)],
    ids=["unpadded", "unaligned_tail", "multi_tile_tail", "all_padding"],
)
@torch.inference_mode()
def test_gmm_swiglu_oai_mx_quant(fp4, expert_list, group_list_type, n, padding, has_tokens):
    torch.npu.set_device(0)
    assert enable_custom_op()
    e, k = 3, 128
    expert_counts = [2, 0, 3] if fp4 else [768, 0, 771]
    counts = torch.tensor(expert_counts if has_tokens else [0] * e, dtype=torch.int64)
    m = int(counts.sum())
    input_rows = m + padding
    # Use an isolated K coordinate and different gate/up values per expert and
    # output block so an incorrect NZ orientation cannot give the right result.
    gate = torch.tensor([[1.0, 4.0], [1.0, 1.0], [4.0, 1.0]])
    up = torch.tensor([[2.0, 6.0], [1.0, 1.0], [-6.0, 2.0]])
    gate = gate.repeat(1, n // 128)
    up = up.repeat(1, n // 128)
    magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    columns = torch.cat((gate, up), dim=1).repeat_interleave(32, dim=1)
    x = torch.zeros((input_rows, k), dtype=torch.uint8)
    w = torch.zeros((e, k, n), dtype=torch.uint8)
    if fp4:
        x[:, 33] = 2
        code = torch.searchsorted(magnitudes, columns.abs()).to(torch.uint8)
        w[:, 33] = code | ((columns < 0).to(torch.uint8) << 3)
        x = (x[:, 0::2] | (x[:, 1::2] << 4)).npu()
        w = w.transpose(1, 2)
        w = cast_mxfp4_swiglu_oai_weight((w[:, :, 0::2] | (w[:, :, 1::2] << 4)).contiguous().npu())
        ws = torch.full((e, n, k // 64, 2), 127, dtype=torch.uint8, device="npu")
        ws[0, :, 0, 1] = 126
        ws[2, :, 0, 1] = 128
    else:
        x[:, 33] = 1
        w = w.float()
        w[:, 33] = columns
        x = x.float().to(torch.float8_e4m3fn).npu()
        w = w.to(torch.float8_e4m3fn).npu()
        ws = torch.full((e, k // 64, n, 2), 127, dtype=torch.uint8, device="npu")
        ws[0, 0, :, 1] = 126
        ws[2, 0, :, 1] = 128
    if expert_list:
        # Reverse independently allocated experts, keeping the empty slot in the middle.
        weights = [mxfp8_nz().cast_(expert.clone()) for expert in w.unbind()]
        scales = [scale.clone().view(torch.float8_e8m0fnu) for scale in ws.unbind()]
        weights.reverse()
        scales.reverse()
    else:
        weights, scales = [w if fp4 else mxfp8_nz().cast(w)], [ws]
    xs = torch.full((input_rows, k // 64, 2), 127, dtype=torch.uint8, device="npu")
    xs[:, 0, 1] = 128
    groups = (counts.cumsum(0) if group_list_type == 0 else counts).npu()
    op = torch.ops._C_ascend.gmm_swiglu_oai_mx_quant
    output, scale = op(x, weights, scales, xs, groups, group_list_type=group_list_type)

    # BF16 is the rounding boundary before MX encoding in the original PR.
    dequant = torch.tensor([[1.0], [2.0], [4.0]])
    gate = (gate * dequant).clamp(max=7.0)
    up = (up * dequant).clamp(-7.0, 7.0)
    act = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(torch.bfloat16).float()
    if expert_list:
        act = act.flip(0)
    exponent = torch.ceil(torch.log2(act.abs() / (6 if fp4 else 448)))
    want_scale = ((exponent + 127).to(torch.uint8).repeat_interleave(counts, dim=0)).view(m, n // 128, 2)
    scaled = act * torch.exp2(-exponent)
    if fp4:
        # RNE picks the even code on ties.
        codes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
        nearest = (scaled.abs()[..., None] - magnitudes[codes]).abs().argmin(dim=-1)
        code = codes[nearest].to(torch.uint8)
        code |= (scaled < 0).to(torch.uint8) << 3
        want_output = (code * 17).repeat_interleave(16, dim=1)
        assert output.dtype == torch.float4_e2m1fn_x2
        assert output.shape == (input_rows, n // 4)
    else:
        want_output = scaled.repeat_interleave(32, dim=1).to(torch.float8_e4m3fn).view(torch.uint8)
        assert output.dtype == torch.float8_e4m3fn
        assert output.shape == (input_rows, n // 2)
    want_output = want_output.repeat_interleave(counts, dim=0)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (input_rows, n // 128, 2)
    torch.testing.assert_close(output.view(torch.uint8).cpu()[:m], want_output, rtol=0, atol=0)
    torch.testing.assert_close(scale.view(torch.uint8).cpu()[:m], want_scale, rtol=0, atol=0)
    assert torch.count_nonzero(scale.view(torch.uint8).cpu()[m:]) == 0

    if n == 640:
        # Reuse the same output buffer as valid rows become padding, then live again.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            graph_output, graph_scale = op(x, weights, scales, xs, groups, group_list_type=group_list_type)
        graph.replay()
        torch.testing.assert_close(graph_scale.view(torch.uint8).cpu(), scale.view(torch.uint8).cpu(), rtol=0, atol=0)
        saved_groups = groups.clone()
        groups.zero_()
        graph.replay()
        assert torch.count_nonzero(graph_scale.view(torch.uint8).cpu()) == 0
        groups.copy_(saved_groups)
        graph.replay()
        torch.testing.assert_close(graph_output.view(torch.uint8).cpu()[:m], want_output, rtol=0, atol=0)
        torch.testing.assert_close(graph_scale.view(torch.uint8).cpu(), scale.view(torch.uint8).cpu(), rtol=0, atol=0)
        if expert_list:
            # EPLB can replace a slot's contents without recapturing the graph.
            weights[-1].copy_(weights[0])
            scales[-1].copy_(scales[0])
            graph.replay()
            assert torch.equal(graph_output.view(torch.uint8).cpu()[:m], want_output[:1].expand_as(want_output))
            assert torch.equal(graph_scale.view(torch.uint8).cpu()[:m], want_scale[:1].expand_as(want_scale))

            with pytest.raises(RuntimeError, match="weight_scale"):
                op(x, weights, scales[:-1], xs, groups, group_list_type=group_list_type)
            with pytest.raises(RuntimeError, match="weight_scale"):
                op(x, weights, [*scales[:-1], scales[-1][:, :-1]], xs, groups, group_list_type=group_list_type)
            with pytest.raises(RuntimeError, match="NZ"):
                op(x, [*weights[:-1], w[-1].clone()], scales, xs, groups, group_list_type=group_list_type)


@pytest.mark.parametrize("expert_list", [False, True], ids=["batched", "mxfp8_expert_list"])
def test_gmm_swiglu_oai_mx_quant_meta(expert_list):
    assert enable_custom_op()
    op = torch.ops._C_ascend.gmm_swiglu_oai_mx_quant
    e, k, n = 2, 128, 256
    m = 513 * e
    x = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="meta")
    w = torch.empty((e, k, n), dtype=torch.float8_e4m3fn, device="meta")
    ws = torch.empty((e, k // 64, n, 2), dtype=torch.int8, device="meta")
    xs = torch.empty((m, k // 64, 2), dtype=torch.uint8, device="meta")
    groups = torch.empty(e, dtype=torch.int64, device="meta")

    weights, scales = (list(w.unbind()), list(ws.unbind())) if expert_list else ([w], [ws])
    y, scale = op(x, weights, scales, xs, groups, group_list_type=None)
    assert y.shape == (m, n // 2) and y.dtype == torch.float8_e4m3fn
    assert scale.shape == (m, n // 128, 2) and scale.dtype == torch.float8_e8m0fnu
