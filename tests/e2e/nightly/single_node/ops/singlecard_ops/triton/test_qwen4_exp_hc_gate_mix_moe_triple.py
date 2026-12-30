# SPDX-License-Identifier: Apache-2.0
"""Single-NPU nightly regression tests for Qwen4Exp hc_gate_mix_moe_triple."""

import pytest
import torch
import torch.nn.functional as F
import torch_npu

from vllm_ascend.ops.triton.qwen4_exp.hc import hc_gate_mix, hc_gate_mix_moe_triple


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "rows,group_dim,hc_count",
    [
        pytest.param(1, 2048, 4, id="decode-1"),
        pytest.param(4, 2048, 4, id="mtp3-4"),
        pytest.param(8, 1536, 4, id="non-pow2-1536"),
        pytest.param(32, 2048, 4, id="decode-32"),
        pytest.param(128, 768, 4, id="non-pow2-768"),
        pytest.param(513, 2048, 4, id="prefill-fallback-513"),
    ],
)
def test_hc_gate_mix_moe_triple_accuracy(rows, group_dim, hc_count, dtype):
    torch.manual_seed(42)
    x_backing = torch.randn((rows, group_dim * hc_count + 16), dtype=dtype, device="npu")
    gate_backing = torch.randn((rows, group_dim * hc_count + 16), dtype=dtype, device="npu")
    x = x_backing[:, : group_dim * hc_count]
    gate = gate_backing[:, : group_dim * hc_count]
    ew = torch.randn((1, group_dim), dtype=dtype, device="npu")
    if rows >= 2:
        x[1].zero_()
    if rows >= 3 and dtype == torch.bfloat16:
        x[2].fill_(1.0)
        gate[2].fill_(-87.0)

    ref_mixed = hc_gate_mix(x, gate, hc_count)
    ref_q, ref_scale = torch_npu.npu_dynamic_quant(ref_mixed)
    ref_gate = F.linear(ref_mixed, ew)

    mixed, quant, scale, gate_out = hc_gate_mix_moe_triple(x, gate, ew, hc_count)

    assert torch.equal(mixed, ref_mixed)
    torch.testing.assert_close(scale, ref_scale, rtol=1e-5, atol=1e-6)
    assert (quant.int() - ref_q.int()).abs().max().item() <= 1
    torch.testing.assert_close(gate_out, ref_gate, rtol=1e-2, atol=1e-2)
    if rows >= 2:
        assert scale[1].item() == 0.0
        assert torch.count_nonzero(quant[1]).item() == 0


@pytest.mark.parametrize("rows", [4, 32])
def test_hc_gate_mix_moe_triple_graph_replay(rows):
    x = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu")
    gate = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu")
    ew = torch.randn((1, 2048), dtype=torch.bfloat16, device="npu")
    holders: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def apply():
        return torch.ops.vllm.qwen4_exp_ascend_hc_gate_mix_moe_triple(x, gate, ew, 4)

    apply()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        holders.append(apply())

    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        x.copy_(torch.randn_like(x))
        x[-1].zero_()
        gate.copy_(torch.randn_like(gate))
        ref = hc_gate_mix_moe_triple(x, gate, ew, 4)
        graph.replay()
        torch.npu.synchronize()
        for actual_t, ref_t in zip(holders[0], ref):
            assert torch.equal(actual_t, ref_t)


def test_hc_gate_mix_moe_triple_compiled_custom_op():
    ew = torch.randn((1, 2048), dtype=torch.bfloat16, device="npu")

    def apply(x, gate):
        return torch.ops.vllm.qwen4_exp_ascend_hc_gate_mix_moe_triple(x, gate, ew, 4)

    compiled = torch.compile(apply, backend="eager", fullgraph=True, dynamic=True)
    for rows in (1, 4, 32, 513):
        x = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu")
        gate = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu")
        ref = hc_gate_mix_moe_triple(x, gate, ew, 4)
        actual = compiled(x, gate)
        for actual_t, ref_t in zip(actual, ref):
            assert torch.equal(actual_t, ref_t)
