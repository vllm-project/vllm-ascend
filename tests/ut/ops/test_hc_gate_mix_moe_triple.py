# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for hc_gate_mix_moe_triple and MoE prequantized shared-expert plumbing."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.models.qwen4_exp.hc_fused import PreparedMoEBlockInput
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.ops.triton.qwen4_exp.hc import hc_gate_mix, hc_gate_mix_moe_triple


def test_hc_gate_mix_moe_triple_cpu_parity_and_edges():
    torch.manual_seed(7)
    x = torch.randn((5, 256), dtype=torch.bfloat16)
    gate = torch.randn((5, 256), dtype=torch.bfloat16)
    ew = torch.randn((1, 64), dtype=torch.bfloat16)
    # Row 2 all-zero, row 3 tiny magnitude near BF16 subnormal threshold
    x[2].zero_()
    x[3].fill_(1.0)
    gate[3].fill_(-87.0)

    mixed, quant, scale, gate_out = hc_gate_mix_moe_triple(x, gate, ew, hc_count=4)
    ref_mixed = hc_gate_mix(x, gate, 4)
    ref_gate = F.linear(ref_mixed.float(), ew.float()).to(torch.bfloat16)

    assert torch.equal(mixed, ref_mixed)
    assert quant.dtype == torch.int8
    assert scale.dtype == torch.float32
    assert gate_out.shape == (5, 1)
    assert torch.isfinite(scale).all()
    assert scale[2].item() == 0.0
    assert torch.count_nonzero(quant[2]).item() == 0
    torch.testing.assert_close(gate_out, ref_gate, rtol=1e-3, atol=1e-3)

    # 1D weight shape accepted identically
    m1, q1, s1, g1 = hc_gate_mix_moe_triple(x, gate, ew.view(-1), hc_count=4)
    assert torch.equal(m1, mixed)
    assert torch.equal(q1, quant)
    assert torch.equal(s1, scale)
    assert torch.equal(g1, gate_out)

    # Empty batch
    m0, q0, s0, g0 = hc_gate_mix_moe_triple(
        torch.empty((0, 256), dtype=torch.bfloat16),
        torch.empty((0, 256), dtype=torch.bfloat16),
        ew,
        hc_count=4,
    )
    assert m0.shape == (0, 64) and q0.shape == (0, 64) and s0.shape == (0,) and g0.shape == (0, 1)


def test_hc_gate_mix_moe_triple_validation():
    x = torch.randn((4, 256), dtype=torch.bfloat16)
    g = torch.randn((4, 256), dtype=torch.bfloat16)
    ew = torch.randn((1, 64), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="matching 2D"):
        hc_gate_mix_moe_triple(x, g[:, :128], ew, 4)
    with pytest.raises(ValueError, match="FP16 or BF16"):
        hc_gate_mix_moe_triple(x.float(), g.float(), ew.float(), 4)
    with pytest.raises(ValueError, match="divisible"):
        hc_gate_mix_moe_triple(x, g, ew, 3)
    with pytest.raises(ValueError, match="2048"):
        big = torch.empty((1, 4 * 2049), dtype=torch.bfloat16)
        hc_gate_mix_moe_triple(big, big, torch.empty((1, 2049), dtype=torch.bfloat16), 4)
    with pytest.raises(ValueError, match="shape"):
        hc_gate_mix_moe_triple(x, g, torch.empty((1, 32), dtype=torch.bfloat16), 4)
    with pytest.raises(ValueError, match="inner strides"):
        hc_gate_mix_moe_triple(x[:, ::2], g[:, ::2], torch.empty((1, 32), dtype=torch.bfloat16), 4)


def test_shared_experts_consumes_prequant_and_precomputed_gate():
    called = {"expert_gate": 0}

    def fail_gate(_):
        called["expert_gate"] += 1
        raise AssertionError("expert_gate should be skipped when _precomputed_gate_out matches")

    se = object.__new__(AscendSharedExperts)
    se.layer = SimpleNamespace(expert_gate=fail_gate)
    se._select_mlp_path = lambda: SharedExpertMLPPath.A8_INT_FUSED

    hidden = torch.randn((4, 64), dtype=torch.bfloat16)
    pre_q = torch.randint(-127, 127, (4, 64), dtype=torch.int8)
    pre_s = torch.ones((4,), dtype=torch.float32)
    pre_gate = torch.randn((4, 1), dtype=torch.bfloat16)
    shared_out = torch.randn((4, 64), dtype=torch.bfloat16)

    se._prequant_gate_up = (pre_q, pre_s)
    se._precomputed_gate_out = pre_gate

    got_q, got_s = se._prepare_gate_up_input(hidden)
    assert got_q is pre_q and got_s is pre_s

    gated = se._apply_output_gate(hidden, shared_out)
    assert called["expert_gate"] == 0
    torch.testing.assert_close(gated, F.sigmoid(pre_gate) * shared_out)

    # PreparedMoEBlockInput dataclass integrity + bind_moe_triple_forward dispatch
    from vllm_ascend.models.qwen4_exp.hc_fused import bind_moe_triple_forward

    prepared = PreparedMoEBlockInput(hidden, pre_q, pre_s, pre_gate)
    assert prepared.hidden_states is hidden
    assert prepared.shared_quant is pre_q
    assert prepared.shared_scale is pre_s
    assert prepared.shared_gate_out is pre_gate

    recorded: dict[str, object] = {}

    class DummyMoEBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.is_sequence_parallel = False
            self.replicate_shared_expert = False

        def experts(self, *, hidden_states, router_logits, shared_prequant=None):
            recorded["hidden_states"] = hidden_states
            recorded["router_logits"] = router_logits
            recorded["shared_prequant"] = shared_prequant
            return hidden_states + 1.0

        def forward(self, hidden_states, already_sequence_parallel=False):
            recorded["fallback"] = (hidden_states, already_sequence_parallel)
            return hidden_states

    block = DummyMoEBlock()
    bind_moe_triple_forward(block)
    out = block(prepared)
    assert torch.equal(out, hidden + 1.0)
    assert recorded["shared_prequant"] == (pre_q, pre_s, pre_gate)
    # Plain tensor still hits original forward
    plain_out = block(hidden)
    assert torch.equal(plain_out, hidden)
    assert "fallback" in recorded


def test_ascend_moe_forward_prequant_sets_and_clears_shared_state(monkeypatch):
    import vllm_ascend.ops.fused_moe.fused_moe as fm

    hidden = torch.randn((4, 64), dtype=torch.bfloat16)
    pre_q = torch.randint(-127, 127, (4, 64), dtype=torch.int8)
    pre_s = torch.ones((4,), dtype=torch.float32)
    pre_gate = torch.randn((4, 1), dtype=torch.bfloat16)
    seen: dict[str, object] = {}

    se = SimpleNamespace(multistream_overlap=False, _prequant_gate_up=None, _precomputed_gate_out=None)

    class DummyRunner:
        ascend_shared_experts = se

        def _forward_impl(self, h, r, s_in, ids):
            seen["prequant"] = se._prequant_gate_up
            seen["pregate"] = se._precomputed_gate_out
            return h, r

    runner = DummyRunner()
    monkeypatch.setattr(fm, "_resolve_layer_name", lambda name: f"resolved:{name}")
    monkeypatch.setattr(fm, "get_layer_from_name", lambda name: runner if name == "resolved:L0" else None)

    out_s, out_r = fm._ascend_moe_forward_prequant(hidden, hidden, pre_q, pre_s, pre_gate, "L0", 0)
    assert out_s is hidden and out_r is hidden
    assert seen["prequant"] == (pre_q, pre_s)
    assert seen["pregate"] is pre_gate
    assert se._prequant_gate_up is None
    assert se._precomputed_gate_out is None


def test_hc_gate_mix_moe_triple_zero_group_dim_rejected():
    with pytest.raises(ValueError, match="group_dim"):
        hc_gate_mix_moe_triple(
            torch.empty((4, 0), dtype=torch.bfloat16),
            torch.empty((4, 0), dtype=torch.bfloat16),
            torch.empty((1, 0), dtype=torch.bfloat16),
            4,
        )
