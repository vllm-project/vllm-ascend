# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.gdn_replay import ascendc_decode
from vllm_ascend.ops.triton.gdn.replay import replay_decode, reset_replay


@pytest.mark.parametrize("length", [16, 4, 8, 32])
@pytest.mark.parametrize("decode", [replay_decode, ascendc_decode])
def test_replay(length, decode):
    torch.manual_seed(42)
    state = torch.randn(4, 3, 128, 128)[:, :2] * 0.01
    ref = state.clone()
    cache = state.to("npu")
    history = torch.zeros(4, 3, 40 + 256 * length, device="npu")[:, :2]
    for step in range(2 * length + 1):
        ids = [1, 2, 0] if step % 2 == 0 else [3, 1, -1]
        q, k = torch.nn.functional.normalize(torch.randn(2, 3, 1, 128), dim=-1).bfloat16()
        v = torch.randn(3, 2, 128).bfloat16()
        g = -torch.rand(3, 2) * 0.1
        beta = torch.rand(3, 2)
        result = decode(
            q.npu(),
            k.npu(),
            v.npu(),
            cache,
            g=g.npu(),
            beta=beta.npu(),
            ssm_state_indices=torch.tensor(ids, device="npu", dtype=torch.int32),
            history=history,
        ).cpu()
        for i, slot in enumerate(ids[:2]):
            ref[slot] *= g[i].exp()[:, None, None]
            delta = (v[i].float() - ref[slot] @ k[i, 0].float()) * beta[i, :, None]
            ref[slot] += delta[:, :, None] * k[i].float()
            expected = (ref[slot] @ q[i, 0].float()) / 128**0.5
            torch.testing.assert_close(result[i].float(), expected, atol=2e-4, rtol=5e-3)
        assert result[2].count_nonzero() == 0
        if (step + 1) % length == 0:
            torch.testing.assert_close(cache[1].cpu(), ref[1], atol=2e-5, rtol=1e-4)
        elif step < length:
            torch.testing.assert_close(cache[1].cpu(), state[1])
    torch.testing.assert_close(cache[0].cpu(), state[0])


@pytest.mark.parametrize("decode", [replay_decode, ascendc_decode])
def test_graph_replay_and_slot_reuse(decode):
    state = torch.zeros(4, 1, 128, 128, device="npu")
    history = torch.zeros(4, 1, 1064, device="npu")
    slots = torch.zeros(1, device="npu", dtype=torch.int32)
    key = torch.zeros(1, 1, 128, device="npu", dtype=torch.bfloat16)
    key[..., 0] = 1
    value = torch.ones_like(key)
    g = torch.zeros(1, 1, device="npu")
    beta = torch.full_like(g, 0.5)

    def run():
        return decode(key, key, value, state, g=g, beta=beta, ssm_state_indices=slots, history=history)

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    for slot, step in [(1, 1), (2, 1), (1, 2), (1, 3), (1, 4), (2, 2), (1, 5)]:
        slots.fill_(slot)
        graph.replay()
        expected = (1 - 0.5**step) / 128**0.5
        torch.testing.assert_close(output.float().cpu(), torch.full((1, 1, 128), expected), atol=4e-4, rtol=0)
    state[2].zero_()
    reset_replay(history, torch.tensor([2, -1], device="npu", dtype=torch.int32))
    assert history[1, 0, 0].cpu().item() == 1
    slots.fill_(2)
    graph.replay()
    torch.testing.assert_close(output.float().cpu(), torch.full((1, 1, 128), 0.5 / 128**0.5), atol=4e-4, rtol=0)


@pytest.mark.parametrize("decode", [replay_decode, ascendc_decode])
def test_replay_raw_inputs(decode):
    from fla_npu.ops.ascendc import recurrent_gated_delta_rule

    torch.manual_seed(42)
    q, k = torch.randn(2, 4, 4, 128, dtype=torch.bfloat16).npu()
    v = torch.randn(4, 8, 128, dtype=torch.bfloat16).npu()
    q, k, v = torch.cat([q, k, v], dim=1).split([4, 4, 8], dim=1)
    g, beta = torch.randn(2, 4, 8, dtype=torch.bfloat16).npu()
    cache = 0.05 * torch.randn(5, 8, 128, 128).npu()
    history = torch.zeros(5, 8, 4136, device="npu")
    kwargs = dict(
        g=g,
        beta=beta,
        ssm_state_indices=torch.arange(1, 5, device="npu", dtype=torch.int32),
        actual_seq_lengths=torch.tensor([0, 1, 1, 1, 1], device="npu", dtype=torch.int32),
        scale=128**-0.5,
        A_log=torch.randn(8).npu(),
        dt_bias=torch.randn(8).npu(),
        use_gate_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    expected = recurrent_gated_delta_rule(q, k, v, cache.clone(), **kwargs)
    actual = decode(q, k, v, cache, history=history, **kwargs)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=5e-3)


def test_replay_packed_gates(monkeypatch):
    from vllm_ascend.ops import gdn_replay

    torch.manual_seed(42)
    q, k, v = torch.randn(3, 16, 128, dtype=torch.bfloat16).npu().split([4, 4, 8], dim=1)
    a, b = torch.randn(3, 16, dtype=torch.bfloat16).npu().chunk(2, dim=1)
    state = torch.zeros(4, 8, 128, 128, device="npu")
    ref_state = state.clone()
    hist = torch.zeros(4, 8, 1064, device="npu")
    ref_hist = hist.clone()
    opts = dict(use_gate_in_kernel=True, A_log=torch.randn(8).npu(), dt_bias=torch.randn(8).npu())
    slots = torch.tensor([3, 1, 0], device="npu", dtype=torch.int32)
    qn, kn, decay, rate = gdn_replay.prepare_replay(q, k, a, b, opts)

    def unexpected_prepare(*args):
        pytest.fail("packed gates should use the fused Ascend C path")

    monkeypatch.setattr(gdn_replay, "prepare_replay", unexpected_prepare)
    for _ in range(5):
        expected = torch.ops._C_ascend.gdn_replay(qn, kn, v, decay, rate, slots, ref_state, ref_hist)
        actual = ascendc_decode(q, k, v, state, g=a, beta=b, history=hist, ssm_state_indices=slots, **opts)
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=5e-3)
    torch.testing.assert_close(state, ref_state, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(hist, ref_hist, atol=2e-5, rtol=1e-4)


def test_replay_mixed_reset():
    state = torch.zeros(5, 8, 128, 128, device="npu")
    history = torch.zeros(5, 8, 1064, device="npu")
    history[:, :, 0].fill_(2)
    q = torch.zeros(1, 4, 128, dtype=torch.bfloat16, device="npu")
    v = torch.zeros(1, 8, 128, dtype=torch.bfloat16, device="npu")
    g = torch.zeros(1, 8, device="npu")
    ascendc_decode(
        q,
        q,
        v,
        state,
        g=g,
        beta=g,
        ssm_state_indices=torch.tensor([1], device="npu", dtype=torch.int32),
        history=history,
        reset_indices=torch.tensor([0, 2, -1, 4], device="npu", dtype=torch.int64),
    )
    expected = torch.tensor([2.0, 3.0, 0.0, 2.0, 0.0])[:, None].expand(5, 8)
    torch.testing.assert_close(history[:, :, 0].cpu(), expected)


@pytest.mark.parametrize("batch", [1, 9, 55, 112])
@pytest.mark.parametrize("length", [4, 16])
def test_replay_compact_k(batch, length):
    torch.manual_seed(42)
    state = (torch.randn(batch + 2, 8, 128, 128) * 0.01).npu()
    states = [state, state.clone()]
    full, compact = [torch.zeros(batch + 2, 8, width, device="npu") for width in (40 + 256 * length, 40 + 192 * length)]
    ids = torch.arange(1, batch + 1, dtype=torch.int32).npu()
    opts = dict(use_gate_in_kernel=True, A_log=torch.randn(8).npu(), dt_bias=torch.randn(8).npu())
    for step in range(3 * length + 1):
        q, k, v = torch.randn(batch, 16, 128, dtype=torch.bfloat16).npu().split([4, 4, 8], dim=1)
        if step == 0:
            k[0, 0].zero_()
        a, b = torch.randn(batch, 16, dtype=torch.bfloat16).npu().chunk(2, dim=1)
        slots = ids.clone()
        if batch > 1:
            slots[-1] = -1 if step % 2 else 0
            if step % 3 == 0:
                slots[0] = batch + 1
        y = [
            ascendc_decode(q, k, v, st, g=a, beta=b, history=h, ssm_state_indices=slots, **opts)
            for st, h in zip(states, (full, compact), strict=True)
        ]
        assert torch.equal(y[0].view(torch.int16), y[1].view(torch.int16))
        assert torch.equal(states[0].view(torch.int32), states[1].view(torch.int32))
        ref, packed = full.cpu(), compact.cpu()
        assert torch.equal(ref[..., 0], packed[..., 0])
        gate = max(8, length)
        assert torch.equal(ref[..., 8 : 7 + length], packed[..., gate : gate + length - 1])
        for j in range(length - 1):
            raw = packed[..., 40 + j * 64 : 104 + j * 64].view(torch.bfloat16)
            key = raw.float() * packed[..., 1 + j : 2 + j]
            offset = 40 + 256 * j
            assert torch.equal(key.view(torch.int32), ref[..., offset : offset + 128].view(torch.int32))
            start = 40 + 64 * length + 128 * j
            delta = packed[..., start : start + 128]
            assert torch.equal(delta.view(torch.int32), ref[..., offset + 128 : offset + 256].view(torch.int32))
