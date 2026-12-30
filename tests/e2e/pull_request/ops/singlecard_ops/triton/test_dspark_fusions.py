# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.models.minimax_m3.minimax_m3_dspark import _sample_markov_chain
from vllm_ascend.ops.triton.rope import rope_forward_triton
from vllm_ascend.ops.triton.spec_decode.dspark_add_argmax import DSparkGreedyWorkspace
from vllm_ascend.ops.triton.spec_decode.dspark_qkv import dspark_qkv, supports_dspark_qkv
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("with_q", [False, True])
@pytest.mark.parametrize("rows", [1, 64, 88])
def test_dspark_qkv(with_q, rows):
    init_device_properties_triton()
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(rows, 9216, generator=rng).bfloat16().npu()
    kg, qg = (1 + torch.randn(2, 128, generator=rng) * 0.2).bfloat16().npu().unbind()
    angles = torch.randn(128, 32, generator=rng)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16().npu()
    pos = torch.arange(rows, device="npu", dtype=torch.int64)
    slots = torch.arange(127, 127 + rows, device="npu", dtype=torch.int32)
    if rows > 1:
        slots[-1] = -1
    cache = torch.full((2, 2, 128, 4, 128), -19.5, device="npu", dtype=x.dtype)
    ref = cache.clone()
    q, k, v = x.view(rows, 72, 128).split([64, 4, 4], dim=1)
    k = torch_npu.npu_rms_norm(k.contiguous(), kg, 1e-6)[0]
    if with_q:
        q = torch_npu.npu_rms_norm(q.contiguous(), qg, 1e-6)[0]
        q, k = rope_forward_triton(q, k, cos_sin_cache=table, positions=pos, rope_dim=64)
    else:
        qg = None
        k, _ = rope_forward_triton(k, k.new_empty((rows, 0, 128)), cos_sin_cache=table, positions=pos, rope_dim=64)
    torch_npu.npu_scatter_pa_kv_cache(
        key=k, value=v.contiguous(), key_cache=ref[0], value_cache=ref[1], slot_mapping=slots, cache_mode="Norm"
    )
    assert supports_dspark_qkv(x, kg, table, pos, slots, *cache, qg)
    assert not supports_dspark_qkv(x[:0], kg, table, pos, slots, *cache, qg)
    assert not supports_dspark_qkv(x, kg, table, pos, slots[:-1], *cache, qg)
    assert not supports_dspark_qkv(x, kg, table, pos, slots, cache[0], cache[0], qg)
    actual = dspark_qkv(x, kg, table, pos, slots, *cache, qg)
    torch.testing.assert_close(cache[0], ref[0], rtol=2**-6, atol=2**-6)
    assert torch.equal(cache[1], ref[1])
    if with_q:
        torch.testing.assert_close(actual, q.reshape(rows, 8192), rtol=2**-6, atol=2**-6)
    else:
        assert actual is None


def test_dspark_query_writes_once_and_declines_padding(monkeypatch):
    from vllm_ascend.models.minimax_m3 import dspark_attention as attention

    x = torch.ones(2, 9216, device="npu", dtype=torch.bfloat16)
    pos = torch.zeros(2, device="npu", dtype=torch.int64)
    table = torch.zeros((1, 64), device="npu", dtype=x.dtype)
    table[:, :32] = 1
    cache = x.new_zeros((2, 1, 128, 4, 128))
    norm = SimpleNamespace(weight=x.new_zeros(128))
    inner = Mock(layer_name="draft", kv_cache=cache)
    layer = SimpleNamespace(attn=inner, q_norm=norm, k_norm=norm, rotary_emb=SimpleNamespace(cos_sin_cache=table))
    metadata = SimpleNamespace(
        flash_attn_plan=object(), num_actual_tokens=1, slot_mapping=torch.tensor([15, 27], device="npu")
    )
    context = SimpleNamespace(attn_metadata={"draft": metadata})
    notify = Mock()
    monkeypatch.setattr(attention, "_eligible", lambda _: True)
    monkeypatch.setattr(attention, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(attention, "get_forward_context", lambda: context)
    monkeypatch.setattr(attention, "notify_kv_cache_written", notify)
    assert attention.try_query(layer, x, pos) is None
    assert not cache.any()
    notify.assert_not_called()
    metadata.num_actual_tokens = 2
    attention._attention(layer, x, pos)
    notify.assert_called_once_with()
    inner.assert_called_once()
    q, k, v = inner.call_args.args
    assert k is None and v is None
    assert (q == 1).all()
    expected = torch.zeros_like(cache.cpu())
    expected[:, 0, [15, 27]] = 1
    assert torch.equal(cache.cpu(), expected)


def test_dspark_greedy_rounding_and_packed_ids():
    scores = torch.full((6, 200064), -1, dtype=torch.bfloat16)
    bias = torch.zeros_like(scores)
    scores[0, 8191] = scores[0, 8192] = 1
    scores[1].fill_(float("nan"))
    scores[2].fill_(-float("inf"))
    scores[3, -1] = float("inf")
    scores[4, 12] = scores[4, -1] = 1
    bias[4, -1] = 0.001  # Positive in FP32, a tie after BF16 rounding.
    scores[5, 9], scores[5, 42] = float("nan"), 2
    total = scores + bias
    expected = total.masked_fill(total.isnan(), -float("inf")).argmax(-1)
    base = scores[:, None, :].expand(-1, 7, -1).contiguous().npu()
    bias = bias.npu()
    out = torch.full((6, 7), -1, dtype=torch.int64, device="npu")
    ws = DSparkGreedyWorkspace(base)
    assert not ws.try_run(base[:, 0], bias.float(), out[:, 0])
    assert (out == -1).all()
    for step in range(7):
        assert ws.try_run(base[:, step], bias, out[:, step])
        assert torch.equal(ws.prev.cpu(), expected)
        assert torch.equal(out[:, step].cpu(), expected)
        assert (out[:, step + 1 :] == -1).all()


def test_dspark_chain_uses_previous_ids_and_returns_embeddings():
    base = torch.zeros((2, 7, 200064), dtype=torch.bfloat16, device="npu")
    out = torch.full((2, 7), -1, dtype=torch.int64, device="npu")
    prev = torch.tensor([8, 1, 3], dtype=torch.int64, device="npu")
    anchors = torch.tensor([2, 0], dtype=torch.int64, device="npu")

    def bias(embedding):
        return torch.zeros_like(base[:, 0]).scatter_(1, embedding + 1, 1.0)

    spec = SimpleNamespace(
        model=SimpleNamespace(markov_embed=lambda ids: ids[:, None].clone(), markov_bias=bias),
        use_confidence_head=True,
        draft_logits=None,
        _draft_topk=None,
        acceptance_estimator=None,
        use_acceptance_estimator=False,
        _fuse_markov_bias=False,
        num_speculative_steps=7,
        _sample_logits=Mock(side_effect=AssertionError("Unexpected per-step fallback")),
    )
    embeds = _sample_markov_chain(spec, base, prev, out, out, out, prev_indices=anchors)
    expected = torch.tensor([[3], [8]]) + torch.arange(7)
    assert torch.equal(embeds.squeeze(-1).cpu(), expected)
    assert torch.equal(out.cpu(), expected + 1)
    spec.draft_logits = object()
    out.fill_(-1)
    assert _sample_markov_chain(spec, base, prev, out, out, out, prev_indices=anchors) is None
    assert (out == -1).all()
