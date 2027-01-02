# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.models.minimax_m3.minimax_m3_dspark import MiniMaxFlashDSparkForCausalLM
from vllm_ascend.ops.triton.rope import rope_forward_triton
from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import DSparkArgmax
from vllm_ascend.ops.triton.spec_decode.minimax_dspark_qknorm_rope_cache import (
    minimax_dspark_qknorm_rope_cache,
    supports_minimax_dspark_qknorm_rope_cache,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("with_q", [False, True])
@pytest.mark.parametrize("rows", [1, 64, 88])
def test_minimax_dspark_qknorm_rope_cache(with_q, rows):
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
    assert supports_minimax_dspark_qknorm_rope_cache(x, table, pos, slots, *cache)
    assert not supports_minimax_dspark_qknorm_rope_cache(x[:0], table, pos, slots, *cache)
    assert not supports_minimax_dspark_qknorm_rope_cache(x, table, pos, slots[:-1], *cache)
    assert not supports_minimax_dspark_qknorm_rope_cache(x, table, pos, slots, cache[0], cache[0])
    actual = minimax_dspark_qknorm_rope_cache(x, kg, table, pos, slots, *cache, qg)
    torch.testing.assert_close(cache[0], ref[0], rtol=2**-6, atol=2**-6)
    assert torch.equal(cache[1], ref[1])
    if with_q:
        torch.testing.assert_close(actual, q.reshape(rows, 8192), rtol=2**-6, atol=2**-6)
    else:
        assert actual is None


def test_dspark_query_writes_once_and_declines_padding(monkeypatch):
    from vllm.model_executor.layers.attention import attention

    from vllm_ascend.attention import utils as attention_utils
    from vllm_ascend.models.minimax_m3 import minimax_m3_dspark as dspark

    x = torch.ones(2, 9216, device="npu", dtype=torch.bfloat16)
    pos = torch.zeros(2, device="npu", dtype=torch.int64)
    table = torch.zeros((1, 64), device="npu", dtype=x.dtype)
    table[:, :32] = 1
    cache = x.new_zeros((2, 1, 128, 4, 128))
    inner = Mock(layer_name="draft", kv_cache=cache)
    layer = dspark.DSparkDraftAttention.__new__(dspark.DSparkDraftAttention)
    torch.nn.Module.__init__(layer)
    layer.attn = inner
    layer.q_size, layer.kv_size, layer.head_dim = 8192, 512, 128
    layer.q_norm = layer.k_norm = Mock(side_effect=lambda x: x, weight=x.new_zeros(128))
    layer.rotary_emb = Mock(side_effect=lambda pos, q, k: (q, k), cos_sin_cache=table)
    inner._dspark_owner = lambda: layer
    metadata = SimpleNamespace(
        flash_attn_plan=object(), num_actual_tokens=1, slot_mapping=torch.tensor([15, 27], device="npu")
    )
    notify = Mock()
    monkeypatch.setattr(attention, "get_attention_context", lambda _: (metadata, inner, cache, None))
    monkeypatch.setattr(attention_utils, "notify_kv_cache_written", notify)
    dspark._dspark_query(x, pos, dspark._encode_layer_name("draft"))
    assert inner.call_args.args[1] is not None
    assert not cache.any()
    notify.assert_not_called()
    inner.reset_mock()
    metadata.num_actual_tokens = 2
    dspark._dspark_query(x, pos, dspark._encode_layer_name("draft"))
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
    argmax = DSparkArgmax(8, base.size(-1), base.device)
    for step in range(7):
        prev = argmax(base[:, step], bias, out[:, step])
        assert prev.is_contiguous()
        assert torch.equal(prev.cpu(), expected)
        assert torch.equal(out[:, step].cpu(), expected)
        assert (out[:, step + 1 :] == -1).all()


def test_dspark_chain_uses_previous_ids_and_returns_embeddings():
    base = torch.zeros((2, 7, 200064), dtype=torch.bfloat16, device="npu")
    out = torch.full((2, 7), -1, dtype=torch.int64, device="npu")
    prev = torch.tensor([8, 1, 3], dtype=torch.int64, device="npu")
    anchors = torch.tensor([2, 0], dtype=torch.int64, device="npu")

    def bias(embedding):
        return torch.zeros_like(base[:, 0]).scatter_(1, embedding + 1, 1.0)

    model = SimpleNamespace(
        _markov_argmax=DSparkArgmax(2, base.size(-1), base.device),
        markov_embed=lambda ids: ids[:, None].clone(),
        markov_bias=bias,
    )
    sample = MiniMaxFlashDSparkForCausalLM.sample_markov_chain
    spec = SimpleNamespace(
        use_confidence_head=True,
        draft_logits=None,
        acceptance_estimator=None,
        num_speculative_steps=7,
        _sample_logits=Mock(side_effect=AssertionError("Unexpected per-step fallback")),
    )
    embeds = sample(model, spec, base, prev, out, out, out, prev_indices=anchors)
    expected = torch.tensor([[3], [8]]) + torch.arange(7)
    assert torch.equal(embeds.squeeze(-1).cpu(), expected)
    assert torch.equal(out.cpu(), expected + 1)
    spec.draft_logits = object()
    out.fill_(-1)
    assert sample(model, spec, base, prev, out, out, out, prev_indices=anchors) is None
    assert (out == -1).all()
