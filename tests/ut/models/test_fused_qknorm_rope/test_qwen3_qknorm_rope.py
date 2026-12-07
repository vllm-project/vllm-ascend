from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from vllm_ascend.models import qwen3


def test_qwen3_loader_finalization_refreshes_fusion_state(monkeypatch):
    class Norm(torch.nn.Module):
        def process_weights_after_loading(self):
            self.bias_loaded = True

    prepared_state = object()

    def prepare(attention):
        assert attention.q_norm.bias_loaded
        return prepared_state if attention.qk_norm else None

    prepare_mock = Mock(side_effect=prepare)
    monkeypatch.setattr(qwen3, "prepare_qknorm_rope_fusion", prepare_mock)
    attentions = []
    for cls in (qwen3.AscendQwen3Attention, qwen3.AscendQwen3MoeAttention):
        attention = cls.__new__(cls)
        torch.nn.Module.__init__(attention)
        attentions.append(attention)
    model = torch.nn.ModuleList([*attentions, torch.nn.Identity()])
    for attention in model[:2]:
        attention.q_norm = Norm()
        attention.qk_norm = True
    finalize_model_weights(model)

    for attention in model[:2]:
        assert attention._qknorm_rope_fusion_state is prepared_state
        attention.qk_norm = False
    finalize_model_weights(model)

    for attention in model[:2]:
        assert attention._qknorm_rope_fusion_state is None
    assert not hasattr(model[2], "_qknorm_rope_fusion_state")
    assert prepare_mock.call_count == 4


@pytest.mark.parametrize("use_fusion", [False, True])
def test_qwen3_attention_explicit_qknorm_rope_and_fallback(monkeypatch, use_fusion):
    qkv = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)
    q, k, v = qkv.split((8, 4, 4), dim=-1)
    positions = torch.arange(2)
    helper = Mock(return_value=(q, k, v) if use_fusion else None)
    attention = qwen3.AscendQwen3Attention.__new__(qwen3.AscendQwen3Attention)
    torch.nn.Module.__init__(attention)
    attention.qkv_proj = Mock(return_value=(qkv, None))
    attention.q_norm = Mock(side_effect=lambda x: x)
    attention.k_norm = Mock(side_effect=lambda x: x)
    attention.rotary_emb = Mock(side_effect=lambda positions, query, key: (query, key))
    attention.q_size = 8
    attention.kv_size = 4
    attention.head_dim = 4
    attention.attn = Mock(side_effect=lambda query, key, value: query)
    attention.o_proj = Mock(side_effect=lambda output: (output, None))
    attention._qknorm_rope_fusion_state = object()
    monkeypatch.setattr(qwen3, "maybe_fused_qknorm_rope", helper)

    output = attention(positions, torch.empty(2, 8))

    torch.testing.assert_close(output, q)
    attention.qkv_proj.assert_called_once()
    helper.assert_called_once_with(
        qkv,
        positions,
        attention.q_norm,
        attention.k_norm,
        attention.rotary_emb,
        8,
        4,
        4,
        attention._qknorm_rope_fusion_state,
    )
    if use_fusion:
        attention.q_norm.assert_not_called()
        attention.k_norm.assert_not_called()
        attention.rotary_emb.assert_not_called()
    else:
        attention.q_norm.assert_called_once()
        attention.k_norm.assert_called_once()
        attention.rotary_emb.assert_called_once()


@pytest.mark.parametrize(
    ("model_cls", "base_cls"),
    [
        (qwen3.AscendQwen3Attention, qwen3.Qwen3Attention),
        (qwen3.AscendQwen3MoeAttention, qwen3.Qwen3MoeAttention),
    ],
)
@pytest.mark.parametrize(("state", "qk_norm"), [(None, True), (object(), False)])
def test_qwen3_attention_without_explicit_fusion_uses_original_forward(
    monkeypatch, model_cls, base_cls, state, qk_norm
):
    attention = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(attention)
    attention._qknorm_rope_fusion_state = state
    attention.qk_norm = qk_norm
    positions = torch.arange(2)
    hidden_states = torch.empty(2, 8)
    expected = torch.zeros_like(hidden_states)
    original = Mock(return_value=expected)
    helper = Mock()
    monkeypatch.setattr(base_cls, "forward", original)
    monkeypatch.setattr(qwen3, "maybe_fused_qknorm_rope", helper)

    assert attention(positions, hidden_states) is expected
    original.assert_called_once_with(positions, hidden_states)
    helper.assert_not_called()
