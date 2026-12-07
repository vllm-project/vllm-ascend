from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from vllm_ascend.models import qwen3, qwen3_vl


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


@pytest.mark.parametrize("prepared, use_fusion", [(True, True), (True, False), (False, False)])
def test_qwen3_attention_explicit_qknorm_rope_and_fallback(monkeypatch, prepared, use_fusion):
    qkv = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)
    q, k, v = qkv.split((8, 4, 4), dim=-1)
    positions = torch.arange(2)
    q_norm = Mock(side_effect=lambda x: x)
    k_norm = Mock(side_effect=lambda x: x)
    rotary = Mock(side_effect=lambda positions, query, key: (query, key))
    helper = Mock(return_value=(q, k, v) if use_fusion else None)
    prepared_state = object()
    attention = SimpleNamespace(
        qkv_proj=Mock(return_value=(qkv, None)),
        q_norm=q_norm,
        k_norm=k_norm,
        rotary_emb=rotary,
        q_size=8,
        kv_size=4,
        head_dim=4,
        attn=Mock(side_effect=lambda query, key, value: query),
        o_proj=Mock(side_effect=lambda output: (output, None)),
    )
    if prepared:
        attention._qknorm_rope_fusion_state = prepared_state

    monkeypatch.setattr(qwen3, "maybe_fused_qknorm_rope", helper)
    output = qwen3.AscendQwen3Attention.forward(attention, positions, torch.empty(2, 8))

    torch.testing.assert_close(output, q)
    if prepared:
        helper.assert_called_once_with(qkv, positions, q_norm, k_norm, rotary, 8, 4, 4, prepared_state)
    else:
        helper.assert_not_called()
    if use_fusion:
        q_norm.assert_not_called()
        k_norm.assert_not_called()
        rotary.assert_not_called()
    else:
        q_norm.assert_called_once()
        k_norm.assert_called_once()
        rotary.assert_called_once()


@pytest.mark.parametrize("use_mrope", [False, True])
def test_qwen3_attention_skips_qk_norm_when_disabled(monkeypatch, use_mrope):
    qkv = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)
    q, k, v = qkv.split((8, 4, 4), dim=-1)
    positions = torch.arange(2)
    helper = Mock()

    class MRoPE(Mock):
        pass

    rotary_type = MRoPE if use_mrope else Mock
    rotary = rotary_type(return_value=(q + 1, k + 1))
    attention = SimpleNamespace(
        qkv_proj=Mock(return_value=(qkv, None)),
        qk_norm=False,
        rotary_emb=rotary,
        q_size=8,
        kv_size=4,
        head_dim=4,
        attn=Mock(side_effect=lambda query, key, value: query),
        o_proj=Mock(side_effect=lambda output: (output, None)),
    )

    monkeypatch.setattr(qwen3, "maybe_fused_qknorm_rope", helper)
    monkeypatch.setattr(qwen3, "AscendMRotaryEmbedding", MRoPE)
    output = qwen3.AscendQwen3MoeAttention.forward(attention, positions, torch.empty(2, 8))

    helper.assert_not_called()
    rotary.assert_called_once()
    rotary_positions, rotary_q, rotary_k = rotary.call_args.args
    assert rotary_positions is positions
    torch.testing.assert_close(rotary_q, q)
    torch.testing.assert_close(rotary_k, k)
    torch.testing.assert_close(attention.attn.call_args.args[2], v)
    torch.testing.assert_close(output, q + 1)


@pytest.mark.parametrize("use_sp", [False, True])
@pytest.mark.parametrize(
    "model_cls",
    [qwen3_vl.AscendQwen3VLForConditionalGeneration, qwen3_vl.AscendQwen3VLMoeForConditionalGeneration],
)
def test_qwen3_vl_deepstack_sequence_parallel(monkeypatch, model_cls, use_sp):
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    monkeypatch.setattr(qwen3_vl, "enable_sp", lambda: use_sp)
    monkeypatch.setattr(qwen3_vl, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(qwen3_vl, "get_tensor_model_parallel_rank", lambda: 1)

    assert model._get_deepstack_input_embeds(4) is None
    buffer = torch.arange(8).reshape(4, 2)
    model.deepstack_input_embeds = [buffer]
    model.deepstack_num_level = 1
    model.deepstack_input_embeds_num_tokens = 4

    result = model._get_deepstack_input_embeds(4)
    torch.testing.assert_close(result["deepstack_input_embeds_0"], buffer[2:] if use_sp else buffer)
