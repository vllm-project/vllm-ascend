"""Tests for DeepseekV4Model.forward and its output head."""

import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch


def test_deepseek_v4_requires_raw_input_tokens():
    from vllm.model_executor.models.interfaces import requires_raw_input_tokens

    from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4ForCausalLM

    assert requires_raw_input_tokens(AscendDeepseekV4ForCausalLM)


def test_deepseek_v4_forward_passes_input_ids_to_layers(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.models.deepseek_v4 import model as deepseek_v4

    monkeypatch.setattr(
        deepseek_v4,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    layer = MagicMock()
    layer.layer_idx = 0
    layer.side_effect = lambda _positions, hidden_states, *_args, **_kwargs: (hidden_states, None)
    model = SimpleNamespace(
        hc_mult=1,
        use_sequence_parallel_moe=False,
        layers=[layer],
        start_layer=0,
        end_layer=1,
        aux_hidden_state_layers=set(),
        _needs_mtp_hidden_states=True,
        _mtp_hidden_buffer=torch.empty(3, 4),
        hc_head=lambda hidden_states, *_: hidden_states.squeeze(1),
        hc_head_fn=None,
        hc_head_scale=None,
        hc_head_base=None,
        norm=lambda hidden_states: hidden_states,
    )
    input_ids = torch.tensor([11, 22, 33])
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
    )

    with override_forward_context(forward_context):
        deepseek_v4.DeepseekV4Model.forward(
            model,
            input_ids,
            positions=torch.arange(input_ids.numel()),
            intermediate_tensors=None,
            inputs_embeds=torch.randn(input_ids.numel(), 4),
        )

    assert layer.call_args.kwargs["input_ids"] is input_ids
    assert "input_ids" not in forward_context.additional_kwargs


@torch.inference_mode()
def test_deepseek_v4_releases_intermediates_before_head_reduction(monkeypatch):
    from vllm_ascend.models.deepseek_v4 import model as deepseek_v4

    monkeypatch.setattr(deepseek_v4, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    refs = {}

    def layer(positions, hidden_states, *args, **kwargs):
        if "residual" in refs:
            assert refs["residual"]() is None
        residual = hidden_states.clone()
        refs["residual"] = weakref.ref(residual)
        return hidden_states, residual

    layer.layer_idx = 0

    def hc_norm(x):
        refs["x"] = weakref.ref(x)
        normalized = x.clone()
        refs["x_norm"] = weakref.ref(normalized)
        return normalized

    original_sum = torch.sum

    def check_sum(*args, **kwargs):
        assert refs["residual"]() is None
        assert refs["x_norm"]() is None
        assert refs["x"]() is None
        return original_sum(*args, **kwargs)

    monkeypatch.setattr(torch, "sum", check_sum)
    model = SimpleNamespace(
        hc_mult=2,
        use_sequence_parallel_moe=False,
        layers=[layer, layer],
        start_layer=0,
        end_layer=2,
        aux_hidden_state_layers=set(),
        _mtp_hidden_buffer=torch.empty(3, 8, dtype=torch.bfloat16),
        hc_head_fn=torch.zeros(2, 8),
        hc_head_scale=1.0,
        hc_head_base=0.0,
        hc_norm=hc_norm,
        hc_eps=0.0,
        norm=lambda x: x,
    )
    model.hc_head = lambda *args: deepseek_v4.DeepseekV4Model.hc_head(model, *args)
    inputs = torch.arange(12, dtype=torch.bfloat16).view(3, 4)
    output = deepseek_v4.DeepseekV4Model.forward(model, None, torch.arange(3), None, inputs_embeds=inputs)

    # Two identical streams with sigmoid(0) = 0.5 reconstruct the input.
    torch.testing.assert_close(output, inputs)
    torch.testing.assert_close(model._mtp_hidden_buffer, inputs.repeat(1, 2))
