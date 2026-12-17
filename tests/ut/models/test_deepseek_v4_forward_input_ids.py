"""DeepSeek V4 passes routing IDs directly to layers on every PP stage."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


def test_deepseek_v4_requires_raw_input_tokens():
    from vllm.model_executor.models.interfaces import requires_raw_input_tokens

    from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4ForCausalLM

    assert requires_raw_input_tokens(AscendDeepseekV4ForCausalLM)


@pytest.mark.parametrize("is_first_rank", [True, False])
def test_deepseek_v4_forward_passes_input_ids_to_layers(monkeypatch, is_first_rank):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.sequence import IntermediateTensors

    from vllm_ascend.models.deepseek_v4 import model as deepseek_v4

    monkeypatch.setattr(
        deepseek_v4,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=is_first_rank, is_last_rank=True),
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
    embeds = torch.randn(input_ids.numel(), 4)
    intermediate = None if is_first_rank else IntermediateTensors({"hidden_states": embeds.unsqueeze(1)})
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
            intermediate_tensors=intermediate,
            inputs_embeds=embeds if is_first_rank else None,
        )

    assert layer.call_args.kwargs["input_ids"] is input_ids
    assert "input_ids" not in forward_context.additional_kwargs
