# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch
from torch import nn

from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.model import (
    AscendDeepseekV41LLMForCausalLM,
    DeepseekV41DecoderLayer,
    DeepseekV41Model,
)


@pytest.fixture
def encoder_only_model(monkeypatch):
    pp = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
    tp = SimpleNamespace(world_size=1)
    context = SimpleNamespace(cudagraph_runtime_mode=model_mod.CUDAGraphMode.NONE, attn_metadata={})
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: pp)
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_world_size", lambda: tp.world_size)
    monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)

    class Layer(nn.Module):
        engram = None

        def __init__(self, index, calls, writes):
            super().__init__()
            self.layer_idx = index
            self.calls = calls
            self.writes = writes

        def prepare_kv_input(self, hidden, pre_mix, positions):
            return hidden[:, 0] + pre_mix[:, :1]

        def write_kv(self, hidden, pre_mix, positions, input_ids):
            self.calls.append("write_kv")
            projected = self.prepare_kv_input(hidden, pre_mix, positions)
            self.writes.append((projected, positions, input_ids))
            return projected

        def forward(self, positions, hidden, pre_mix, scaling, input_ids):
            self.calls.append(self.layer_idx)
            if self.layer_idx == 20:
                self.write_kv(hidden, pre_mix, positions, input_ids)
            return hidden + 1, pre_mix + 2

        @staticmethod
        def hc_collapse(hidden, pre_mix):
            return hidden.mean(dim=1)

    def make_model(*, encoder_only=True):
        calls = []
        writes = []
        backbone = DeepseekV41Model.__new__(DeepseekV41Model)
        nn.Module.__init__(backbone)
        # The compile decorator normally sets this when the model is initialized.
        backbone.do_not_compile = True
        backbone.config = SimpleNamespace(
            num_hidden_layers=40,
            kv_source_layer_ids=(2, 8, 14, 20),
            index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
            engram_layer_ids=(1, 14),
        )
        backbone._encoder_only_prefill = encoder_only
        backbone.start_layer = 0
        backbone.end_layer = 21 if encoder_only else backbone.config.num_hidden_layers
        backbone.layers = nn.ModuleList(Layer(i, calls, writes) for i in range(backbone.end_layer))
        backbone.hc_mult = 2
        backbone.use_sequence_parallel = False
        backbone.decoder_replay_layers = None
        backbone.decoder_replay_start = backbone.end_layer
        backbone.aux_hidden_state_layers = (1, 20, 39)
        backbone._mtp_hidden_buffer = None
        backbone.shared_attention_state = Mock()
        backbone.norm = Mock(side_effect=lambda hidden: hidden)

        model = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
        nn.Module.__init__(model)
        model.model = backbone
        return SimpleNamespace(model=model, tp=tp, context=context, calls=calls, writes=writes)

    return make_model


@pytest.mark.parametrize("offset", [0, 127])
@pytest.mark.parametrize("tp_size", [1, 4])
def test_encoder_only_writes_same_boundary_input_for_every_chunk_row(encoder_only_model, offset, tp_size):
    normal = encoder_only_model(encoder_only=False)
    fixture = encoder_only_model()
    fixture.tp.world_size = tp_size
    positions = torch.arange(offset, offset + 3)
    tokens = torch.tensor([4, 12, 8])
    kwargs = {
        "input_ids": tokens,
        "positions": positions,
        "inputs_embeds": torch.arange(9, dtype=torch.float32).view(3, 3),
        "engram_lookups": {},
        "engram_mask": torch.empty(0, dtype=torch.bool),
    }

    _, aux = normal.model(**kwargs)
    assert len(aux) == 3
    normal.model.model.norm.assert_called_once()
    ((expected, _, _),) = normal.writes

    result = fixture.model(**kwargs)

    assert fixture.calls == [*range(20), "write_kv"]
    ((projected, written_positions, written_tokens),) = fixture.writes
    torch.testing.assert_close(projected, expected)
    assert result is projected
    assert written_positions is positions
    assert written_tokens is tokens
    fixture.model.model.norm.assert_not_called()


@pytest.mark.parametrize("profile", [False, True])
def test_truncated_producer_forward_uses_boundary_with_or_without_kv_metadata(encoder_only_model, profile):
    fixture = encoder_only_model()
    backbone = fixture.model.model
    if profile:
        fixture.context.attn_metadata = None

    result = fixture.model(
        input_ids=torch.tensor([4, 12, 8]),
        positions=torch.arange(127, 130),
        inputs_embeds=torch.arange(9, dtype=torch.float32).view(3, 3),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )

    expected_calls = list(range(20))
    if not profile:
        expected_calls.append("write_kv")
        assert fixture.writes[0][0] is result
    assert fixture.calls == expected_calls
    assert result.shape == (3, 3)
    backbone.norm.assert_not_called()


def test_encoder_only_rejects_engram_graph_before_writing_kv(encoder_only_model):
    fixture = encoder_only_model()
    backbone = fixture.model.model

    with pytest.raises(ValueError, match="Encoder-only prefill requires eager execution"):
        fixture.model(None, torch.arange(2), engram_query_start_loc=torch.arange(2))

    assert not fixture.calls
    backbone.shared_attention_state.reset.assert_not_called()


@pytest.mark.parametrize("use_sequence_parallel", [False, True])
def test_cache_only_layer_returns_the_tensor_sent_to_kv_writer(monkeypatch, use_sequence_parallel):
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = use_sequence_parallel
    layer.prefill_context_parallel_size = 1
    layer.hc_attn_fn = Mock()
    layer.hc_attn_scale = Mock()
    layer.hc_attn_base = Mock()
    hidden = torch.ones(2, 2, 3)
    pre_mix = torch.zeros(2, 2)
    mixed = torch.ones(2, 3)
    projected = torch.zeros(2, 3)
    layer.hc_pre = Mock(return_value=(mixed, None, None, None))
    layer.input_layernorm = Mock(return_value=projected)
    layer.self_attn = Mock()
    gathered = torch.arange(12, dtype=projected.dtype).view(4, 3)
    all_gather = Mock(return_value=gathered)
    monkeypatch.setattr(model_mod, "sp_all_gather", all_gather)
    positions = torch.arange(3 if use_sequence_parallel else 2)

    result = layer.write_kv(hidden, pre_mix, positions)

    if use_sequence_parallel:
        all_gather.assert_called_once_with(projected)
        torch.testing.assert_close(result, gathered[: positions.shape[0]])
    else:
        all_gather.assert_not_called()
        assert result is projected
    layer.hc_pre.assert_called_once_with(hidden, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, pre_mix)
    layer.input_layernorm.assert_called_once_with(mixed)
    layer.self_attn.write_kv.assert_called_once_with(result)
