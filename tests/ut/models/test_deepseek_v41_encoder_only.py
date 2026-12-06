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
    dcp = SimpleNamespace(world_size=1)
    context = SimpleNamespace(cudagraph_runtime_mode=model_mod.CUDAGraphMode.NONE)
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: pp)
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_world_size", lambda: tp.world_size)
    monkeypatch.setattr(model_mod, "get_dcp_group", lambda: dcp)
    monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)
    calls = []
    writes = []

    class Layer(nn.Module):
        engram = None
        prefill_context_parallel_size = 1

        def __init__(self, index):
            super().__init__()
            self.layer_idx = index

        def write_kv(self, hidden, pre_mix, positions, input_ids):
            calls.append("write_kv")
            projected = hidden[:, 0] + pre_mix[:, :1]
            writes.append((projected, positions, input_ids))
            return projected

        def forward(self, positions, hidden, pre_mix, scaling, input_ids):
            calls.append(self.layer_idx)
            if self.layer_idx == 20:
                self.write_kv(hidden, pre_mix, positions, input_ids)
            return hidden + 1, pre_mix + 2

        @staticmethod
        def hc_collapse(hidden, pre_mix):
            return hidden.mean(dim=1)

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
    backbone.layers = nn.ModuleList(Layer(i) for i in range(40))
    backbone.start_layer = 0
    backbone.end_layer = 40
    backbone.hc_mult = 2
    backbone.use_sequence_parallel = False
    backbone.decoder_replay_layers = None
    backbone.decoder_replay_start = 20
    backbone.aux_hidden_state_layers = (1, 20, 39)
    backbone._mtp_hidden_buffer = None
    backbone.shared_attention_state = Mock()
    backbone.norm = Mock(side_effect=lambda hidden: hidden)

    model = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    nn.Module.__init__(model)
    model.model = backbone
    return SimpleNamespace(model=model, pp=pp, tp=tp, dcp=dcp, context=context, calls=calls, writes=writes)


@pytest.mark.parametrize("offset", [0, 127])
def test_encoder_only_writes_same_boundary_input_for_every_chunk_row(encoder_only_model, offset):
    fixture = encoder_only_model
    backbone = fixture.model.model
    positions = torch.arange(offset, offset + 3)
    tokens = torch.tensor([4, 12, 8])
    kwargs = {
        "input_ids": tokens,
        "positions": positions,
        "inputs_embeds": torch.arange(9, dtype=torch.float32).view(3, 3),
        "engram_lookups": {},
        "engram_mask": torch.empty(0, dtype=torch.bool),
    }

    _, aux = fixture.model(**kwargs)
    assert len(aux) == 3
    assert backbone.norm.call_count == 1
    expected, _, _ = fixture.writes.pop()
    fixture.calls.clear()
    # The conventional cut at L20 would enter this replay path.
    backbone.decoder_replay_layers = Mock()

    result = fixture.model(**kwargs, encoder_only_prefill=True)

    assert fixture.calls == [*range(20), "write_kv"]
    ((projected, written_positions, written_tokens),) = fixture.writes
    torch.testing.assert_close(projected, expected)
    assert result is projected
    assert written_positions is positions
    assert written_tokens is tokens
    assert backbone.norm.call_count == 1


@pytest.mark.parametrize("mode", ["tp", "pp", "pcp", "dcp", "sp", "graph", "topology", "engram_boundary"])
def test_encoder_only_rejects_unsupported_modes_before_writing_kv(encoder_only_model, mode):
    fixture = encoder_only_model
    backbone = fixture.model.model
    if mode in ("tp", "pp", "dcp"):
        getattr(fixture, mode).world_size = 2
    elif mode == "pcp":
        backbone.layers[20].prefill_context_parallel_size = 2
    elif mode == "sp":
        backbone.use_sequence_parallel = True
    elif mode == "graph":
        fixture.context.cudagraph_runtime_mode = model_mod.CUDAGraphMode.FULL
    elif mode == "topology":
        backbone.config.kv_source_layer_ids = (2, 8, 14)
    else:
        backbone.config.engram_layer_ids = (1, 14, 20)

    with pytest.raises(ValueError, match="Encoder-only prefill requires"):
        fixture.model(None, torch.arange(2), encoder_only_prefill=True)

    assert not fixture.calls
    backbone.shared_attention_state.reset.assert_not_called()


def test_cache_only_layer_returns_the_tensor_sent_to_kv_writer():
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = False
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

    assert layer.write_kv(hidden, pre_mix, torch.arange(2)) is projected
    layer.hc_pre.assert_called_once_with(hidden, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, pre_mix)
    layer.input_layernorm.assert_called_once_with(mixed)
    layer.self_attn.write_kv.assert_called_once_with(projected)
