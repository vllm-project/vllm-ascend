# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
from vllm.model_executor.models.interfaces import SupportsEagle3, supports_eagle3
from vllm.sequence import IntermediateTensors

import vllm_ascend.models.qwen4_exp.model as qwen4_exp

# The module replaces upstream_model.Qwen4ExpModel with the Ascend subclass.
# Patch the actual base in the MRO so tests do not replace the method under test.
_UPSTREAM_QWEN4_EXP_MODEL = qwen4_exp.AscendQwen4ExpModel.__mro__[1]


class _Layer:
    def __init__(self):
        self.mlp_hyper_connection = SimpleNamespace(combine=self._combine)
        self.combine_calls = 0
        self.received_hidden_states = None
        self.received_prev_block_output = None
        self.received_prev_injection = None

    def __call__(self, *, hidden_states, prev_block_output, prev_injection, **kwargs):
        self.received_hidden_states = hidden_states
        self.received_prev_block_output = prev_block_output
        self.received_prev_injection = prev_injection
        injection = hidden_states.new_ones(hidden_states.shape[0], 4)
        return hidden_states, torch.ones_like(hidden_states), injection

    def _combine(self, hidden_states, block_output, injection):
        self.combine_calls += 1
        return hidden_states + block_output


def _model(monkeypatch, aux_layers):
    model = object.__new__(qwen4_exp.AscendQwen4ExpModel)
    model.config = SimpleNamespace(hc_count=4, hidden_size=8)
    model.use_hc_sequence_parallel = False
    model.start_layer = 0
    model.end_layer = 1
    model.layers = [_Layer()]
    model._mtp_hidden_buffer = None
    model.hyper_connection_mixer = SimpleNamespace(
        combine_and_mix=lambda hidden, block, injection: (
            hidden + block,
            torch.zeros(hidden.shape[0], 8),
            None,
        ),
        mix=lambda hidden: (
            hidden,
            torch.zeros(hidden.shape[0], 8),
            None,
        ),
    )
    monkeypatch.setattr(
        qwen4_exp,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    SupportsEagle3.set_aux_hidden_state_layers(SimpleNamespace(model=model), aux_layers)
    return model


def _forward(model):
    return model.forward(
        input_ids=None,
        positions=torch.zeros(2, dtype=torch.long),
        inputs_embeds=torch.zeros(2, 8),
    )


def test_dflash2_aux_outputs_are_completed_layer_stream_means(monkeypatch):
    model = _model(monkeypatch, (1,))

    sample_hidden, aux_hidden = _forward(model)

    assert sample_hidden.shape == (2, 8)
    assert len(aux_hidden) == 1
    assert aux_hidden[0].shape == (2, 8)
    torch.testing.assert_close(aux_hidden[0], torch.ones(2, 8))
    assert model.layers[0].combine_calls == 1


def test_dflash2_reuses_aux_combined_state_for_next_layer(monkeypatch):
    model = _model(monkeypatch, (1,))
    model.layers.append(_Layer())
    model.end_layer = 2

    _forward(model)

    next_layer = model.layers[1]
    assert model.layers[0].combine_calls == 1
    assert next_layer.received_prev_block_output is None
    assert next_layer.received_prev_injection is None
    torch.testing.assert_close(next_layer.received_hidden_states, torch.ones(2, 32))


def test_default_qwen4_exp_output_is_unchanged_without_aux_layers(monkeypatch):
    model = _model(monkeypatch, ())
    expected = torch.full((2, 8), 7.0)

    def upstream_forward(self, input_ids, positions, **kwargs):
        assert kwargs["inputs_embeds"] is not None
        return expected

    monkeypatch.setattr(_UPSTREAM_QWEN4_EXP_MODEL, "forward", upstream_forward)

    output = _forward(model)

    assert output is expected
    assert model.layers[0].combine_calls == 0


def test_pp_sp_boundary_adaptation_wraps_upstream_forward(monkeypatch):
    model = _model(monkeypatch, ())
    model.use_hc_sequence_parallel = True
    monkeypatch.setattr(
        qwen4_exp,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False),
    )
    monkeypatch.setattr(qwen4_exp, "sp_shard", lambda hidden: hidden[:2])
    monkeypatch.setattr(qwen4_exp, "sp_all_gather", lambda hidden: torch.cat((hidden, hidden), dim=0))
    full_hidden = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    seen = {}

    def upstream_forward(self, input_ids, positions, intermediate_tensors=None, **kwargs):
        seen["hidden_states"] = intermediate_tensors["hidden_states"]
        return IntermediateTensors({"hidden_states": intermediate_tensors["hidden_states"] + 1})

    monkeypatch.setattr(_UPSTREAM_QWEN4_EXP_MODEL, "forward", upstream_forward)

    output = model.forward(
        input_ids=None,
        positions=torch.zeros(4, dtype=torch.long),
        intermediate_tensors=IntermediateTensors({"hidden_states": full_hidden}),
    )

    assert isinstance(output, IntermediateTensors)
    torch.testing.assert_close(seen["hidden_states"], full_hidden[:2])
    torch.testing.assert_close(output["hidden_states"], torch.cat((full_hidden[:2] + 1, full_hidden[:2] + 1)))


def test_dflash2_aux_outputs_keep_hidden_width_with_hc_sequence_parallel(monkeypatch):
    model = _model(monkeypatch, (1,))
    model.use_hc_sequence_parallel = True
    monkeypatch.setattr(qwen4_exp.upstream_model, "sp_shard", lambda hidden: hidden)
    monkeypatch.setattr(
        qwen4_exp.upstream_model,
        "sp_all_gather",
        lambda hidden: torch.cat((hidden, hidden), dim=0),
    )

    sample_hidden, aux_hidden = _forward(model)

    assert sample_hidden.shape == (2, 8)
    assert len(aux_hidden) == 1
    assert aux_hidden[0].shape == (2, 8)
    torch.testing.assert_close(aux_hidden[0], torch.ones(2, 8))


def test_text_and_multimodal_architectures_provide_eagle3_protocol():
    assert supports_eagle3(qwen4_exp.AscendQwen4ExpForCausalLM)
    assert supports_eagle3(qwen4_exp.AscendQwen4ExpForConditionalGeneration)


def test_dflash2_aux_gathers_multi_hidden_for_mtp_buffer_with_hc_sequence_parallel(monkeypatch):
    model = _model(monkeypatch, (1,))
    model.use_hc_sequence_parallel = True
    model._mtp_hidden_buffer = torch.zeros(2, 32)
    # sp_shard halves the token dim; sp_all_gather restores it.
    monkeypatch.setattr(qwen4_exp.upstream_model, "sp_shard", lambda hidden: hidden[:1])
    monkeypatch.setattr(
        qwen4_exp.upstream_model,
        "sp_all_gather",
        lambda hidden: torch.cat((hidden, hidden), dim=0),
    )

    sample_hidden, aux_hidden = _forward(model)

    # Without gathering multi_hidden in the aux branch, the buffer copy would
    # only write the sharded half of the tokens.
    assert sample_hidden.shape == (2, 8)
    assert model._mtp_hidden_buffer.shape == (2, 32)
    torch.testing.assert_close(model._mtp_hidden_buffer, torch.ones(2, 32))
    assert len(aux_hidden) == 1
    assert aux_hidden[0].shape == (2, 8)
    torch.testing.assert_close(aux_hidden[0], torch.ones(2, 8))
