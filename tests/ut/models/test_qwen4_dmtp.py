# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
    pytest.skip("Requires upstream DMTP support from vLLM #71185", allow_module_level=True)


def test_qwen4_dmtp_t1_gain_and_consecutive_masks():
    from vllm_ascend.models.qwen4_exp.dmtp import Qwen4DMTPForCausalLM, Qwen4DMTPModel, T1Conditioner

    config = SimpleNamespace(hidden_size=4, dflash_config={"mtp_t1_residual_eps": 1e-6, "mtp_t1_residual_rank": 2})
    wrapper = Qwen4DMTPForCausalLM.__new__(Qwen4DMTPForCausalLM)
    nn.Module.__init__(wrapper)
    model = Qwen4DMTPModel.__new__(Qwen4DMTPModel)
    nn.Module.__init__(model)
    model.config = wrapper.config = config
    model.input_embedding_scale = 1.0
    model.has_separate_mask_embedding = False
    model.mask_embedding = nn.Parameter(torch.zeros(4), requires_grad=False)
    model.embed_tokens = nn.Embedding(32, 4)
    model.mtp_prefix_conditioner = conditioner = T1Conditioner(config, torch.float32)
    conditioner.norm.weight.data.copy_(torch.tensor([1.4, 2.3, 0.6, 0.7]))
    wrapper.model = model
    wrapper.mask_ids = torch.arange(21, 27)

    inputs = torch.tensor([[1, 2] + [20] * 6, [3, 4] + [20] * 6])
    t1 = torch.tensor([[1.0, -2.0, 0.0, 3.5], [4.0, 3.0, -1.0, 0.5]])
    output = wrapper.embed_dmtp_inputs(inputs.flatten(), t1)
    expected_ids = torch.tensor([[1, 2, 21, 22, 23, 24, 25, 26], [3, 4, 21, 22, 23, 24, 25, 26]])
    expected = model.embed_tokens(expected_ids)
    norm = t1 * torch.rsqrt(t1.square().mean(-1, keepdim=True) + 1e-6) * conditioner.norm.weight
    expected[:, 1] += norm @ conditioner.down_proj.weight.T @ conditioner.proj.weight.T
    torch.testing.assert_close(output, expected.flatten(0, 1))


def test_qwen4_dmtp_next_layer_and_final_mixer_taps(monkeypatch):
    from vllm_ascend.models.qwen4_exp import model

    group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(model, "get_pp_group", lambda: group)
    net = model.AscendQwen4ExpModel.__new__(model.AscendQwen4ExpModel)
    nn.Module.__init__(net)
    net.config = SimpleNamespace(hc_count=4, hidden_size=1, num_hidden_layers=3)
    net._aux_hidden_state_source = "hc_mix"
    net.use_hc_sequence_parallel = False
    net.start_layer, net.end_layer = 0, 3
    net.aux_hidden_state_layers = (1, 3)
    net._mtp_hidden_buffer = torch.empty(1, 4)
    streams = torch.tensor([[2.0, 6.0, 4.0, 8.0]])

    def decoder(idx):
        def call(*, return_aux_hidden_state=False, **kwargs):
            out = streams, torch.ones(1, 1), torch.ones(1, 1)
            return (*out, torch.tensor([[10.0 + idx]])) if return_aux_hidden_state else out

        return call

    net.layers = [decoder(idx) for idx in range(3)]
    net.hyper_connection_mixer = MagicMock()
    net.hyper_connection_mixer.combine_and_mix.return_value = (streams, torch.tensor([[19.0]]), None)
    sample, aux = net._forward_with_dflash2_aux(None, torch.arange(1), None, inputs_embeds=torch.ones(1, 1))
    torch.testing.assert_close(aux, [torch.tensor([[11.0]]), torch.tensor([[19.0]])])
    torch.testing.assert_close(sample, aux[-1])
    torch.testing.assert_close(net._mtp_hidden_buffer, streams)


def test_qwen4_gate_is_applied_per_head_before_the_output_projection():
    from vllm_ascend.models.qwen4_exp.dmtp import Qwen4DMTPDecoderLayer

    # A projection that mixes the two heads distinguishes pre- and post-projection gating.
    attention = SimpleNamespace(
        qkv_proj=lambda h: (h.repeat(1, 3), None),
        q_size=2,
        kv_size=2,
        head_dim=1,
        q_norm=nn.Identity(),
        k_norm=nn.Identity(),
        rotary_emb=lambda pos, q, k: (q, k),
        v_scale=None,
        attn=lambda q, k, v: v,
        output_gate_proj=lambda h: torch.tensor([[0.0, 3.0]]),
        o_proj=lambda h: (h.sum(-1), None),
    )
    layer = SimpleNamespace(self_attn=attention)
    hidden = torch.tensor([[2.0, 3.0]])
    result = Qwen4DMTPDecoderLayer._gated_attention(layer, torch.tensor([0]), hidden)
    torch.testing.assert_close(result, 1.0 + 3.0 * torch.sigmoid(torch.tensor([3.0])))
