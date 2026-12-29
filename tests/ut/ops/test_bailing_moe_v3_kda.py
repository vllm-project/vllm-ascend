# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.forward_context import override_forward_context
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend import utils
from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata

if utils.vllm_version_is("0.36.0"):
    pytest.skip("Bailing KDA requires vllm#75175", allow_module_level=True)
else:
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.models.bailing_v3.common.kda import BailingMoeV3KimiDeltaAttention

    from vllm_ascend.ops import bailing_moe_v3_kda as kda


@pytest.fixture
def layer(monkeypatch):
    def init(self):
        torch.nn.Module.__init__(self)
        self.num_speculative_tokens = 2

    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=2), uniform_decode_query_len=3)
    monkeypatch.setattr(kda, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(BailingMoeV3KimiDeltaAttention, "__init__", init)
    layer = BailingMoeV3KimiDeltaAttention()
    layer.A_log = layer.dt_bias = torch.zeros(1)
    layer.lower_bound = -4.0
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    layer.conv1d = SimpleNamespace(weight=torch.arange(24.0).reshape(6, 1, 4))
    layer.process_weights_after_loading()
    history = torch.zeros(5, 5, 6)
    state = torch.arange(5.0).view(5, 1, 1, 1).expand(-1, 1, 2, 2).clone()
    layer.kv_cache = (history.transpose(1, 2) if is_conv_state_dim_first() else history, state)
    return layer


def test_reload_preserves_packed_weight_address(layer):
    address = layer._conv_weight.data_ptr()
    layer.conv1d.weight[4:].add_(7)
    layer.process_weights_after_loading()
    assert layer._conv_weight.data_ptr() == address and layer._conv_weight.is_contiguous()
    torch.testing.assert_close(layer._conv_weight, layer.conv1d.weight.squeeze(1).T.bfloat16())


def test_mtp_and_prefill_share_one_connector_transfer(layer):
    layer.prefix = "model.layers.0.self_attn"
    # One two-token prefill, no regular decode, one three-token MTP verification.
    m = GDNAttentionMetadata(1, 2, 0, 0, 1, 3, 5)
    m.spec_sequence_masks = torch.tensor([False, True])
    m.non_spec_token_indx, m.spec_token_indx = torch.arange(2), torch.arange(2, 5)
    g = torch.arange(10.0).reshape(1, 5, 1, 2)

    def run_group(m, x, g, b, *, speculative):
        wait.assert_called_once()
        save.assert_not_called()
        return -g if speculative else g

    with (
        override_forward_context(SimpleNamespace(attn_metadata={layer.prefix: m})),
        patch.object(kda, "wait_for_kv_layer_from_connector") as wait,
        patch.object(kda, "maybe_save_kv_layer_to_connector") as save,
        patch.object(layer, "_run_group", run_group),
    ):
        output = torch.empty_like(g)
        layer._forward(torch.zeros(5, 6), g, torch.zeros(1, 5, 1), output)
    wait.assert_called_once_with(layer.prefix)
    save.assert_called_once_with(layer.prefix, list(layer.kv_cache))
    torch.testing.assert_close(output, torch.cat((g[:, :2], -g[:, 2:]), dim=1))


@pytest.mark.parametrize("speculative,n,valid", [(False, 2, 2), (True, 4, 3)], ids=["decode", "mtp"])
def test_decode_state_indices_accepted_tokens_and_padding(layer, speculative, n, valid):
    metadata = SimpleNamespace()
    if speculative:
        starts, accepted = torch.tensor([0, 3, 3]), torch.tensor([2, 0])
        pages = torch.tensor([[1, 2, 3], [-1, -1, -1]])
        conv = SimpleNamespace(query_start_loc=starts, cache_indices=pages[:, 0], num_accepted_tokens=accepted)
        metadata.spec_sequence_masks = torch.tensor([True, False])
        metadata.spec_query_start_loc = starts
        metadata.spec_state_indices_tensor = pages
        metadata.spec_decode_metadata = SimpleNamespace(spec_causal_conv1d=conv)
    else:
        starts, accepted = torch.tensor([0, 1, 2]), None
        pages = torch.tensor([3, 2])
        conv = SimpleNamespace(query_start_loc=starts, cache_indices=pages)
        metadata.spec_sequence_masks = None
        metadata.num_prefills = 0
        metadata.num_decodes = 2
        metadata.non_spec_query_start_loc = starts
        metadata.non_spec_state_indices_tensor = pages
        metadata.non_spec_decode_metadata = SimpleNamespace(causal_conv1d=conv)
    x = torch.arange(n * 7, dtype=torch.float32).reshape(n, 7) - 9
    beta = x[:, 6:].unsqueeze(0)

    def convolution(packed, state, weight, **kwargs):
        assert packed.is_contiguous() and weight is layer._conv_weight
        assert state.shape == (5, 5, 6) and kwargs["num_accepted_tokens"] is accepted
        torch.testing.assert_close(kwargs["conv_state_indices"], conv.cache_indices)
        return packed + 1

    def recurrent(q, k, v, g, b, state, **kwargs):
        assert kwargs["num_accepted_tokens"] is accepted and kwargs["lower_bound"] == layer.lower_bound
        torch.testing.assert_close(kwargs["ssm_state_indices"], pages)
        torch.testing.assert_close(b, beta.sigmoid())
        torch.testing.assert_close(torch.cat((q, k, v), -1).view(n, 6), x[:, :6] + 1)
        return v, None

    with (
        patch("vllm_ascend.models.glm5next.ops.causal_conv1d.causal_conv1d_update", convolution),
        patch("vllm_ascend.ops.kda.recurrent_kda", recurrent),
    ):
        result = layer._decode(metadata, x[:, :6], torch.zeros(1, n, 1, 2), beta, None)
    expected = x[:, 4:6] + 1
    expected[valid:] = 0
    torch.testing.assert_close(result.view(n, 2), expected)


def test_mixed_decode_and_prefill_skip_empty_page(layer):
    layer.kda_prefill_backend = "triton"
    assert layer.get_cache_checkpoint_alignment() is None
    layer._ascend_kda_state_copy = SimpleNamespace(
        gather=lambda s, i, f: s[i] * f[:, None, None, None],
        scatter=lambda s, x, i: s.index_copy_(0, i, x),
    )
    # Decode on page 3, empty page 2, resumed prefill on page 4, fresh prefill on page 1.
    starts, pages = torch.tensor([0, 1, 1, 3, 5]), torch.tensor([3, 2, 4, 1])
    flags = torch.tensor([True, False, True, False])
    conv = SimpleNamespace(query_start_loc=starts, cache_indices=pages, initial_state_mode=flags)
    chunk = _build_non_spec_chunked_prefill_metadata(None, starts[1:] - 1, pages.device, build_device_metadata=False)
    metadata = SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=3,
        non_spec_query_start_loc=starts,
        non_spec_state_indices_tensor=pages,
        prefill_state_indices=pages[1:],
        prefill_has_initial_state=flags[1:],
        non_spec_prefill_metadata=SimpleNamespace(causal_conv1d=conv, chunk=chunk),
    )
    x = torch.arange(30.0).view(5, 6)
    gate = torch.arange(1.0, 11.0).view(1, 5, 1, 2)

    def decode(q, k, v, g, b, state, **kwargs):
        torch.testing.assert_close(g, gate[:, :1])
        state[kwargs["ssm_state_indices"]] += 10
        return v, None

    def prefill(q, k, v, g, *args, initial_state, cu_seqlens, **kwargs):
        assert cu_seqlens == (0, 2, 4)
        torch.testing.assert_close(g, gate[:, 1:])
        torch.testing.assert_close(torch.cat((q, k, v), -1).view(4, 6), x[1:] + 1)
        return k, initial_state + 20

    with (
        patch("vllm_ascend.models.glm5next.ops.causal_conv1d.causal_conv1d_fn", lambda x, *a, **kw: x + 1),
        patch("vllm_ascend.ops.kda.recurrent_kda", decode),
        patch("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", lambda x: x),
        patch("vllm_ascend.ops.kda.chunk_kda_fwd", prefill),
    ):
        result = layer._prefill(metadata, x, gate, torch.ones(1, 5, 1), None)
    torch.testing.assert_close(result.view(5, 2), torch.cat((x[:1, 4:], x[1:, 2:4])) + 1)
    torch.testing.assert_close(layer.kv_cache[1][:, 0, 0, 0], torch.tensor([0.0, 20.0, 2.0, 13.0, 24.0]))
