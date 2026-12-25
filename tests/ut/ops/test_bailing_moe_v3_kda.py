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

if not utils.vllm_version_is("0.35.0"):
    from vllm.models.bailing_v3.common.kda import BailingMoeV3KimiDeltaAttention

    from vllm_ascend.ops import bailing_moe_v3_kda as kda
    from vllm_ascend.ops.bailing_moe_v3_kda import AscendBailingMoeV3KimiDeltaAttention


def test_bailing_kda_registration():
    if utils.vllm_version_is("0.35.0"):
        assert "BailingMoeV3KimiDeltaAttention" not in utils.REGISTERED_ASCEND_OPS
        return

    assert utils.REGISTERED_ASCEND_OPS[BailingMoeV3KimiDeltaAttention.__name__] is AscendBailingMoeV3KimiDeltaAttention
    layer = BailingMoeV3KimiDeltaAttention.__new__(BailingMoeV3KimiDeltaAttention)
    assert type(layer) is AscendBailingMoeV3KimiDeltaAttention
    layer.kda_prefill_backend = "triton"
    assert layer.get_cache_checkpoint_alignment() is None


@pytest.fixture
def layer(monkeypatch):
    if utils.vllm_version_is("0.35.0"):
        pytest.skip("Ascend Bailing KDA requires the upstream dispatch added in vllm#75175")

    def init(self):
        torch.nn.Module.__init__(self)
        self.num_speculative_tokens = 2

    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=2), uniform_decode_query_len=3)
    monkeypatch.setattr(kda, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(BailingMoeV3KimiDeltaAttention, "__init__", init)
    layer = AscendBailingMoeV3KimiDeltaAttention()
    layer.prefix = "model.layers.0.self_attn"
    layer.A_log = layer.dt_bias = torch.zeros(1)
    layer.lower_bound = -5.0
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    layer.conv1d = SimpleNamespace(weight=torch.arange(24.0).reshape(6, 1, 4))
    layer.process_weights_after_loading()
    return layer


def test_reload_preserves_graph_addresses(layer):
    packed = layer._conv_weight
    rows = layer._spec_token_rows
    assert dict(layer.named_buffers())["_spec_token_rows"] is rows
    assert "_spec_token_rows" not in layer.state_dict()
    assert packed.is_contiguous()
    torch.testing.assert_close(packed, layer.conv1d.weight.squeeze(1).T.bfloat16())
    layer.conv1d.weight[4:].add_(7)
    layer.process_weights_after_loading()
    assert layer._conv_weight is packed
    assert layer._spec_token_rows is rows
    torch.testing.assert_close(rows, torch.arange(6, dtype=torch.int32))
    torch.testing.assert_close(packed, layer.conv1d.weight.squeeze(1).T.bfloat16())


def test_mtp_and_prefill_share_one_connector_transfer(layer):
    layer.kv_cache = (torch.zeros(5, 5, 6), torch.zeros(5, 1, 2, 2))
    m = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=3,
        num_actual_tokens=5,
        spec_sequence_masks=torch.tensor([False, True]),
        spec_token_indx=torch.tensor([2, 3, 4]),
        non_spec_token_indx=torch.tensor([0, 1]),
    )
    g = torch.arange(10.0).reshape(1, 5, 1, 2)
    output = torch.empty_like(g)

    def group(metadata, qkv, gate, beta, *, speculative):
        return gate + (10 if speculative else 0)

    with (
        override_forward_context(SimpleNamespace(attn_metadata={layer.prefix: m})),
        patch.object(kda, "wait_for_kv_layer_from_connector") as wait,
        patch.object(kda, "maybe_save_kv_layer_to_connector") as save,
        patch.object(layer, "_run_group", side_effect=group),
    ):
        layer._forward(torch.zeros(5, 6), g, torch.zeros(1, 5, 1), output)
    wait.assert_called_once_with(layer.prefix)
    save.assert_called_once_with(layer.prefix, list(layer.kv_cache))
    expected = g.clone()
    expected[:, 2:] += 10
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("dim_first", [False, True])
def test_mtp_decode_masks_graph_padding_and_uses_accepted_tokens(layer, dim_first):
    starts = torch.tensor([0, 3, 3])
    pages = torch.tensor([[1, 2, 3], [-1, -1, -1]])
    accepted = torch.tensor([2, 0])
    conv = SimpleNamespace(query_start_loc=starts, cache_indices=pages[:, 0], num_accepted_tokens=accepted)
    metadata = SimpleNamespace(
        spec_sequence_masks=torch.tensor([True, False]),
        spec_query_start_loc=starts,
        spec_state_indices_tensor=pages,
        spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv),
    )
    history = torch.zeros(5, 5, 6)
    layer.kv_cache = (history.transpose(-1, -2) if dim_first else history, torch.zeros(5, 1, 2, 2))
    # The merged projection leaves the beta column between consecutive QKV rows.
    qkvb = torch.arange(28.0).reshape(4, 7)
    g = torch.ones(1, 4, 1, 2)
    with (
        patch("vllm.models.bailing_v3.common.kda.is_conv_state_dim_first", return_value=dim_first),
        patch.object(kda, "causal_conv1d", side_effect=lambda x, *a, **kw: x) as convolution,
        patch.object(kda, "run_recurrent_kda", return_value=g) as decode,
    ):
        result = layer._decode(metadata, qkvb[:, :6], g, qkvb[:, 6:].unsqueeze(0), None)
    packed, weight, state, _, _ = convolution.call_args.args
    assert packed.is_contiguous() and weight is layer._conv_weight
    assert state.shape == history.shape and state.data_ptr() == history.data_ptr()
    assert convolution.call_args.kwargs["num_accepted_tokens"] is accepted
    assert decode.call_args.kwargs["num_accepted_tokens"] is accepted
    assert decode.call_args.kwargs["lower_bound"] == layer.lower_bound
    torch.testing.assert_close(decode.call_args.args[4], qkvb[:, 6:].unsqueeze(0).sigmoid())
    torch.testing.assert_close(result[0, :, 0, 0], torch.tensor([1.0, 1.0, 1.0, 0.0]))


@pytest.mark.parametrize("empty_first", [False, True])
def test_mixed_decode_and_prefill_keep_distinct_pages(layer, empty_first):
    backing = torch.arange(5.0).view(5, 1, 1, 1).expand(-1, 2, 2, 2).clone()
    state = backing[:, :1]
    layer.kv_cache = (torch.zeros(5, 3, 6), state)
    layer._ascend_kda_state_copy = SimpleNamespace(
        gather=lambda s, i, f: s[i] * f[:, None, None, None],
        scatter=lambda s, x, i: s.index_copy_(0, i, x),
    )
    # A valid page (2) with no tokens must remain untouched next to active pages 4 and 1.
    pages = torch.tensor([3, 2, 4, 1] if empty_first else [3, 4, 1])
    starts = torch.tensor([0, 1, 1, 3, 5] if empty_first else [0, 1, 3, 5])
    flags = torch.tensor([True, False, True, False] if empty_first else [True, True, False])
    conv = SimpleNamespace(query_start_loc=starts, cache_indices=pages, initial_state_mode=flags)
    chunk = _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(), starts[1:] - starts[1], pages.device, build_device_metadata=False
    )
    metadata = SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=len(pages) - 1,
        non_spec_query_start_loc=starts,
        non_spec_state_indices_tensor=pages,
        prefill_state_indices=pages[1:],
        prefill_has_initial_state=flags[1:],
        non_spec_prefill_metadata=SimpleNamespace(causal_conv1d=conv, chunk=chunk),
    )

    def decode(q, k, v, g, b, s, lengths, slots, *args, **kwargs):
        torch.testing.assert_close(slots, pages[:1])
        s[slots] += 10
        return q + 1

    def prefill(q, k, v, g, b, initial, lengths, *args, **kwargs):
        assert lengths == (0, 2, 4)
        torch.testing.assert_close(initial[:, 0, 0, 0], torch.tensor([4.0, 0.0]))
        return q + 2, initial + 20

    x = torch.arange(30.0).view(5, 6)
    with (
        patch.object(kda, "causal_conv1d", side_effect=lambda x, *a, **kw: x),
        patch.object(kda, "run_recurrent_kda", side_effect=decode),
        patch.object(kda, "run_chunk_kda", side_effect=prefill),
    ):
        result = layer._prefill(metadata, x, torch.zeros(1, 5, 1, 2), torch.ones(1, 5, 1), None)
    torch.testing.assert_close(result.reshape(5, 2), x[:, :2] + torch.tensor([1, 2, 2, 2, 2])[:, None])
    torch.testing.assert_close(state[:, 0, 0, 0], torch.tensor([0.0, 20.0, 2.0, 13.0, 24.0]))
    torch.testing.assert_close(backing[:, 1, 0, 0], torch.arange(5.0))
