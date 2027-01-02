#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

import vllm_ascend._310p.attention.gdn_310 as gdn
from vllm_ascend._310p.attention.gdn_310 import (
    AscendGatedDeltaNetAttention310,
    _zero_padded_tokens,
)
from vllm_ascend._310p.attention.gdn_attn_builder_310 import (
    AscendGDNAttentionBackend310,
    AscendGDNAttentionMetadataBuilder310,
)
from vllm_ascend._310p.ops.fla.gdn_310 import _flatten_state_indices, _mask_padded_recurrent_accepted_tokens
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder


def test_ascend_gdn_attention_310_uses_310p_backend():
    assert AscendGatedDeltaNetAttention310.get_attn_backend(object()) is AscendGDNAttentionBackend310
    assert AscendGDNAttentionBackend310.get_builder_cls() is AscendGDNAttentionMetadataBuilder310


def test_gdn_rejects_dim_first_conv_state(monkeypatch):
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    with pytest.raises(NotImplementedError, match="VLLM_SSM_CONV_STATE_LAYOUT=SD"):
        AscendGatedDeltaNetAttention310.get_state_dtype(object())


def test_zero_padded_tokens_masks_only_padded_token_positions():
    tensor = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)

    masked = _zero_padded_tokens(tensor, torch.tensor(2), token_dim=1)

    torch.testing.assert_close(masked[:, :2], tensor[:, :2])
    assert torch.count_nonzero(masked[:, 2:]) == 0


@pytest.mark.parametrize("with_spec", [False, True])
def test_builder_prefill_shares_state_filtering(with_spec):
    assert (
        AscendGDNAttentionMetadataBuilder310._build_prefill_has_initial_state
        is AscendGDNAttentionMetadataBuilder._build_prefill_has_initial_state
    )
    builder = object.__new__(AscendGDNAttentionMetadataBuilder310)
    result = builder._build_prefill_has_initial_state(
        context_lens_tensor=torch.tensor([0, 4, 9]),
        non_spec_sequence_indices=torch.tensor([0, 2]) if with_spec else None,
    )
    assert result.tolist() == ([False, True] if with_spec else [False, True, True])


@pytest.mark.parametrize(
    "requests,tokens,expected",
    [(4, 4, True), (4, 16, True), (5, 16, False), (4, 17, False)],
)
def test_builder310_spec_padding_checks_request_and_token_capacities(requests, tokens, expected):
    builder = object.__new__(AscendGDNAttentionMetadataBuilder310)
    builder.decode_cudagraph_max_bs = 4
    builder.spec_token_indx = torch.empty(16, dtype=torch.int32)
    assert builder._can_pad_spec_decode(requests, tokens) is expected


def test_flatten_state_indices_skips_padding_for_mixed_queries(monkeypatch):
    monkeypatch.setattr("vllm_ascend._310p.ops.fla.gdn_310._EXTRA_CTX", SimpleNamespace(capturing=False))
    indices = torch.arange(12).reshape(3, 4)
    flat = _flatten_state_indices(indices, torch.tensor([0, 2, 3, 6]), 6)
    torch.testing.assert_close(flat, torch.tensor([0, 1, 4, 8, 9, 10], dtype=torch.int32))


def test_mask_padded_recurrent_accepted_tokens_zeros_dummy_requests():
    accepted_tokens = torch.tensor([2, 3, 4], dtype=torch.int64)
    actual_seq_lengths = torch.tensor([4, 0, 1], dtype=torch.int32)

    masked = _mask_padded_recurrent_accepted_tokens(
        accepted_tokens,
        actual_seq_lengths,
    )

    assert masked.dtype == torch.int32
    assert masked.tolist() == [2, 0, 4]


@pytest.mark.parametrize("overflow", [None, "spec", "non_spec"])
def test_builder310_pads_spec_decode_metadata_with_dummy_requests(overflow):
    builder = object.__new__(AscendGDNAttentionMetadataBuilder310)
    builder.spec_state_indices_tensor = torch.full((4, 2), -1, dtype=torch.int32)
    builder.spec_sequence_masks = torch.empty(4, dtype=torch.bool)
    builder.non_spec_token_indx = torch.empty(0, dtype=torch.int32)
    builder.spec_token_indx = torch.empty(8, dtype=torch.int32)
    builder.spec_query_start_loc = torch.empty(5, dtype=torch.int32)
    builder.num_accepted_tokens = torch.empty(4, dtype=torch.int32)
    builder.spec_actual_seq_lengths = None
    builder.use_full_cuda_graph = True
    attn_metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=2,
        spec_state_indices_tensor=torch.tensor(
            [[3, 30], [4, 40]],
            dtype=torch.int32,
        ),
        spec_sequence_masks=torch.tensor([True, True]),
        spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([2, 3], dtype=torch.int32),
        non_spec_token_indx=torch.empty(0, dtype=torch.int32),
        spec_token_indx=torch.arange(8, dtype=torch.int32),
    )

    if overflow is not None:
        if overflow == "spec":
            attn_metadata.spec_token_indx = torch.arange(9, dtype=torch.int32)
        else:
            attn_metadata.non_spec_token_indx = torch.arange(1, dtype=torch.int32)
        before = builder.spec_state_indices_tensor.clone()
        with pytest.raises(ValueError, match="graph token buffer capacity"):
            builder._pad_spec_decode_metadata(attn_metadata, graph_request_count=4)
        torch.testing.assert_close(builder.spec_state_indices_tensor, before)
        return

    builder._pad_spec_decode_metadata(attn_metadata, graph_request_count=4)
    builder._attach_spec_decode_metadata(attn_metadata)

    # 310P pads with PAD_SLOT_ID (-1), not NULL_BLOCK_ID (0), so FULL replay
    # does not write into mamba block 0. Pad accepted tokens stay 1 (not 0).
    assert attn_metadata.spec_state_indices_tensor.tolist() == [
        [3, 30],
        [4, 40],
        [PAD_SLOT_ID, PAD_SLOT_ID],
        [PAD_SLOT_ID, PAD_SLOT_ID],
    ]
    assert attn_metadata.spec_sequence_masks.tolist() == [True, True, False, False]
    assert attn_metadata.spec_query_start_loc.tolist() == [0, 4, 8, 8, 8]
    assert attn_metadata.num_accepted_tokens.tolist() == [2, 3, 1, 1]
    spec_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
    assert spec_meta.query_start_loc.data_ptr() == attn_metadata.spec_query_start_loc.data_ptr()
    assert spec_meta.cache_indices.data_ptr() == attn_metadata.spec_state_indices_tensor.data_ptr()
    assert spec_meta.num_accepted_tokens.data_ptr() == attn_metadata.num_accepted_tokens.data_ptr()
    assert attn_metadata.spec_decode_metadata.actual_seq_lengths is None


def test_mixed_decode_keeps_recurrent_state_separate_from_prefill(monkeypatch):
    meta = object.__new__(gdn.GDNAttentionMetadata)
    meta.num_decodes = meta.num_decode_tokens = meta.num_prefills = 1
    meta.num_actual_tokens = 3
    meta.spec_sequence_masks = meta.spec_token_indx = meta.non_spec_token_indx = None
    meta.spec_query_start_loc = meta.spec_state_indices_tensor = None
    meta.non_spec_query_start_loc = torch.tensor([0, 1, 3])
    meta.non_spec_state_indices_tensor = torch.tensor([2, 1])
    meta.has_initial_state = torch.tensor([True, False])
    meta.prefill_query_start_loc = torch.tensor([0, 2])
    meta.prefill_state_indices = meta.non_spec_state_indices_tensor[1:]
    meta.prefill_has_initial_state = meta.has_initial_state[1:]
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"x": meta}))
    monkeypatch.setattr(gdn, "enable_sp", lambda: False)
    monkeypatch.setattr(gdn, "maybe_save_kv_layer_to_connector", lambda *args: None)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_causal_conv1d_310", lambda x, *a, **kw: x, raising=False)
    monkeypatch.setattr(gdn, "fused_gdn_gating_pytorch", lambda _, a, b, bias: (a[None], b[None]))

    def decode(q, state, ssm_state_indices, **kwargs):
        state[ssm_state_indices] = 7
        return q + 10

    def prefill(q, initial_state, cu_seqlens, **kwargs):
        assert cu_seqlens.tolist() == [0, 2]
        assert initial_state.flatten().tolist() == [0.0]
        return q + 20, initial_state + 8

    monkeypatch.setattr(gdn, "npu_recurrent_gated_delta_rule_310", decode)
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule_310", prefill)
    state = torch.ones(3, 1, 1, 1)
    layer = SimpleNamespace(
        prefix="x",
        kv_cache=(None, state),
        conv1d=SimpleNamespace(weight=torch.ones(1, 1, 1), bias=None),
        activation=True,
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=lambda x: (None if x is None else x[None],) * 3,
    )
    x = torch.arange(3.0).view(-1, 1)
    out = torch.empty_like(x)
    AscendGatedDeltaNetAttention310._forward_core(layer, x, x, x, out)
    assert out.flatten().tolist() == [10, 21, 22]
    assert state.flatten().tolist() == [1, 8, 7]
