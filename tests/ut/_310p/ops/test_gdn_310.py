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
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

import vllm_ascend._310p.attention.gdn_310 as gdn
from vllm_ascend._310p.attention.gdn_310 import (
    AscendGatedDeltaNetAttention310,
    _zero_padded_tokens,
)
from vllm_ascend._310p.attention.gdn_attn_builder_310 import (
    AscendGDNAttentionBackend310,
    AscendGDNAttentionMetadataBuilder310,
    _mixed_decode_layout,
)
from vllm_ascend._310p.ops.fla.gdn_310 import _flatten_state_indices, _mask_padded_recurrent_accepted_tokens
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder


def test_ascend_gdn_attention_310_uses_310p_backend():
    assert AscendGatedDeltaNetAttention310.get_attn_backend(object()) is AscendGDNAttentionBackend310
    assert AscendGDNAttentionBackend310.get_builder_cls() is AscendGDNAttentionMetadataBuilder310


@pytest.mark.parametrize("dim_first", [False, True])
def test_310p_gdn_requires_sequence_first_conv_state(monkeypatch, dim_first):
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: dim_first)
    monkeypatch.setattr(gdn, "_original_get_state_dtype", lambda _: (torch.float16, torch.float32))

    if dim_first:
        with pytest.raises(NotImplementedError, match="VLLM_SSM_CONV_STATE_LAYOUT=SD"):
            AscendGatedDeltaNetAttention310.get_state_dtype(object())
    else:
        assert AscendGatedDeltaNetAttention310.get_state_dtype(object()) == (torch.float16, torch.float16)


@pytest.mark.parametrize("with_spec", [False, True])
def test_mixed_gdn_shares_convolution_and_keeps_decode_recurrent(monkeypatch, with_spec):
    tensor = torch.tensor
    slots = tensor([2, 4])
    start_loc = tensor([0, 1, 3])
    metadata = Mock(spec=GDNAttentionMetadata)
    metadata.configure_mock(
        num_prefills=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_actual_tokens=3,
        has_initial_state=tensor([True, False]),
        non_spec_query_start_loc=start_loc,
        non_spec_state_indices_tensor=slots,
        spec_query_start_loc=None,
        spec_sequence_masks=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
    )
    if with_spec:
        # Verify, prefill, then ordinary decode. The combined output must
        # retain this order even though non-spec kernels run decode first.
        metadata.configure_mock(
            num_actual_tokens=5,
            num_spec_decodes=1,
            num_prefills=2,
            num_decodes=0,
            num_decode_tokens=0,
            has_initial_state=tensor([False, True]),
            non_spec_state_indices_tensor=tensor([4, 2]),
            spec_query_start_loc=tensor([0, 2]),
            spec_token_indx=tensor([0, 1]),
            spec_sequence_masks=tensor([True, False, False]),
            spec_state_indices_tensor=tensor([[1, 3]]),
            spec_decode_metadata=SimpleNamespace(
                spec_causal_conv1d=SimpleNamespace(
                    query_start_loc=tensor([0, 2]),
                    cache_indices=tensor([[1, 3]]),
                    num_accepted_tokens=tensor([1]),
                ),
            ),
            mixed_decode_metadata_310=_mixed_decode_layout(
                tensor([0, 2, 4, 5]), [False, True, False], [True, False, False], "cpu"
            ),
        )
    conv_state = torch.zeros(6, 1)
    ssm_state = torch.full((6, 1, 1, 1), 3.0)
    layer = SimpleNamespace(
        prefix="layer",
        kv_cache=(conv_state, ssm_state),
        conv1d=SimpleNamespace(weight=torch.zeros(1, 1, 1), bias=None),
        activation=True,
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=lambda values: (values.unsqueeze(0),) * 3 if values is not None else (None,) * 3,
    )

    def conv(values, weights, *, conv_states, query_start_loc, cache_indices, run_mode, **kwargs):
        conv_states[cache_indices] = 1 + run_mode
        if run_mode == 1:
            assert kwargs["num_accepted_tokens"] is not None
            assert query_start_loc.tolist() == [0, 2]
            return values + 30
        assert query_start_loc.tolist() == [0, 1, 3]
        assert cache_indices.tolist() == [2, 4]
        assert kwargs["initial_state_mode"].tolist() == [True, False]
        return values + 20

    def recurrent(*, q, state, cu_seqlens, ssm_state_indices, **kwargs):
        if kwargs.get("num_accepted_tokens") is not None:
            assert cu_seqlens.tolist() == [0, 2]
            state[ssm_state_indices] += 2
            return q + 300
        assert cu_seqlens.tolist() == [0, 1]
        state[ssm_state_indices] += 1
        return q + 100

    def chunk(*, q, initial_state, cu_seqlens, **kwargs):
        assert cu_seqlens.tolist() == [0, 2]
        assert torch.count_nonzero(initial_state) == 0
        return q + 200, initial_state + 8

    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"layer": metadata}))
    monkeypatch.setattr(gdn, "enable_sp", lambda: False)
    monkeypatch.setattr(gdn, "maybe_save_kv_layer_to_connector", lambda *args: None)
    token_count = metadata.num_actual_tokens
    monkeypatch.setattr(gdn, "fused_gdn_gating_pytorch", lambda *args: (torch.zeros(1, token_count, 1),) * 2)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_causal_conv1d_310", conv, raising=False)
    monkeypatch.setattr(gdn, "npu_recurrent_gated_delta_rule_310", recurrent)
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule_310", chunk)

    output = torch.empty(token_count, 1)
    a = b = torch.zeros_like(output)
    qkv = tensor([[4.0], [5.0], [2.0], [3.0], [1.0]]) if with_spec else tensor([[1.0], [2.0], [3.0]])
    AscendGatedDeltaNetAttention310._forward_core(layer, qkv, b, a, output)
    expected = (
        tensor([[334.0], [335.0], [222.0], [223.0], [121.0]]) if with_spec else tensor([[121.0], [222.0], [223.0]])
    )
    torch.testing.assert_close(output, expected)
    spec_conv_state = 2 if with_spec else 0
    spec_ssm_state = 5 if with_spec else 3
    assert conv_state.flatten().tolist() == [0, spec_conv_state, 1, spec_conv_state, 1, 0]
    assert ssm_state.flatten().tolist() == [3, spec_ssm_state, 4, spec_ssm_state, 8, 3]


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
