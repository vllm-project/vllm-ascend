# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Regression tests for zeroing padded query tail rows in attention outputs (#26940)."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention import attention_v1, fa_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState
from vllm_ascend.models.step5 import sparse_attention


@pytest.mark.parametrize("num_tokens", [4, 6])
def test_step5_dsa_zeros_padded_query_tail(monkeypatch, num_tokens):
    query_num_tokens = 6
    query = torch.randn(query_num_tokens, 2, 8)
    output = torch.full((query_num_tokens + 1, 2, 8), float("nan"))

    md = sparse_attention.AscendStep5DSAMetadata.__new__(sparse_attention.AscendStep5DSAMetadata)
    md.num_actual_tokens = num_tokens
    md.num_decodes = 0
    md.num_prefills = 1
    md.num_decode_tokens = 0
    md.decode = None

    impl = sparse_attention.AscendStep5DSAImpl.__new__(sparse_attention.AscendStep5DSAImpl)
    monkeypatch.setattr(
        sparse_attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"step5.attn": md}),
    )
    monkeypatch.setattr(sparse_attention, "attention_transfer_window", nullcontext)
    monkeypatch.setattr(impl, "_update_summary_state", lambda *args, **kwargs: None)

    def fake_prefill(*, query, output, token_offset, **kwargs):
        output[token_offset : token_offset + query.shape[0]].fill_(2.0)

    monkeypatch.setattr(impl, "_forward_prefill", fake_prefill)

    layer = SimpleNamespace(layer_name="step5.attn")
    zeros = torch.zeros(query_num_tokens, 2, 8)
    result = impl.forward(
        layer=layer,
        query=query,
        kv_cache=(zeros, zeros),
        index_q=zeros,
        index_k=zeros,
        index_z=zeros,
        weights=zeros,
        output=output,
        positions=torch.arange(query_num_tokens),
    )

    assert result is output
    torch.testing.assert_close(output[:num_tokens], torch.full((num_tokens, 2, 8), 2.0))
    if num_tokens < query_num_tokens:
        assert torch.count_nonzero(output[num_tokens:query_num_tokens]) == 0
        assert not output[num_tokens:query_num_tokens].isnan().any()
    assert output[query_num_tokens].isnan().all()


@pytest.mark.parametrize("num_tokens", [4, 6])
def test_fia_zeros_padded_query_tail(monkeypatch, num_tokens):
    query_num_tokens = 6
    query = torch.randn(query_num_tokens, 2, 8)
    output = torch.full((query_num_tokens + 1, 2, 8), float("nan"))

    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.sinks = None
    impl.sliding_window = None
    impl.attn_type = AttentionType.DECODER
    impl.num_heads = 2
    impl.num_kv_heads = 2
    impl.head_size = 8
    impl.scale = 0.1
    impl.key_cache = None
    impl.value_cache = None

    monkeypatch.setattr(attention_v1, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    monkeypatch.setattr(
        impl,
        "_get_fia_params",
        lambda key, value, attn_metadata, kv_cache: (
            key,
            value,
            128,
            torch.zeros((1, 1), dtype=torch.int32),
            [num_tokens],
        ),
    )
    monkeypatch.setattr(
        attention_v1.torch_npu,
        "npu_fused_infer_attention_score",
        lambda **kwargs: (torch.full((kwargs["query"].shape[0], 2, 8), 3.0), None),
    )

    attn_metadata = SimpleNamespace(
        attn_state=AscendAttentionState.PrefillCacheHit,
        actual_seq_lengths_q=[num_tokens],
        causal=True,
        num_decodes=0,
        num_prefills=1,
        max_query_len=num_tokens,
        attn_mask=None,
    )

    result = impl.forward_fused_infer_attention(query, query, query, attn_metadata, output)
    assert result is output
    torch.testing.assert_close(output[:num_tokens], torch.full((num_tokens, 2, 8), 3.0))
    if num_tokens < query_num_tokens:
        assert torch.count_nonzero(output[num_tokens:query_num_tokens]) == 0
        assert not output[num_tokens:query_num_tokens].isnan().any()
    assert output[query_num_tokens].isnan().all()


@pytest.mark.parametrize("via_entry", [True, False])
@pytest.mark.parametrize("num_tokens", [4, 6])
def test_fia_chunked_prefill_split_zeros_padded_query_tail(monkeypatch, via_entry, num_tokens):
    query_num_tokens = 6
    query = torch.randn(query_num_tokens, 2, 8)
    output = torch.full((query_num_tokens + 1, 2, 8), float("nan"))

    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.sinks = None
    impl.sliding_window = None
    impl.attn_type = AttentionType.DECODER
    impl.num_heads = 2
    impl.num_kv_heads = 2
    impl.head_size = 8
    impl.scale = 0.1
    impl.key_cache = None
    impl.value_cache = None

    block_table = torch.zeros((2, 1), dtype=torch.int32)
    monkeypatch.setattr(attention_v1, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    monkeypatch.setattr(attention_v1.envs_vllm, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(
        impl,
        "_get_fia_params",
        lambda key, value, attn_metadata, kv_cache: (key, value, 128, block_table, [5, num_tokens - 1]),
    )
    monkeypatch.setattr(
        attention_v1.torch_npu,
        "npu_fused_infer_attention_score",
        lambda **kwargs: (torch.full((kwargs["query"].shape[0], 2, 8), 4.0), None),
    )

    attn_metadata = SimpleNamespace(
        attn_state=AscendAttentionState.ChunkedPrefill,
        actual_seq_lengths_q=[1, num_tokens],
        seq_lens_list=[5, num_tokens - 1],
        causal=True,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=1,
        max_query_len=num_tokens - 1,
        attn_mask=None,
    )

    if via_entry:
        result = impl.forward_fused_infer_attention(query, query, query, attn_metadata, output)
    else:
        result = impl._forward_fia_chunked_prefill_split(query, query, query, 128, block_table, attn_metadata, output)

    assert result is output
    torch.testing.assert_close(output[:num_tokens], torch.full((num_tokens, 2, 8), 4.0))
    if num_tokens < query_num_tokens:
        assert torch.count_nonzero(output[num_tokens:query_num_tokens]) == 0
        assert not output[num_tokens:query_num_tokens].isnan().any()
    assert output[query_num_tokens].isnan().all()


@pytest.mark.parametrize("num_tokens", [4, 6])
def test_fa_v1_zeros_padded_query_tail(monkeypatch, num_tokens):
    query_num_tokens = 6
    query = torch.randn(query_num_tokens, 2, 128)
    output = torch.full((query_num_tokens + 1, 2, 128), float("nan"))

    # Simulate CANN flash_attn returning uninitialized NaN garbage in padded tail rows.
    kernel_result = torch.full((query_num_tokens, 2, 128), float("nan"))
    kernel_result[:num_tokens].fill_(5.0)
    ops = SimpleNamespace(flash_attn=Mock(return_value=(kernel_result, None)))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    monkeypatch.setattr(fa_v1, "attention_transfer_window", nullcontext)

    impl = fa_v1.AscendFlashAttentionImpl.__new__(fa_v1.AscendFlashAttentionImpl)
    impl.key_cache = None
    impl.value_cache = None
    impl.sinks = None
    impl.scale = 0.1

    metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        block_tables=torch.zeros((1, 1), dtype=torch.int32),
        flash_attn_plan=(None, {"mask_mode": False}),
        flash_attn_mask=None,
    )

    result = impl.forward_impl(query, None, None, None, metadata, output)
    assert result is output
    torch.testing.assert_close(output[:num_tokens], torch.full((num_tokens, 2, 128), 5.0))
    if num_tokens < query_num_tokens:
        assert torch.count_nonzero(output[num_tokens:query_num_tokens]) == 0
        assert not output[num_tokens:query_num_tokens].isnan().any()
    assert output[query_num_tokens].isnan().all()


@pytest.mark.parametrize("num_tokens", [4, 6])
def test_flash_attention_v3_zeros_padded_query_tail(monkeypatch, num_tokens):
    monkeypatch.setitem(
        sys.modules,
        "flash_attn_npu_3",
        SimpleNamespace(flash_attn_with_kvcache=None, get_scheduler_metadata=None),
    )
    from vllm_ascend.attention import flash_attention_v3

    query_num_tokens = 6
    query = torch.randn(query_num_tokens, 2, 128, dtype=torch.bfloat16)
    output = torch.full((query_num_tokens + 1, 2, 128), float("nan"), dtype=torch.bfloat16)

    # Simulate flash_attn_with_kvcache leaving uninitialized NaNs past num_actual_tokens.
    kernel_result = torch.full((query_num_tokens, 2, 128), float("nan"), dtype=torch.bfloat16)
    kernel_result[:num_tokens].fill_(6.0)
    monkeypatch.setattr(flash_attention_v3, "flash_attn_with_kvcache", Mock(return_value=kernel_result))
    monkeypatch.setattr(flash_attention_v3, "attention_transfer_window", nullcontext)

    impl = flash_attention_v3.AscendFlashAttentionImpl.__new__(flash_attention_v3.AscendFlashAttentionImpl)
    impl.num_heads = 2
    impl.num_kv_heads = 2
    impl.head_size = 128
    impl.scale = 0.1
    impl.logits_soft_cap = 0.0
    impl.sliding_window = None
    impl.vllm_config = None
    monkeypatch.setattr(flash_attention_v3.envs_vllm, "VLLM_KV_CACHE_LAYOUT", "NHD")

    scheduler_key = (2, 2, 128, torch.bfloat16, 0.1, 0.0, None)
    metadata = SimpleNamespace(
        pcp_partitioned=False,
        num_actual_tokens=num_tokens,
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        block_tables=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        max_query_len=num_tokens,
        causal=True,
        scheduler_metadata={scheduler_key: torch.zeros(8, dtype=torch.uint8)},
    )
    layer = SimpleNamespace(layer_name="fa3.attn", _k_scale_float=1.0, _v_scale_float=1.0)
    kv_cache = (torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16), torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16))

    result = impl.forward(layer, query, None, None, kv_cache, metadata, output)
    assert result is output
    torch.testing.assert_close(output[:num_tokens], torch.full((num_tokens, 2, 128), 6.0, dtype=torch.bfloat16))
    if num_tokens < query_num_tokens:
        assert torch.count_nonzero(output[num_tokens:query_num_tokens]) == 0
        assert not output[num_tokens:query_num_tokens].isnan().any()
    assert output[query_num_tokens].isnan().all()


@pytest.mark.parametrize("num_tokens", [4, 6])
def test_fa3_v1_zeros_padded_query_tail(monkeypatch, num_tokens):
    monkeypatch.setitem(sys.modules, "flash_attn_npu_v3", SimpleNamespace(flash_attn_with_kvcache=None))
    from vllm_ascend.attention import fa3_v1

    query_num_tokens = 6
    query = torch.randn(query_num_tokens, 2, 128)
    output = torch.full((query_num_tokens + 1, 2, 128), float("nan"))

    impl = fa3_v1.AscendFAImpl.__new__(fa3_v1.AscendFAImpl)
    monkeypatch.setattr(
        impl,
        "_flash_attn_with_kvcache",
        lambda q, *args, **kwargs: torch.full((q.shape[0], 2, 128), 7.0),
    )

    class _FakeSeqLens:
        def __init__(self, vals):
            self._vals = vals

        def __getitem__(self, item):
            return _FakeSeqLens(self._vals[item])

        def npu(self):
            return self._vals

        def __iter__(self):
            return iter(self._vals)

    metadata = SimpleNamespace(
        actual_seq_lengths_q=[num_tokens],
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        block_tables=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        seq_lens=_FakeSeqLens([num_tokens]),
    )

    result = impl.forward_impl(query, query, query, (), metadata, output)
    assert result is output
    torch.testing.assert_close(output[:num_tokens], torch.full((num_tokens, 2, 128), 7.0))
    if num_tokens < query_num_tokens:
        assert torch.count_nonzero(output[num_tokens:query_num_tokens]) == 0
        assert not output[num_tokens:query_num_tokens].isnan().any()
    assert output[query_num_tokens].isnan().all()
