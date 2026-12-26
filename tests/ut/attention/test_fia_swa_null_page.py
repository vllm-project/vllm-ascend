# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState


def _impl(key, value, *, bnsd=True, window=2048):
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.key_cache, impl.value_cache = key, value
    impl.kv_cache_dtype = key.dtype
    impl.use_bnsd_kv_cache = bnsd
    impl.sliding_window = window
    impl.attn_type = AttentionType.DECODER
    return impl


def _metadata(state=AscendAttentionState.ChunkedPrefill):
    return SimpleNamespace(
        attn_state=state,
        seq_lens=torch.tensor([129]),
        seq_lens_list=[129],
        actual_seq_lengths_q=[1],
        block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bnsd", [False, True])
@pytest.mark.parametrize(
    "state",
    [AscendAttentionState.DecodeOnly, AscendAttentionState.PrefillCacheHit, AscendAttentionState.ChunkedPrefill],
)
def test_each_cached_swa_read_neutralizes_only_the_null_page(dtype, bnsd, state):
    shape = (4, 2, 128, 16) if bnsd else (4, 128, 2, 16)
    key, value = (torch.ones(shape, dtype=dtype) for _ in range(2))
    impl = _impl(key, value, bnsd=bnsd)
    metadata = _metadata(state)
    for _ in range(2):
        # An idle/dummy step can poison page zero again after a previous read.
        key[0].fill_(float("nan"))
        value[0].fill_(float("nan"))
        _, _, block_size, table, lengths = impl._get_fia_params(None, None, metadata)
        assert block_size == 128
        assert table.data_ptr() == metadata.block_tables.data_ptr()
        assert lengths is metadata.seq_lens_list
        for cache in (key, value):
            assert torch.count_nonzero(cache[0]) == 0
            torch.testing.assert_close(cache[1:], torch.ones_like(cache[1:]), rtol=0, atol=0)


def test_null_page_clear_respects_strided_head_groups_and_lazy_cache_binding():
    key, value = (torch.ones(2, 4, 128, 16).transpose(0, 1) for _ in range(2))
    impl = _impl(key, value)
    impl.key_cache = impl.value_cache = None
    key[0].fill_(float("nan"))
    value[0].fill_(float("nan"))
    impl._get_fia_params(None, None, _metadata(), kv_cache=(key, value))
    for cache in (key, value):
        assert torch.count_nonzero(cache[0]) == 0
        torch.testing.assert_close(cache[1:], torch.ones_like(cache[1:]), rtol=0, atol=0)


def test_uncached_prefill_does_not_clear_cached_pages():
    key, value = (torch.full((4, 2, 128, 16), float("nan")) for _ in range(2))
    impl = _impl(key, value)
    current = torch.ones(1, 2, 16)
    result = impl._get_fia_params(current, current, _metadata(AscendAttentionState.PrefillNoCache))
    assert result[0] is current and result[1] is current and result[3] is None
    assert key.isnan().all() and value.isnan().all()


def test_kv_sharing_prefill_neutralizes_the_producer_cache_null_page():
    key, value = (torch.ones(4, 2, 128, 16) for _ in range(2))
    impl = _impl(key, value)
    key[0].fill_(float("nan"))
    value[0].fill_(float("nan"))
    impl._get_fia_params(None, None, _metadata(AscendAttentionState.PrefillNoCache))
    assert torch.count_nonzero(key[0]) == torch.count_nonzero(value[0]) == 0


@pytest.mark.parametrize("quantized", [False, True])
def test_full_attention_and_quantized_cache_are_unchanged(quantized):
    dtype = torch.int8 if quantized else torch.bfloat16
    key, value = (torch.full((4, 2, 128, 16), 7, dtype=dtype) for _ in range(2))
    impl = _impl(key, value, window=2048 if quantized else None)
    impl._get_fia_params(None, None, _metadata())
    assert (key == 7).all() and (value == 7).all()
