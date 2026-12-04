# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import dsa_v41_native
from vllm_ascend.models.deepseek_v41 import cache_config


@pytest.mark.parametrize("ratio, rows", [(1, 128), (2, 64)])
def test_flashmla_cache_specs_keep_storage_rows(monkeypatch, ratio, rows):
    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    long = cache_config.make_mla_cache_spec(block_size=128, head_size=512, compress_ratio=ratio, flashmla_native=True)
    swa = cache_config.make_swa_cache_spec(
        block_size=128, window_size=128, head_size=512, dtype=torch.bfloat16, cache_dtype="auto", flashmla_native=True
    )
    assert (long.dtype, long.num_states, long.head_size, long.unpadded_page_size_bytes) == (
        torch.uint8,
        rows,
        288,
        rows * 288,
    )
    assert (swa.dtype, swa.head_size, swa.sliding_window) == (torch.uint8, 528, 128)


def test_native_decode_passes_pre_rope_q_and_separate_paged_kv(monkeypatch):
    impl = object.__new__(dsa_v41_native.AscendDSAV41NativeImpl)
    q = torch.ones((1, 64, 512), dtype=torch.bfloat16)
    swa_cache = torch.zeros((4, 128, 1, 528), dtype=torch.uint8)
    long_cache = torch.zeros((4, 64, 1, 288), dtype=torch.uint8)
    qstart = torch.tensor([0, 1], dtype=torch.int32)
    swa = SimpleNamespace(
        num_actual_reqs=1,
        num_reqs=1,
        query_start_loc=qstart,
        block_table=torch.tensor([[2]]),
        ori_sparse_indices=torch.tensor([[[7]]]),
        ori_topk_length=torch.tensor([[1]]),
    )
    long = SimpleNamespace(block_table=torch.tensor([[3]]), query_start_loc=qstart)
    metadata = SimpleNamespace(swa=swa, attention=long)
    selected = torch.tensor([[5]])
    attn = SimpleNamespace(window_size=128)
    positions = torch.tensor([7])
    calls = []

    def map_rows(indices, lengths, table, query_start_loc, requests, page_rows):
        calls.append((requests, page_rows))
        assert query_start_loc is qstart
        return table * page_rows + indices.reshape(1, 1)

    def fused(kernel, current_attn, query, token_positions, **kwargs):
        assert current_attn is attn and query is q and token_positions is positions
        assert kwargs["k_cache"] is swa_cache and kwargs["extra_k_cache"] is long_cache
        assert kwargs["indices_in_kvcache"].item() == 263
        assert kwargs["extra_indices_in_kvcache"].item() == 197
        return query, None

    monkeypatch.setattr(dsa_v41_native, "physical_slots", map_rows)
    impl.flashmla = SimpleNamespace(decode=object())
    impl._call_fused = fused
    assert impl._decode(attn, q, positions, metadata, swa_cache, long_cache, selected, None) == (q, None)
    assert calls == [(1, 128), (1, 64)]
