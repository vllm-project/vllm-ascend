# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation
from vllm_ascend.models.qwen4_exp import gbsa, lightning_indexer
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan
from vllm_ascend.models.qwen4_exp.c8_formats import qsa_int8_c8_indexer_cache_views as qsa_c8_indexer_cache_views
from vllm_ascend.models.qwen4_exp.union_layout import active_superset_page_bounds
from vllm_ascend.ops.triton.qwen4_exp.c8 import qli_padded_query_heads, store_qsa_c8_kv_rows


def cpu_gbsa(query, keys, values, indices, counts, block_shape, **kwargs):
    assert query.dtype == keys.dtype == values.dtype == torch.int8
    assert kwargs["quant_mode"] == 7 and kwargs["attention_out_dtype"] == torch.bfloat16
    assert kwargs["p_quant_scale"].tolist() == [127.0]
    output = torch.zeros_like(query, dtype=kwargs["attention_out_dtype"])
    cu_q = kwargs["cu_seqlens_q"].tolist()
    req_by_row = [r for r in range(len(cu_q) - 1) for _ in range(cu_q[r], cu_q[r + 1])]
    for row in range(query.shape[0]):
        req = req_by_row[row]
        seq_len = int(kwargs["seqused_kv"][req])
        for head in range(query.shape[1]):
            kv_head = head // (query.shape[1] // keys.shape[2])
            logical = [
                g * 4 + off
                for g in indices[kv_head, row, : int(counts[kv_head, row])].tolist()
                for off in range(4)
                if g * 4 + off < seq_len
            ]
            if kwargs.get("residual_block_mode", 0) == 1 and seq_len % 4:
                tail_start = (seq_len // 4) * 4
                logical.extend(t for t in range(tail_start, seq_len) if t not in logical)
            if logical:
                token = torch.tensor(logical)
                page = kwargs["block_table"][req, token // 128].long()
                k = keys[page, token % 128, kv_head].float() * kwargs["k_dequant_scale"][page, kv_head, token % 128, None]
                v = values[page, token % 128, kv_head].float() * kwargs["v_dequant_scale"][kv_head]
                q = query[row, head].float() * kwargs["q_dequant_scale"][row, head]
                scores = k @ q * kwargs["softmax_scale"]
                exponent = (scores - scores.max()).exp()
                output[row, head] = ((exponent * 127).round() / 127) @ v / exponent.sum()
    return output, torch.empty(0)


@pytest.mark.parametrize("tail", [0, 3])
def test_c8_sparse_attention_matches_dense_quantized_reference(monkeypatch, tail):
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", lambda *a, **k: torch.zeros(1, dtype=torch.int32))
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", cpu_gbsa)
    torch.manual_seed(7)
    seq_len = 132 + tail
    k_cache = torch.zeros((2, 128, 1, 128), dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((2, 1, 128), dtype=torch.float32)
    v_scale = torch.full((1, 128), 0.05, dtype=torch.float32)
    p_scale = torch.tensor([127.0], dtype=torch.float32)
    raw_k = torch.randn(seq_len, 1, 128, dtype=torch.bfloat16)
    raw_v = torch.randn(seq_len, 1, 128, dtype=torch.bfloat16)
    store_qsa_c8_kv_rows(k_cache, v_cache, k_scales, torch.arange(seq_len), raw_k, raw_v, v_scale)

    query = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    compact = torch.full((2, 515), -1, dtype=torch.int32)
    compact[:, 0] = 0
    compact[:, 1] = 128
    for off in range(tail):
        compact[:, 2 + off] = 132 + off
    # Row 1 simulates a padded graph slot with logical_position = -1 -> zero-masked output.
    out = torch.ones_like(query)
    gbsa.qsa_gbsa_attention(
        query,
        k_cache,
        v_cache,
        compact,
        torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([seq_len - 1, -1], dtype=torch.int32),
        torch.tensor([seq_len, 0], dtype=torch.int32),
        out,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int64),
        max_query_len=1,
        k_scale=k_scales,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    assert torch.isfinite(out).all()
    assert out[0].abs().sum() > 0
    assert (out[1] == 0).all()


def test_quantized_indexer_4head_abi_and_decode_dispatch(monkeypatch):
    import sys

    assert [qli_padded_query_heads(h) for h in (4, 8, 16, 32, 64)] == [4, 8, 16, 32, 64]
    calls = []

    def fake_meta(*args, **kwargs):
        calls.append(("meta", args, kwargs))
        return torch.zeros(16, dtype=torch.int32)

    def fake_qli(*args, **kwargs):
        calls.append(("qli", args, kwargs))
        return torch.zeros((args[0].shape[0], 1, args[5]), dtype=torch.int32), torch.empty(0)

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace())
    monkeypatch.setattr(
        torch.ops,
        "cann_ops_transformer",
        SimpleNamespace(quant_lightning_indexer_metadata=fake_meta, quant_lightning_indexer=fake_qli),
        raising=False,
    )
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", lambda g, *a: a[-1].fill_(4))

    cache = torch.zeros((2, 32, 1, 132), dtype=torch.int8)
    _, scales = qsa_c8_indexer_cache_views(cache)
    scales.fill_(1.0)
    query = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    out = lightning_indexer.qsa_select_paged_tokens_quantized(
        query,
        cache,
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.zeros(3, dtype=torch.int32),
        torch.tensor([10, 11, 12], dtype=torch.int32),
        torch.tensor([13], dtype=torch.int32),
        torch.tensor([0, 3], dtype=torch.int32),
        2048,
        4,
        decode_width=3,
    )
    assert out.shape == (3, 2051) and (out[:, :515] == 4).all()
    assert calls[0][1][:5] == (4, 1, 128, 512, 2)
    assert calls[1][1][0].shape == (3, 4, 128) and calls[1][1][6] == 2


def test_c8_union_superset_uses_active_pages_on_padded_block_table():
    # Two prefix-cached 128K requests with a wide padded block_table (2048 cols) still fit the 2048-page active budget.
    cols, ok = active_superset_page_bounds(torch.tensor([131072, 131072, 0, 0], dtype=torch.int32), 2, 2048)
    assert cols == 1024 and ok is True
    from vllm_ascend.ops.triton.qwen4_exp.union_cache import _ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT
    over_reqs = (_ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT // 1024) + 1
    cols_over, ok_over = active_superset_page_bounds(torch.full((over_reqs,), 131072, dtype=torch.int32), over_reqs, 2048)
    assert cols_over == 1024 and ok_over is False
    plan = build_qsa_request_plan(torch.tensor([0, 128, 129]), 129, torch.tensor([True, False]))
    assert len(plan.union_batches) == 1 and plan.decode_spans == ((128, 129),)



def test_int8_union_page_materialization_with_restore_indices_and_overlay():
    from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages

    k_cache = torch.zeros((3, 128, 1, 128), dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((3, 1, 128), dtype=torch.float32)
    v_scale = torch.full((1, 128), 0.25, dtype=torch.float32)
    k_cache[2, 0, 0] = 10
    v_cache[2, 0, 0] = 20
    k_scales[2, 0, 0] = 0.5

    fresh_k = torch.full((1, 1, 128), 7.0, dtype=torch.bfloat16)
    fresh_v = torch.full((1, 1, 128), 9.0, dtype=torch.bfloat16)
    pages = torch.tensor([2, -1], dtype=torch.int64)
    destinations = torch.tensor([128], dtype=torch.int64)
    restore_indices = torch.tensor([0, -1], dtype=torch.int32)
    out_k, out_v = materialize_prepared_pages(
        (k_cache, v_cache, k_scales),
        (fresh_k, fresh_v),
        pages,
        destinations,
        v_scale=v_scale,
        restore_indices=restore_indices,
    )
    assert out_k.shape == out_v.shape == (2, 128, 1, 128)
    torch.testing.assert_close(out_k[0, 0, 0], torch.full((128,), 5.0, dtype=torch.bfloat16))
    torch.testing.assert_close(out_v[0, 0, 0], torch.full((128,), 5.0, dtype=torch.bfloat16))
    torch.testing.assert_close(out_k[1, 0, 0], fresh_k[0, 0])
    torch.testing.assert_close(out_v[1, 0, 0], fresh_v[0, 0])
