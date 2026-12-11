# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation
from vllm_ascend.models.qwen4_exp import gbsa, lightning_indexer, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAInt8C8Spec,
    QSAKVCacheFormat,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
    quantize_qsa_values,
)
from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter
from vllm_ascend.ops.triton.qwen4_exp.c8 import qli_padded_query_heads
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE
from vllm_ascend.ops.triton.qwen4_exp.union_cache import (
    _mark_pages,
    _mark_pages_vectorized,
    materialize_prepared_pages,
)


def test_c8_sparse_attention_matches_dense_quantized_reference(monkeypatch):
    def cpu_gbsa(query, keys, values, indices, counts, block_shape, **kw):
        assert query.dtype == keys.dtype == values.dtype == torch.int8
        assert kw["quant_mode"] == 7 and kw["p_quant_scale"].tolist() == [127.0]
        output = torch.zeros_like(query, dtype=kw["attention_out_dtype"])
        for head in range(query.shape[1]):
            kv_head = head // (query.shape[1] // keys.shape[2])
            seq_len = int(kw["seqused_kv"][0])
            toks = [g * 4 + o for g in indices[kv_head, 0, : int(counts[kv_head, 0])].tolist() for o in range(4)]
            toks.extend(range((seq_len // 4) * 4, seq_len))
            tok = torch.tensor(toks)
            page = kw["block_table"][0, tok // 128].long()
            k = keys[page, tok % 128, kv_head].float() * kw["k_dequant_scale"][page, kv_head, tok % 128, None]
            v = values[page, tok % 128, kv_head].float() * kw["v_dequant_scale"][kv_head]
            scores = (k @ (query[0, head].float() * kw["q_dequant_scale"][0, head])) * kw["softmax_scale"]
            exp = (scores - scores.max()).exp()
            output[0, head] = (((exp * 127).round() / 127) @ v / exp.sum()).to(output.dtype)
        return output, torch.empty(0)

    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    monkeypatch.setattr(
        gbsa, "generic_block_sparse_attention_metadata", lambda *a, **k: torch.zeros(1, dtype=torch.int32)
    )
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", cpu_gbsa)
    torch.manual_seed(7)
    seq_len, kv_heads = 135, 2
    k_cache = torch.zeros((2, 128, kv_heads, 128), dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((2, kv_heads, 128, 1), dtype=torch.float32)
    v_scale = torch.full((kv_heads, 128), 0.05, dtype=torch.float32)
    pages, offs = torch.arange(seq_len) // 128, torch.arange(seq_len) % 128
    k_cache[pages, offs], k_scales.transpose(1, 2)[pages, offs, :, 0] = quantize_qsa_rows(
        torch.randn(seq_len, kv_heads, 128, dtype=torch.bfloat16)
    )
    v_cache[pages, offs] = quantize_qsa_values(torch.randn(seq_len, kv_heads, 128, dtype=torch.bfloat16), v_scale)

    query = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    compact = torch.full((2, 515), -1, dtype=torch.int32)
    compact[:, :2] = torch.tensor([0, 32], dtype=torch.int32)
    compact[:, 512:515] = torch.tensor([132, 133, 134], dtype=torch.int32)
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
        p_scale=torch.tensor([127.0]),
    )
    assert out[0].isfinite().all() and not out[1].any()


@pytest.mark.parametrize("native_int8,expected_mask_mode", [(True, 3), (False, 0)])
def test_quantized_indexer_4head_abi_and_decode_dispatch(monkeypatch, native_int8, expected_mask_mode):
    assert [qli_padded_query_heads(h) for h in (4, 8, 16, 32, 64)] == [4, 8, 16, 32, 64]
    calls = []
    ops = SimpleNamespace(
        quant_lightning_indexer_metadata=lambda *a, **kw: (calls.append((a, kw)), torch.zeros(16, dtype=torch.int32))[
            1
        ],
        quant_lightning_indexer=lambda *a, **kw: (
            torch.zeros((a[0].shape[0], 1, a[5]), dtype=torch.int32),
            torch.empty(0),
        ),
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace())
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops, raising=False)
    monkeypatch.setattr(
        lightning_indexer, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: native_int8)
    )
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", lambda g, *a: a[-1].fill_(4))

    cache = torch.zeros((2, 32, 1, 132), dtype=torch.int8)
    qsa_int8_c8_indexer_cache_views(cache)[1].fill_(1.0)
    meta = SimpleNamespace(
        num_actual_tokens=3,
        num_prefills=0,
        decode_query_len=3,
        max_query_len=3,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        slot_mapping=torch.arange(3, dtype=torch.int64),
        token_to_req=torch.zeros(3, dtype=torch.int32),
        logical_positions=torch.tensor([10, 11, 12], dtype=torch.int32),
        seq_lens=torch.tensor([13], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
    )
    out = lightning_indexer.qsa_select_paged_tokens_lightning_v2(
        torch.randn(3, 4, 128, dtype=torch.bfloat16), cache, meta, 2048, 4
    )
    assert out.shape == (3, 2051) and calls[0][0][:4] == (4, 1, 128, 512)
    assert calls[0][1]["quant_mode"] == 2 and calls[0][1]["mask_mode"] == expected_mask_mode


def test_grouped_int8_prefill_schedule_and_union_guard(monkeypatch):
    cache = (
        torch.zeros((2, 128, 1, 128), dtype=torch.int8),
        torch.zeros((2, 128, 1, 128), dtype=torch.int8),
        torch.ones((2, 1, 128, 1)),
    )
    fresh = (torch.ones((1, 1, 128), dtype=torch.bfloat16), torch.ones((1, 1, 128), dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="requires NPU and Triton"):
        materialize_prepared_pages(cache, fresh, torch.tensor([0]), torch.tensor([0]), v_scale=torch.ones((1, 128)))

    tokens, captured = 512, []
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    monkeypatch.setattr(
        gbsa,
        "generic_block_sparse_attention_metadata",
        lambda *a, **kw: (captured.append(kw), torch.zeros(1, dtype=torch.int32))[1],
    )
    monkeypatch.setattr(
        gbsa,
        "generic_block_sparse_attention",
        lambda q, *a, **kw: (torch.ones_like(q, dtype=kw["attention_out_dtype"]), torch.empty(0)),
    )
    monkeypatch.setattr(
        lightning_indexer, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )

    block_table, seq_lens = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32), torch.tensor([tokens], dtype=torch.int32)
    cu_q, positions, reqs = (
        torch.tensor([0, tokens], dtype=torch.int32),
        torch.arange(tokens, dtype=torch.int32),
        torch.zeros(tokens, dtype=torch.int32),
    )
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda *a, **kw: SimpleNamespace(block_table=block_table, num_actual_tokens=tokens, max_query_len=tokens),
    )

    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = QSAInt8C8Spec(
        block_size=1664, num_kv_heads=1, head_size=128, head_size_v=128, dtype=torch.int8
    )
    common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True]),
        query_start_loc_cpu=cu_q,
        query_start_loc=cu_q,
        num_actual_tokens=tokens,
        num_reqs=1,
        seq_lens_cpu_upper_bound=seq_lens,
    )

    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
    )
    assert builder.uses_prefill_union() and builder.build(0, common).qsa_request_plan is not None

    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None), kv_transfer_config=None
    )
    main_meta = builder.build(0, common)
    assert not builder.uses_prefill_union() and main_meta.c8_prefill_kv_length == tokens

    layer = torch.nn.Module()
    layer.layer_name, layer.qsa_kv_format, layer.num_heads, layer.num_kv_heads, layer.head_dim = (
        "model.layers.0.self_attn",
        QSAKVCacheFormat.INT8_C8,
        4,
        1,
        128,
    )
    layer.kv_cache, layer.rotary_emb, layer.q_norm = (
        (torch.zeros((4, 128, 1, 128), dtype=torch.int8),),
        SimpleNamespace(cos_sin_cache=torch.zeros((16, 8))),
        SimpleNamespace(weight=torch.ones(1)),
    )
    layer.indexer = SimpleNamespace(
        qsa_indexer_format=QSAIndexerFormat.INT8_DYNAMIC,
        index_n_heads=4,
        index_head_dim=128,
        token_topk=2048,
        compress_ratio=4,
        skip_topk=False,
        raw_key_cache=SimpleNamespace(prefix="raw"),
        compressed_key_cache=SimpleNamespace(prefix="compressed", dtype=torch.int8),
    )
    side_meta = SimpleNamespace(
        num_actual_tokens=tokens,
        max_query_len=tokens,
        num_prefills=1,
        block_table=block_table,
        seq_lens=seq_lens,
        token_to_req=reqs,
        logical_positions=positions,
        query_start_loc=cu_q,
    )
    Qwen4ExpPreparedInputAdapter([layer]).prepare_attention_metadata(
        {layer.layer_name: main_meta, "raw": side_meta, "compressed": side_meta}, full_graph=False
    )
    assert getattr(main_meta, "qsa_c8_gbsa_metadata", None) is None

    compact = torch.full((tokens, 515), -1, dtype=torch.int32)
    compact[:, 0] = 0
    q = torch.randn(tokens, 4, 128, dtype=torch.bfloat16)
    kc = torch.zeros((4, 128, 1, 128), dtype=torch.int8)
    gbsa.qsa_int8_c8_attention(
        q,
        kc,
        kc,
        compact,
        block_table,
        reqs,
        positions,
        seq_lens,
        torch.zeros_like(q),
        torch.ones((1, 128)),
        torch.tensor([127.0]),
        key_scales=torch.ones((4, 1, 128, 1)),
        prefill_kv_length=main_meta.c8_prefill_kv_length,
        layer=layer,
        attn_metadata=main_meta,
    )
    assert (
        captured[0]["cu_seqlens_q"].tolist() == [0, tokens]
        and captured[0]["max_seqlen_q"] == tokens
        and captured[0]["quant_mode"] == 7
    )


def test_vectorized_sparse_page_marker_matches_reference():
    indices = torch.tensor([[0, 33, 99], [1, 32, -1], [0, 1, -1], [0, 31, -1]], dtype=torch.int32)
    positions, lengths, reqs = (
        torch.tensor([134, 129, -1, 127], dtype=torch.int32),
        torch.tensor([260, 130, 128], dtype=torch.int32),
        torch.tensor([0, 1, -1, 2], dtype=torch.int32),
    )
    table = torch.tensor([[5, 2, 7], [4, 6, -1], [1, 3, -1]], dtype=torch.int32)
    used = torch.zeros(8, dtype=torch.int32)
    _mark_pages_vectorized(indices, positions, lengths, reqs, table, used, groups=3, num_pages=8)
    assert used.tolist() == [0, 1, 1, 0, 1, 1, 1, 0]

    interp = pytest.importorskip("triton.runtime.interpreter").InterpretedFunction(_mark_pages.fn)
    used_triton = torch.zeros_like(used)
    interp[(4,)](
        indices,
        positions,
        lengths,
        reqs,
        table,
        used_triton,
        indices.stride(0),
        table.stride(0),
        table.stride(1),
        3,
        3,
        8,
        PAGE_SIZE=GBSA_PAGE_SIZE,
        COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
        GROUPS=3,
        TILE=4,
    )
    assert torch.equal(used_triton, used)
