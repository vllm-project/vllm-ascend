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
)
from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter
from vllm_ascend.ops.triton.qwen4_exp.c8 import qli_padded_query_heads, store_qsa_c8_kv_rows
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE
from vllm_ascend.ops.triton.qwen4_exp.union_cache import (
    _mark_pages,
    _mark_pages_vectorized,
    _restore_int8_pages,
    _scatter_current,
    materialize_prepared_pages,
)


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
                k = (
                    keys[page, token % 128, kv_head].float()
                    * kwargs["k_dequant_scale"][page, kv_head, token % 128, None]
                )
                v = values[page, token % 128, kv_head].float() * kwargs["v_dequant_scale"][kv_head]
                q = query[row, head].float() * kwargs["q_dequant_scale"][row, head]
                scores = k @ q * kwargs["softmax_scale"]
                exponent = (scores - scores.max()).exp()
                output[row, head] = ((exponent * 127).round() / 127) @ v / exponent.sum()
    return output, torch.empty(0)


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("tail", [0, 3])
def test_c8_sparse_attention_matches_dense_quantized_reference(monkeypatch, kv_heads, tail):
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    monkeypatch.setattr(
        gbsa, "generic_block_sparse_attention_metadata", lambda *a, **k: torch.zeros(1, dtype=torch.int32)
    )
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", cpu_gbsa)
    torch.manual_seed(7)
    seq_len = 132 + tail
    k_cache = torch.zeros((2, 128, kv_heads, 128), dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((2, kv_heads, 128, 1), dtype=torch.float32)
    v_scale = torch.full((kv_heads, 128), 0.05, dtype=torch.float32)
    p_scale = torch.tensor([127.0], dtype=torch.float32)
    raw_k = torch.randn(seq_len, kv_heads, 128, dtype=torch.bfloat16)
    raw_v = torch.randn(seq_len, kv_heads, 128, dtype=torch.bfloat16)
    store_qsa_c8_kv_rows(k_cache, v_cache, k_scales, torch.arange(seq_len), raw_k, raw_v, v_scale)

    query = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    compact = torch.full((2, 515), -1, dtype=torch.int32)
    compact[:, 0] = 0
    compact[:, 1] = 32
    for off in range(tail):
        compact[:, 512 + off] = 132 + off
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
    q_codes, q_scales = quantize_qsa_rows(query[:1])
    selected_tokens = [0, 1, 2, 3, 128, 129, 130, 131, *(132 + off for off in range(tail))]
    tok = torch.tensor(selected_tokens)
    pages = tok // 128
    offs = tok % 128
    for h in range(4):
        kvh = h // (4 // kv_heads)
        k_ref = k_cache[pages, offs, kvh].float() * k_scales[pages, kvh, offs, 0].unsqueeze(-1)
        v_ref = v_cache[pages, offs, kvh].float() * v_scale[kvh]
        q_ref = q_codes[0, h].float() * q_scales[0, h]
        scores = (k_ref @ q_ref) * (128**-0.5)
        exp = (scores - scores.max()).exp()
        expected = (((exp * 127.0).round() / 127.0) @ v_ref / exp.sum()).to(torch.bfloat16)
        torch.testing.assert_close(out[0, h], expected, rtol=1e-2, atol=1e-2)
    assert (out[1] == 0).all()


@pytest.mark.parametrize("native_int8,expected_mask_mode", [(True, 3), (False, 0)])
def test_quantized_indexer_4head_abi_and_decode_dispatch(monkeypatch, native_int8, expected_mask_mode):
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
    monkeypatch.setattr(
        lightning_indexer,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: native_int8),
    )
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", lambda g, *a: a[-1].fill_(4))

    cache = torch.zeros((2, 32, 1, 132), dtype=torch.int8)
    _, scales = qsa_int8_c8_indexer_cache_views(cache)
    scales.fill_(1.0)
    query = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    attn_meta = SimpleNamespace(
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
    out = lightning_indexer.qsa_select_paged_tokens_lightning_v2(query, cache, attn_meta, 2048, 4)
    assert out.shape == (3, 2051) and (out[:, :515] == 4).all()
    assert calls[0][1][:4] == (4, 1, 128, 512)
    assert calls[0][2]["quant_mode"] == 2 and calls[0][2]["mask_mode"] == expected_mask_mode
    assert calls[1][1][0].shape == (3, 4, 128) and calls[1][2]["quant_mode"] == 2


def test_int8_union_page_materialization_with_restore_indices_and_overlay():
    k_cache = torch.zeros((3, 128, 1, 128), dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((3, 1, 128, 1), dtype=torch.float32)
    v_scale = torch.full((1, 128), 0.25, dtype=torch.float32)
    k_cache[2, 0, 0] = 10
    v_cache[2, 0, 0] = 20
    k_scales[2, 0, 0, 0] = 0.5

    fresh_k = torch.full((1, 1, 128), 7.0, dtype=torch.bfloat16)
    fresh_v = torch.full((1, 1, 128), 9.0, dtype=torch.bfloat16)
    pages = torch.tensor([2, -1], dtype=torch.int64)
    destinations = torch.tensor([128], dtype=torch.int64)
    restore_indices = torch.tensor([0, -1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="requires NPU and Triton"):
        materialize_prepared_pages(
            (k_cache, v_cache, k_scales),
            (fresh_k, fresh_v),
            pages,
            destinations,
            v_scale=v_scale,
            restore_indices=restore_indices,
        )

    interpreter_mod = pytest.importorskip("triton.runtime.interpreter")
    out_k = fresh_k.new_zeros((2, 128, 1, 128))
    out_v = fresh_v.new_zeros((2, 128, 1, 128))
    ks_3d = k_scales.squeeze(-1)
    interpreter_mod.InterpretedFunction(_restore_int8_pages.fn)[(4,)](
        pages,
        restore_indices,
        k_cache,
        v_cache,
        ks_3d,
        v_scale,
        out_k,
        out_v,
        k_cache.stride(0),
        v_cache.stride(0),
        ks_3d.stride(0),
        ks_3d.stride(1),
        4,
        2,
        HEADS=1,
        DIM=128,
        COL_BLOCK=128,
        EVEN_DIM=True,
        PAGE_SIZE=128,
        ROWS=64,
        USE_RESTORE_INDICES=True,
    )
    interpreter_mod.InterpretedFunction(_scatter_current.fn)[(1,)](
        destinations,
        fresh_k,
        fresh_v,
        out_k,
        out_v,
        fresh_k.stride(0),
        fresh_v.stride(0),
        fresh_k.stride(1),
        fresh_v.stride(1),
        fresh_k.stride(-1),
        fresh_v.stride(-1),
        1,
        256,
        HEADS=1,
        HND=False,
        PAGE_SIZE=128,
        DIM=128,
        COL_BLOCK=128,
        EVEN_DIM=True,
    )
    torch.testing.assert_close(out_k[0, 0, 0], torch.full((128,), 5.0, dtype=torch.bfloat16))
    torch.testing.assert_close(out_v[0, 0, 0], torch.full((128,), 5.0, dtype=torch.bfloat16))
    torch.testing.assert_close(out_k[1, 0, 0], fresh_k[0, 0])
    torch.testing.assert_close(out_v[1, 0, 0], fresh_v[0, 0])
    assert (out_k[1, 1:] == 0).all() and (out_v[1, 1:] == 0).all()


def test_grouped_int8_prefill_schedule_not_shadowed_by_input_adapter(monkeypatch):
    tokens = 512
    captured_meta_kwargs: list[dict] = []
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())

    def record_gbsa_meta(*args, **kwargs):
        captured_meta_kwargs.append(kwargs)
        return torch.zeros(1, dtype=torch.int32)

    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", record_gbsa_meta)
    monkeypatch.setattr(
        gbsa,
        "generic_block_sparse_attention",
        lambda q, *a, **kw: (torch.ones_like(q, dtype=kw["attention_out_dtype"]), torch.empty(0)),
    )

    layer = torch.nn.Module()
    layer.layer_name = "model.layers.0.self_attn"
    layer.qsa_kv_format = QSAKVCacheFormat.INT8_C8
    layer.num_heads = 4
    layer.num_kv_heads = 1
    layer.head_dim = 128
    layer.kv_cache = (torch.zeros((4, 128, 1, 128), dtype=torch.int8),)
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros((16, 8)))
    layer.q_norm = SimpleNamespace(weight=torch.ones(1))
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

    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    seq_lens = torch.tensor([tokens], dtype=torch.int32)
    token_to_req = torch.zeros(tokens, dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int32)
    query_start_loc = torch.tensor([0, tokens], dtype=torch.int32)
    common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True]),
        query_start_loc_cpu=query_start_loc,
        query_start_loc=query_start_loc,
        num_actual_tokens=tokens,
        num_reqs=1,
        seq_lens_cpu_upper_bound=seq_lens,
    )
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda *a, **kw: SimpleNamespace(
            block_table=block_table,
            num_actual_tokens=tokens,
            max_query_len=tokens,
        ),
    )
    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = QSAInt8C8Spec(
        block_size=1664,
        num_kv_heads=1,
        head_size=128,
        head_size_v=128,
        dtype=torch.int8,
    )
    attn_cfg = SimpleNamespace(hisparse_config=None)
    # Disaggregated P-only producers take the Union BF16 prefill path.
    builder.vllm_config = SimpleNamespace(
        attention_config=attn_cfg,
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
    )
    assert builder.uses_prefill_union()
    producer_meta = builder.build(0, common)
    assert producer_meta.qsa_request_plan is not None
    assert getattr(producer_meta, "c8_prefill_kv_length", None) is None

    # Standalone / non-producer INT8 C8 instances keep `uses_prefill_union() == False`
    # and populate `c8_prefill_kv_length` in `build()`.
    builder.vllm_config = SimpleNamespace(attention_config=attn_cfg, kv_transfer_config=None)
    assert not builder.uses_prefill_union()
    main_meta = builder.build(0, common)
    assert main_meta.c8_prefill_kv_length == tokens
    assert getattr(main_meta, "qsa_request_cu_q", None) is None
    side_meta = SimpleNamespace(
        num_actual_tokens=tokens,
        max_query_len=tokens,
        num_prefills=1,
        block_table=block_table,
        seq_lens=seq_lens,
        token_to_req=token_to_req,
        logical_positions=positions,
        query_start_loc=query_start_loc,
    )
    monkeypatch.setattr(
        lightning_indexer,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _cap: False),
    )
    adapter = Qwen4ExpPreparedInputAdapter([layer])
    adapter.prepare_attention_metadata(
        {layer.layer_name: main_meta, "raw": side_meta, "compressed": side_meta},
        full_graph=False,
    )
    assert getattr(main_meta, "qsa_c8_gbsa_metadata", None) is None

    query = torch.randn(tokens, 4, 128, dtype=torch.bfloat16)
    k_cache = torch.zeros((4, 128, 1, 128), dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((4, 1, 128, 1), dtype=torch.float32)
    v_scale = torch.ones((1, 128), dtype=torch.float32)
    p_scale = torch.tensor([127.0], dtype=torch.float32)
    compact = torch.full((tokens, 515), -1, dtype=torch.int32)
    compact[:, 0] = 0
    out = torch.zeros_like(query)
    gbsa.qsa_int8_c8_attention(
        query,
        k_cache,
        v_cache,
        compact,
        block_table,
        token_to_req,
        positions,
        seq_lens,
        out,
        v_scale,
        p_scale,
        key_scales=k_scales,
        prefill_kv_length=main_meta.c8_prefill_kv_length,
        layer=layer,
        attn_metadata=main_meta,
    )
    assert len(captured_meta_kwargs) == 1
    assert captured_meta_kwargs[0]["cu_seqlens_q"].tolist() == [0, tokens]
    assert captured_meta_kwargs[0]["max_seqlen_q"] == tokens


def test_vectorized_sparse_page_marker_matches_reference():
    indices = torch.full((4, 7), -1, dtype=torch.int32)
    indices[0, :3] = torch.tensor([0, 33, 99], dtype=torch.int32)
    indices[1, :2] = torch.tensor([1, 32], dtype=torch.int32)
    indices[2, :2] = torch.tensor([0, 1], dtype=torch.int32)
    indices[3, :2] = torch.tensor([0, 31], dtype=torch.int32)
    positions = torch.tensor([134, 129, -1, 127], dtype=torch.int32)
    lengths = torch.tensor([260, 130, 128], dtype=torch.int32)
    requests = torch.tensor([0, 1, -1, 2], dtype=torch.int32)
    table = torch.tensor([[5, 2, 7], [4, 6, -1], [1, 3, -1]], dtype=torch.int32)
    used = torch.zeros(8, dtype=torch.int32)
    _mark_pages_vectorized(indices, positions, lengths, requests, table, used, groups=4, num_pages=8)
    # Row 0 (visible=135, complete < 33): group 0 -> page 5, 33 ignored, tail -> page 2.
    # Row 1 (visible=130, complete < 32): group 1 -> page 4, 32 ignored, tail -> page 6.
    # Row 2 (invalid request -1 / pos -1): ignored.
    # Row 3 (visible=128, exact multiple of 4): groups 0, 31 -> page 1, no tail page 3.
    assert used.tolist() == [0, 1, 1, 0, 1, 1, 1, 0]

    interpreter_mod = pytest.importorskip("triton.runtime.interpreter")
    interp_mark = interpreter_mod.InterpretedFunction(_mark_pages.fn)
    used_triton = torch.zeros_like(used)
    interp_mark[(indices.shape[0],)](
        indices,
        positions,
        lengths,
        requests,
        table,
        used_triton,
        indices.stride(0),
        table.stride(0),
        table.stride(1),
        table.shape[0],
        table.shape[1],
        8,
        PAGE_SIZE=GBSA_PAGE_SIZE,
        COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
        GROUPS=4,
        TILE=4,
    )
    assert torch.equal(used_triton, used)
