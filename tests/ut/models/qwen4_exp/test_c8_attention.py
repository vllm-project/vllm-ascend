# SPDX-License-Identifier: Apache-2.0
import math
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import override_forward_context

from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation
from vllm_ascend.models.qwen4_exp import c8_attention, lightning_indexer
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan
from vllm_ascend.models.qwen4_exp.quantization import qsa_c8_indexer_cache_views, quantize_qsa_rows


def cpu_gbsa(query, keys, values, indices, counts, block_shape, **kwargs):
    assert query.dtype == keys.dtype == values.dtype == torch.int8
    assert kwargs["quant_mode"] == 7 and kwargs["attention_out_dtype"] == torch.bfloat16
    for key in ("q_dequant_scale", "k_dequant_scale", "v_dequant_scale", "p_quant_scale"):
        assert kwargs[key].dtype == torch.float32
    assert kwargs["p_quant_scale"].tolist() == [127.0]
    output = torch.zeros_like(query, dtype=kwargs["attention_out_dtype"])
    for row in range(query.shape[0]):
        for head in range(query.shape[1]):
            kv_head = head // (query.shape[1] // keys.shape[2])
            seq_len = int(kwargs["seqused_kv"][row])
            logical = [
                group * 4 + offset
                for group in indices[kv_head, row, : int(counts[kv_head, row])].tolist()
                for offset in range(4)
                if group * 4 + offset < seq_len
            ]
            if kwargs.get("residual_block_mode", 0) == 1 and seq_len % 4:
                tail_start = (seq_len // 4) * 4
                logical.extend(t for t in range(tail_start, seq_len) if t not in logical)
            if logical:
                token = torch.tensor(logical)
                page = kwargs["block_table"][row, token // 128].long()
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


@pytest.mark.parametrize(
    "starts,lengths,prefilling,tokens,expected",
    [
        ([0, 512], [10240], [True], 512, 10240),
        ([0, 4096], [4096], [True], 4096, 4096),
        ([0, 511], [4096], [True], 511, None),
        ([0, 512], [10241], [True], 512, None),
        ([0, 512], [4096], [False], 512, None),
        ([0, 512, 516], [4096, 2048], [True, False], 516, None),
        ([0, 512], [4096], [True], 516, None),
    ],
)
def test_c8_prefill_grouped_schedule_bounds(starts, lengths, prefilling, tokens, expected):
    plan = build_qsa_request_plan(torch.tensor(starts), tokens, torch.tensor(prefilling))
    assert c8_attention.c8_prefill_kv_length(plan, tokens, torch.tensor(lengths)) == expected
    assert c8_attention.c8_prefill_kv_length(None, tokens, None) is None


def test_c8_grouped_prefill_uses_request_bounds_and_preserves_sparse_rows(monkeypatch):
    monkeypatch.setattr(c8_attention, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    rows = 512
    query = torch.zeros(rows, 3, 128, dtype=torch.bfloat16)
    cache = torch.zeros(9, 128, 1, 128, dtype=torch.int8)
    seq_lens = torch.tensor([1023], dtype=torch.int32)
    positions = torch.arange(511, 1023, dtype=torch.int32)
    table = torch.tensor([[6, 2, 0, 3, 4, 1, 5, 7, 8]], dtype=torch.int32)
    compact = torch.tensor([[0, 32, 128, -1, -1, -1]], dtype=torch.int32).expand(rows, -1).clone()
    captured = []

    def metadata(indices, counts, *args, **kwargs):
        assert kwargs["quant_mode"] == 7 and kwargs["mask_mode"] == 1
        assert kwargs["max_seqlen_q"] == rows and kwargs["max_seqlen_kv"] == 1024
        assert kwargs["cu_seqlens_q"].tolist() == [0, rows]
        assert kwargs["seqused_kv"] is seq_lens
        captured.append((indices, counts))
        return torch.empty(0)

    def attention(q, k, v, indices, counts, *args, **kwargs):
        assert kwargs["block_table"].tolist() == [[6, 2, 0, 3, 4, 1, 5, 7]]
        assert kwargs["cu_seqlens_q"].tolist() == [0, rows] and kwargs["seqused_kv"] is seq_lens
        assert captured == [(indices, counts)]
        assert indices[0, 0, :2].tolist() == [0, 32] and counts[0, 0] == 2
        assert indices[0, -1, :3].tolist() == [0, 32, 128] and counts[0, -1] == 3
        return torch.ones_like(q, dtype=torch.bfloat16), torch.empty(0)

    monkeypatch.setattr(c8_attention, "generic_block_sparse_attention_metadata", metadata)
    monkeypatch.setattr(c8_attention, "generic_block_sparse_attention", attention)
    result = c8_attention.qsa_c8_attention(
        query,
        cache,
        cache,
        compact,
        table,
        torch.zeros(rows, dtype=torch.int32),
        positions,
        seq_lens,
        torch.empty_like(query),
        torch.ones(1, 128),
        torch.tensor([127.0]),
        key_scales=torch.ones(9, 1, 128),
        prefill_kv_length=1024,
    )
    torch.testing.assert_close(result, torch.ones_like(result))


@pytest.mark.parametrize("tail", [0, 1, 2, 3])
@pytest.mark.parametrize("row_count", [1, 11, 129])
def test_c8_sparse_attention_matches_dense_quantized_reference(monkeypatch, tail, row_count):
    torch.manual_seed(123 + tail)
    monkeypatch.setattr(c8_attention, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    calls = []

    def metadata(indices, counts, *args, **kwargs):
        assert kwargs["quant_mode"] == 7
        assert kwargs["max_seqlen_kv"] == 3 * 128
        calls.append(counts.shape[1])
        return torch.empty(0)

    monkeypatch.setattr(c8_attention, "generic_block_sparse_attention_metadata", metadata)
    monkeypatch.setattr(c8_attention, "generic_block_sparse_attention", cpu_gbsa)
    cache = torch.empty(6, 2, 128, 2, 128, dtype=torch.int8)
    key_cache, value_cache = cache[:, 0], cache[:, 1]
    v_scale = torch.rand(2, 128) * 0.01 + 0.01
    p_scale = torch.tensor([127.0])
    key_codes, scales = quantize_qsa_rows(torch.randn(6 * 128, 2, 128, dtype=torch.bfloat16))
    key_scales = scales.view(6, 128, 2).transpose(1, 2).contiguous()
    key_cache.copy_(key_codes.view_as(key_cache))
    value_cache.random_(-127, 128)
    query = torch.randn(row_count, 4, 128, dtype=torch.bfloat16)
    # Two requests, nonconsecutive physical pages, cross-page selected groups,
    # holes in top-k, and a partial final group.
    table = torch.tensor([[5, 1, 3], [2, 0, 4]], dtype=torch.int32)
    requests = torch.arange(row_count, dtype=torch.int32) % 2
    positions = torch.full((row_count,), 259 + tail, dtype=torch.int32)
    lengths = torch.tensor([260 + tail, 260 + tail], dtype=torch.int32)
    tail_cols = [260 + i if i < tail else -1 for i in range(3)]
    compact = torch.tensor([[32, -1, 0, 64, *tail_cols]], dtype=torch.int32).expand(row_count, -1).clone()
    # Last row may be an empty causal padding row.
    if row_count > 1:
        positions[-1] = -1
        compact[-1, -3:] = -1
    output = torch.empty_like(query)
    c8_attention.qsa_c8_attention(
        query,
        key_cache,
        value_cache,
        compact,
        table,
        requests,
        positions,
        lengths,
        output,
        v_scale,
        p_scale,
        key_scales=key_scales,
    )
    qcodes, qscales = quantize_qsa_rows(query)
    qdq = qcodes.float() * qscales.unsqueeze(-1)
    expected = torch.zeros_like(query)
    for row in range(row_count):
        if positions[row] < 0:
            continue
        selected = list(range(128, 132)) + list(range(4)) + list(range(256, 260)) + list(range(260, 260 + tail))
        token = torch.tensor(selected)
        page = table[requests[row], token // 128].long()
        key_scale = key_scales.transpose(1, 2)[page, token % 128].unsqueeze(-1)
        keys = (key_cache[page, token % 128].float() * key_scale).repeat_interleave(2, 1)
        values = (value_cache[page, token % 128].float() * v_scale).repeat_interleave(2, 1)
        score = torch.einsum("hd,shd->hs", qdq[row], keys) / math.sqrt(128)
        exponent = (score - score.amax(-1, keepdim=True)).exp()
        expected[row] = torch.einsum("hs,shd->hd", (exponent * 127).round() / 127, values) / exponent.sum(
            -1, keepdim=True
        )
    torch.testing.assert_close(output, expected)
    assert calls == [row_count]


@pytest.mark.parametrize(
    "mode, reuse",
    [(None, False), (CUDAGraphMode.PIECEWISE, False), (CUDAGraphMode.NONE, True), (CUDAGraphMode.FULL, True)],
)
def test_quantized_indexer_metadata_lifetime(monkeypatch, mode, reuse):
    calls = []

    def build_metadata(**kwargs):
        calls.append((kwargs["num_heads_q"], kwargs["seqused_k"].tolist()))
        return torch.empty(0)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", build_metadata, raising=False)
    table = torch.tensor([[7, 9]], dtype=torch.int32)
    positions = torch.tensor([3, 7])
    requests = torch.tensor([0, 0])
    lengths = torch.tensor([8])

    boundaries = torch.tensor([0, 2], dtype=torch.int32)

    def prepare(page_table=table, heads=32):
        return lightning_indexer._prepare_quantized_indexer_metadata(
            page_table, requests, positions, lengths, 512, 4, 256, boundaries, 0, heads
        )

    def new_context():
        if mode is None:
            return override_forward_context(None)
        return override_forward_context(SimpleNamespace(cudagraph_runtime_mode=mode, additional_kwargs={}))

    with new_context():
        first = prepare()
        assert (prepare() is first) == reuse
        assert prepare(heads=64) is not first
        other_table = torch.tensor([[2, 3]], dtype=torch.int32)
        other = prepare(other_table)
        assert other is not first
        torch.testing.assert_close(other[1], other_table.expand(2, -1))
        assert (prepare(other_table) is other) == reuse
    positions.copy_(torch.tensor([0, 3]))
    table.copy_(torch.tensor([[4, 5]]))
    with new_context():
        second = prepare()
        assert (prepare() is second) == reuse
    assert first is not second
    torch.testing.assert_close(second[1], table.expand(2, -1))
    calls_per_input = 1 if reuse else 2
    expected = [(32, [1, 2])] * calls_per_input
    assert calls == expected + [(64, [1, 2])] + expected + [(32, [0, 1])] * calls_per_input


def test_quantized_indexer_metadata_cache_key_handles_hash_collision(monkeypatch):
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_quant_lightning_indexer_v2_metadata",
        lambda **kwargs: torch.empty(0),
        raising=False,
    )
    table_a = torch.tensor([[7, 9], [1, 3]], dtype=torch.int32)
    table_b = torch.tensor([[2, 4], [6, 8]], dtype=torch.int32)
    positions = torch.tensor([3, 7])
    requests = torch.tensor([0, 1])
    lengths = torch.tensor([8, 8])
    boundaries = torch.tensor([0, 1, 2], dtype=torch.int32)

    class _CollidingKey(tuple):
        def __hash__(self):
            return 17

    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, additional_kwargs={})
    with override_forward_context(ctx):
        first = lightning_indexer._prepare_quantized_indexer_metadata(
            table_a, requests, positions, lengths, 512, 4, 256, boundaries, 0, 32
        )
        cache = ctx.additional_kwargs[lightning_indexer._QLI_METADATA_CACHE_KEY]
        only_key, only_val = next(iter(cache.items()))
        cache.clear()
        cache[_CollidingKey(only_key)] = only_val
        # Even if two multi-element tensor keys collide in hash, equality comparison
        # must compare storage signatures instead of raising a multi-element Tensor bool error.
        second_key_probe = _CollidingKey(
            (
                lightning_indexer._tensor_storage_signature(table_b),
                *only_key[1:],
            )
        )
        assert second_key_probe not in cache
        assert _CollidingKey(only_key) in cache
        assert first is only_val


@pytest.mark.parametrize(
    "supported,prefills,width,max_query_len,pcp,rows,expected",
    [
        (True, 0, 4, 4, False, 32, 4),
        (True, 0, 1, 1, False, 32, 1),
        (True, 0, 4, 4, False, 24, 4),
        (True, 1, 4, 0, False, 32, 0),
        (True, 1, 0, 8192, False, 8192, 8192),
        (True, 2, 0, 5120, False, 4096, 4096),
        (True, 1, 0, 8192, True, 8192, 0),
        (True, 0, 0, 0, False, 32, 0),
        (True, 0, 4, 4, False, 33, 0),
        (True, 0, 4, 4, False, 0, 0),
        (False, 0, 4, 4, False, 32, 0),
        (False, 1, 0, 8192, False, 8192, 0),
    ],
)
def test_request_batched_decode_dispatch(monkeypatch, supported, prefills, width, max_query_len, pcp, rows, expected):
    profile = SimpleNamespace(supports=lambda cap: supported)
    monkeypatch.setattr(lightning_indexer, "get_current_hardware_profile", lambda: profile)
    meta = SimpleNamespace(
        num_prefills=prefills,
        decode_query_len=width,
        max_query_len=max_query_len,
        pcp_context=object() if pcp else None,
        num_actual_tokens=max(rows, 32) if rows != 33 else 32,
    )
    assert lightning_indexer.request_batched_decode_width(meta, rows) == expected


def test_c8_decode_qli_preserves_request_tables_and_visibility(monkeypatch):
    width = 4
    lengths = torch.tensor([16384, 16385, 131070, 131071, 0], dtype=torch.int32)
    boundaries = torch.tensor([0, 4, 8, 12, 16, 16, 16], dtype=torch.int32)
    owners = torch.arange(4).repeat_interleave(width)
    positions = lengths[owners] - width + torch.arange(width).repeat(4)
    # Include extra padded request capacity in block_table and query_start_loc.
    table = torch.arange(7 * 1024, dtype=torch.int32).view(7, -1)
    scheduled = {}

    def build(**kw):
        assert (kw["batch_size"], kw["max_seqlen_q"], kw["num_heads_q"]) == (5, 4, 32)
        assert (kw["mask_mode"], kw["cmp_ratio"], kw["quant_mode"]) == (3, 4, 2)
        torch.testing.assert_close(kw["cu_seqlens_q"], boundaries[:6])
        torch.testing.assert_close(kw["cmp_residual_k"], lengths % 4)
        assert kw["seqused_k"].tolist() == (lengths // 4).tolist()
        scheduled.update(kw)
        return torch.empty(0)

    def select(**kw):
        assert kw["block_table"].shape == (5, 1024)
        assert kw["block_table"].data_ptr() == table.data_ptr()
        for name in ("cu_seqlens_q", "seqused_k", "cmp_residual_k"):
            assert kw[name] is scheduled[name]
        assert (kw["mask_mode"], kw["cmp_ratio"], kw["quant_mode"]) == (3, 4, 2)
        restored = kw["seqused_k"] * kw["cmp_ratio"] + kw["cmp_residual_k"]
        qlen = kw["cu_seqlens_q"].diff()
        visible = (restored[owners] - qlen[owners] + torch.arange(16) - boundaries[owners] + 1) // 4
        torch.testing.assert_close(visible, (positions + 1) // 4)
        return torch.full((16, 1, 512), -1, dtype=torch.int32), torch.empty(0)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", build, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2", select, raising=False)
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", lambda *args: None)
    lightning_indexer.qsa_select_paged_tokens_quantized(
        torch.ones(16, 4, 128, dtype=torch.bfloat16),
        torch.zeros(1, 32, 1, 132, dtype=torch.int8),
        table,
        owners,
        positions,
        lengths,
        boundaries,
        2048,
        4,
        decode_width=width,
    )
    assert scheduled

    prepared = torch.tensor([99], dtype=torch.int32)
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_quant_lightning_indexer_v2_metadata",
        lambda **kw: pytest.fail("prepared metadata must bypass per-layer QLI metadata op"),
        raising=False,
    )
    seen_meta = []
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_quant_lightning_indexer_v2",
        lambda **kw: (
            seen_meta.append(kw["metadata"]),
            (torch.full((16, 1, 512), -1, dtype=torch.int32), torch.empty(0)),
        )[1],
        raising=False,
    )
    lightning_indexer.qsa_select_paged_tokens_quantized(
        torch.ones(16, 4, 128, dtype=torch.bfloat16),
        torch.zeros(1, 32, 1, 132, dtype=torch.int8),
        table,
        owners,
        positions,
        lengths,
        boundaries,
        2048,
        4,
        decode_width=width,
        prepared_metadata=prepared,
    )
    assert seen_meta == [prepared]


def test_quantized_indexer_native_abi_and_visibility(monkeypatch):
    query = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8)
    key, scales = qsa_c8_indexer_cache_views(cache)
    key.fill_(2)
    scales.fill_(0.125)
    calls = []

    def metadata(**kw):
        assert kw["quant_mode"] == 2 and kw["mask_mode"] == 0 and kw["cmp_ratio"] == 1
        assert kw["num_heads_q"] == 32
        assert kw["cu_seqlens_q"].tolist() == [0, 1, 2, 3]
        assert kw["seqused_k"].tolist() == [0, 32, 33]
        calls.append(kw)
        return torch.empty(0)

    def operator(**kw):
        assert kw["query"].shape == (3, 32, 128)
        assert kw["query"].dtype == kw["key"].dtype == torch.int8
        for name in ("weights", "query_dequant_scale", "key_dequant_scale"):
            assert kw[name].dtype == torch.float16
        assert not kw["weights"][:, 4:].any()
        assert kw["key"].stride()[1:] == (128, 128, 1)
        assert kw["block_table"].tolist() == [[1, 3], [1, 3], [0, 2]]
        return torch.full((3, 1, 512), -1, dtype=torch.int32), torch.empty(0)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", metadata, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2", operator, raising=False)
    packed = []
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", lambda *args: packed.append(args))
    out = lightning_indexer.qsa_select_paged_tokens_quantized(
        query,
        cache,
        torch.tensor([[1, 3], [0, 2]], dtype=torch.int32),
        torch.tensor([0, 0, 1]),
        torch.tensor([0, 127, 131]),
        torch.tensor([128, 132]),
        torch.tensor([0, 2, 3]),
        2048,
        4,
    )
    assert len(calls) == len(packed) == 1
    assert out.shape == (3, 2051) and (out == -1).all()
    assert packed[0][-1].shape == (3, 515)


def test_c8_full_topk_replaces_last_group_with_residual(monkeypatch):
    monkeypatch.setattr(c8_attention, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    seen = []

    def metadata(indices, counts, *args, **kw):
        assert indices.shape == (1, 1, 512)
        assert counts.tolist() == [[512]]
        assert kw["seqused_kv"].tolist() == [2051]
        assert kw["max_seqlen_kv"] == 17 * 128
        seen.append(True)
        return torch.empty(0)

    monkeypatch.setattr(c8_attention, "generic_block_sparse_attention_metadata", metadata)
    monkeypatch.setattr(c8_attention, "generic_block_sparse_attention", cpu_gbsa)
    key = torch.zeros(17, 128, 1, 128, dtype=torch.int8)
    value = torch.ones_like(key)
    # With residual_block_mode=1, all 512 complete groups (including group 0)
    # and the 3 trailing residual tokens (2048..2050) are preserved.
    query = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
    compact = torch.cat((torch.arange(511, -1, -1), torch.tensor([2048, 2049, 2050]))).int().view(1, -1)
    output = torch.empty_like(query)
    c8_attention.qsa_c8_attention(
        query,
        key,
        value,
        compact,
        torch.arange(17).int().view(1, -1),
        torch.tensor([0]),
        torch.tensor([2050]),
        torch.tensor([2051]),
        output,
        torch.ones(1, 128),
        torch.tensor([127.0]),
        key_scales=torch.ones(17, 1, 128),
    )
    torch.testing.assert_close(output, torch.ones_like(output))
    assert seen == [True]

    prepared = torch.tensor([42], dtype=torch.int32)
    monkeypatch.setattr(
        c8_attention,
        "generic_block_sparse_attention_metadata",
        lambda *a, **k: pytest.fail("prepared metadata must bypass per-layer GBSA metadata op"),
    )
    padded_table = torch.cat((torch.arange(17).int().view(1, -1), torch.zeros((2, 17), dtype=torch.int32)), dim=0)
    output_prepared = torch.empty_like(query)
    c8_attention.qsa_c8_attention(
        query,
        key,
        value,
        compact,
        padded_table,
        torch.tensor([0]),
        torch.tensor([2050]),
        torch.tensor([2051]),
        output_prepared,
        torch.ones(1, 128),
        torch.tensor([127.0]),
        key_scales=torch.ones(17, 1, 128),
        prepared_metadata=prepared,
    )
    torch.testing.assert_close(output_prepared, output)


def test_c8_empty_batch_does_not_invoke_native_attention(monkeypatch):
    monkeypatch.setattr(
        c8_attention, "generic_block_sparse_attention_metadata", lambda *a, **k: pytest.fail("native call")
    )
    cache = torch.zeros(1, 128, 1, 128, dtype=torch.int8)
    output = torch.empty(0, 2, 128, dtype=torch.bfloat16)
    assert (
        c8_attention.qsa_c8_attention(
            output,
            cache,
            cache,
            torch.empty(0, 515, dtype=torch.int32),
            torch.tensor([[0]]),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.tensor([0]),
            output,
            torch.ones(1, 128),
            torch.tensor([127.0]),
            key_scales=torch.ones(1, 1, 128),
        )
        is output
    )


@pytest.mark.parametrize("bad_dtype,bad_width", [(torch.bfloat16, 132), (torch.int8, 131), (torch.int8, 4)])
def test_c8_invalid_storage_is_rejected(bad_dtype, bad_width):
    with pytest.raises(ValueError, match="QSA C8"):
        qsa_c8_indexer_cache_views(torch.empty(1, 128, 1, bad_width, dtype=bad_dtype))


def test_c8_prefill_union_routing_and_metadata_flags(monkeypatch):
    from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa
    from vllm_ascend.models.qwen4_exp.quantization import QSAC8Spec
    from vllm_ascend.models.qwen4_exp.union_layout import UnionPageLayout

    # 1. Verify AscendQSAMetadataBuilder.build toggles qsa_c8_prefill_union by kv_role.
    def make_builder(kv_role: str | None):
        builder = object.__new__(ascend_qsa.AscendQSAMetadataBuilder)
        builder.kv_cache_spec = QSAC8Spec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.int8)
        builder.vllm_config = SimpleNamespace(
            kv_transfer_config=None if kv_role is None else SimpleNamespace(kv_role=kv_role)
        )
        return builder

    monkeypatch.setattr(
        ascend_qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda self, *a, **k: SimpleNamespace(
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            num_actual_tokens=128,
        ),
    )
    common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True]),
        query_start_loc_cpu=torch.tensor([0, 128], dtype=torch.int32),
        num_actual_tokens=128,
        num_reqs=1,
        seq_lens_cpu_upper_bound=torch.tensor([128], dtype=torch.int32),
    )
    prod_meta = make_builder("kv_producer").build(0, common)
    assert prod_meta.qsa_c8_prefill_union is True
    assert prod_meta.qsa_dense_page_layouts == {}
    assert not hasattr(prod_meta, "c8_prefill_kv_length")

    cons_meta = make_builder("kv_consumer").build(0, common)
    assert cons_meta.qsa_c8_prefill_union is False
    assert not hasattr(cons_meta, "qsa_dense_page_layouts")

    # 2. Verify _dispatch_qsa routes C8 prefill union through materialize_prepared_pages + dispatch_qsa_attention,
    #    and falls back to qsa_c8_attention for decode_spans.
    plan = build_qsa_request_plan(torch.tensor([0, 4, 5]), 5, torch.tensor([True, False]))
    union_calls: list[dict] = []
    decode_calls: list[int] = []
    v_scale = torch.ones(1, 128, dtype=torch.float32)

    def fake_prepare_layout(
        num_pages, slots, indices, positions, lengths, requests, table, req_plan, dense_layouts, *, step_layouts=None
    ):
        return UnionPageLayout(
            pages=torch.tensor([0], dtype=torch.int32),
            current_destinations=torch.arange(5, dtype=torch.int32),
            block_table=torch.zeros_like(table),
            request_plan=req_plan,
        )

    def fake_materialize(kv_cache, current_kv, pages, current_destinations, *, v_scale=None):
        union_calls.append({"v_scale": v_scale, "num_pages": int(pages.numel())})
        return torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16), torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)

    def fake_dispatch(q, k, v, indices, table, req, pos, lens, out, req_plan):
        assert req_plan.decode_spans == ()
        out[:4].fill_(1.0)
        return out

    def fake_c8_attn(q, k, v, indices, table, req, pos, lens, out, *args, **kwargs):
        decode_calls.append(q.shape[0])
        out.fill_(2.0)
        return out

    monkeypatch.setattr(ascend_qsa, "prepare_union_layout", fake_prepare_layout)
    monkeypatch.setattr(ascend_qsa, "materialize_prepared_pages", fake_materialize)
    monkeypatch.setattr(ascend_qsa, "dispatch_qsa_attention", fake_dispatch)
    monkeypatch.setattr(ascend_qsa, "qsa_c8_attention", fake_c8_attn)

    impl = object.__new__(ascend_qsa.AscendQSAImpl)
    layer = SimpleNamespace(
        c8_enabled=True,
        fa_v=SimpleNamespace(scale=v_scale),
        c8_p_scale=torch.tensor([127.0]),
        topk_indices_buffer=torch.zeros(5, 515, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
    )
    kv_cache = (
        torch.zeros(2, 128, 1, 128, dtype=torch.int8),
        torch.zeros(2, 128, 1, 128, dtype=torch.int8),
        torch.ones(2, 1, 128, dtype=torch.float32),
    )
    current_kv = (
        torch.zeros(5, 1, 128, dtype=torch.bfloat16),
        torch.zeros(5, 1, 128, dtype=torch.bfloat16),
    )
    meta = SimpleNamespace(
        num_actual_tokens=5,
        slot_mapping=torch.arange(5, dtype=torch.int64),
        block_table=torch.zeros(2, 1, dtype=torch.int32),
        qsa_request_plan=plan,
        qsa_c8_prefill_union=True,
    )
    out = torch.empty(5, 2, 128, dtype=torch.bfloat16)
    result = impl.forward(
        layer=layer,
        query=torch.zeros(5, 2, 128, dtype=torch.bfloat16),
        kv_cache=kv_cache,
        attn_metadata=meta,
        output=out,
        token_to_req=torch.tensor([0, 0, 0, 0, 1], dtype=torch.int32),
        logical_positions=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
        seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        current_kv=current_kv,
    )
    assert len(union_calls) == 1 and union_calls[0]["v_scale"] is v_scale
    assert decode_calls == [1]
    assert (result[:4] == 1.0).all() and (result[4:] == 2.0).all()


def test_c8_attention_request_layout_skips_block_table_flatten(monkeypatch):
    from vllm_ascend.models.qwen4_exp import c8_attention as c8_attn_mod

    gbsa_calls: list[dict] = []

    def fake_prepare(indices, pos, lens, req, table, heads, query_start_loc=None, **kwargs):
        assert query_start_loc is not None
        rows = indices.shape[0]
        return (
            torch.zeros(heads, rows, 512, dtype=torch.int32),
            torch.ones(heads, rows, dtype=torch.int32),
            lens,
            query_start_loc,
            table,
        )

    def fake_gbsa(*args, **kwargs):
        gbsa_calls.append(kwargs)
        q = args[0]
        return torch.ones(q.shape, dtype=torch.bfloat16), None

    monkeypatch.setattr(c8_attn_mod, "prepare_qsa_gbsa_inputs", fake_prepare)
    monkeypatch.setattr(
        c8_attn_mod,
        "quantize_qsa_query",
        lambda q: (torch.zeros(q.shape, dtype=torch.int8), torch.ones(q.shape[:2], dtype=torch.float32)),
    )
    monkeypatch.setattr(c8_attn_mod, "generic_block_sparse_attention", fake_gbsa)

    # 2 requests (1 active with seq_len=16, 1 padded with seq_len=0), 2 tokens each = 4 rows.
    block_table = torch.tensor([[0, 1], [0, 0]], dtype=torch.int32)
    cu_q = torch.tensor([0, 2, 4], dtype=torch.int64)
    out = torch.full((4, 2, 128), -1.0, dtype=torch.bfloat16)
    res = c8_attn_mod.qsa_c8_attention(
        query=torch.zeros(4, 2, 128, dtype=torch.bfloat16),
        key_cache=torch.zeros(2, 128, 1, 128, dtype=torch.int8),
        value_cache=torch.zeros(2, 128, 1, 128, dtype=torch.int8),
        compact_indices=torch.zeros(4, 515, dtype=torch.int32),
        block_table=block_table,
        token_to_req=torch.tensor([0, 0, -1, -1], dtype=torch.int32),
        logical_positions=torch.tensor([14, 15, -1, -1], dtype=torch.int32),
        seq_lens=torch.tensor([16, 0], dtype=torch.int32),
        output=out,
        v_scale=torch.ones(1, 128, dtype=torch.float32),
        p_scale=torch.tensor([127.0], dtype=torch.float32),
        key_scales=torch.ones(2, 1, 128, dtype=torch.float32),
        prepared_metadata=torch.zeros(4, dtype=torch.int32),
        query_start_loc=cu_q,
        max_query_len=2,
    )
    assert len(gbsa_calls) == 1
    assert gbsa_calls[0]["block_table"].shape == (2, 2)
    assert gbsa_calls[0]["cu_seqlens_q"] is cu_q
    assert gbsa_calls[0]["seqused_q"].tolist() == [2, 0]
    assert (res[:2] == 1.0).all()
    assert (res[2:] == 0.0).all()


def test_c8_union_superset_uses_active_pages_on_padded_block_table(monkeypatch):
    from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa
    from vllm_ascend.models.qwen4_exp import union_layout as ul_mod
    from vllm_ascend.models.qwen4_exp.quantization import QSAC8Spec
    from vllm_ascend.ops.triton.qwen4_exp.union_cache import uses_request_superset_pages

    # Padded block_table: 5 reqs x 1120 cols (= 5600 > 4096), actual seq_lens ~26K (~204 pages each, total 1020 <= 4096).
    lengths_cpu = torch.tensor([26000, 26000, 26000, 26000, 26000], dtype=torch.int32)
    active_cols, superset_ok = ul_mod.active_superset_page_bounds(lengths_cpu, 5, 1120)
    assert active_cols == 204
    assert superset_ok is True

    # Prefix-cached 128K batch (20 reqs x 1024 logical pages = 20480 <= 32768) still fits superset budget.
    prefix_128k_lengths = torch.tensor([131072] * 20, dtype=torch.int32)
    prefix_cols, prefix_ok = ul_mod.active_superset_page_bounds(prefix_128k_lengths, 20, 1120)
    assert prefix_cols == 1024
    assert prefix_ok is True

    # Over-budget batch (> 32768 logical pages) must not claim superset_ok.
    huge_lengths = torch.tensor([131072] * 33, dtype=torch.int32)
    huge_cols, huge_ok = ul_mod.active_superset_page_bounds(huge_lengths, 33, 1120)
    assert huge_cols == 1024
    assert huge_ok is False

    # With superset_page_budget_ok=True, large query uses superset even when padded table > 4096; tiny query stays sparse.
    padded_table = torch.zeros(5, 1120, dtype=torch.int32)
    large_indices = torch.zeros(635, 515, dtype=torch.int32)
    tiny_indices = torch.zeros(8, 515, dtype=torch.int32)
    assert uses_request_superset_pages(large_indices, padded_table, 0) is False
    assert uses_request_superset_pages(large_indices, padded_table, 0, superset_page_budget_ok=True) is True
    assert uses_request_superset_pages(tiny_indices, padded_table, 0, superset_page_budget_ok=True) is False

    # prepare_union_layout caches across layers in step_layouts and forwards active_table_cols.
    calls: list[dict] = []

    def fake_prepare_pages(
        num_pages,
        slots,
        indices,
        positions,
        lengths,
        requests,
        table,
        request_page_limit,
        *,
        active_table_cols=0,
        superset_page_budget_ok=False,
    ):
        calls.append(
            {
                "request_page_limit": request_page_limit,
                "active_table_cols": active_table_cols,
                "superset_page_budget_ok": superset_page_budget_ok,
            }
        )
        return (
            torch.tensor([0], dtype=torch.int64),
            torch.zeros(slots.numel(), dtype=torch.int64),
            torch.zeros(num_pages, dtype=torch.int32),
        )

    monkeypatch.setattr(ul_mod, "prepare_union_pages", fake_prepare_pages)
    plan = build_qsa_request_plan(
        torch.tensor([0, 127, 254, 381, 508, 635], dtype=torch.int32),
        635,
        torch.tensor([True] * 5),
    )
    step_layouts: dict = {}
    slots = torch.arange(635, dtype=torch.int64)
    positions = torch.arange(635, dtype=torch.int32)
    requests = torch.zeros(635, dtype=torch.int32)
    layout1 = ul_mod.prepare_union_layout(
        1024,
        slots,
        large_indices,
        positions,
        lengths_cpu,
        requests,
        padded_table,
        plan,
        None,
        step_layouts=step_layouts,
        active_table_cols=active_cols,
        superset_page_budget_ok=superset_ok,
    )
    layout2 = ul_mod.prepare_union_layout(
        1024,
        slots,
        large_indices,
        positions,
        lengths_cpu,
        requests,
        padded_table,
        plan,
        None,
        step_layouts=step_layouts,
        active_table_cols=active_cols,
        superset_page_budget_ok=superset_ok,
    )
    assert layout1 is layout2
    assert len(calls) == 1
    assert calls[0] == {
        "request_page_limit": 0,
        "active_table_cols": 204,
        "superset_page_budget_ok": True,
    }

    # AscendQSAMetadataBuilder populates qsa_step_union_active_cols and qsa_step_union_superset_ok.
    builder = object.__new__(ascend_qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = QSAC8Spec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.int8)
    builder.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_role="kv_producer"))
    monkeypatch.setattr(
        ascend_qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda self, *a, **k: SimpleNamespace(
            block_table=padded_table,
            num_actual_tokens=635,
        ),
    )
    common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True] * 5),
        query_start_loc_cpu=torch.tensor([0, 127, 254, 381, 508, 635], dtype=torch.int32),
        num_actual_tokens=635,
        num_reqs=5,
        seq_lens_cpu_upper_bound=lengths_cpu,
    )
    meta = builder.build(0, common)
    assert meta.qsa_c8_prefill_union is True
    assert not hasattr(meta, "qsa_dense_page_layouts")
    assert meta.qsa_step_union_layouts == {}
    assert meta.qsa_step_union_active_cols == 204
    assert meta.qsa_step_union_superset_ok is True
