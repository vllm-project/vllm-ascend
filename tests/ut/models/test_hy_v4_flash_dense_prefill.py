# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

from vllm_ascend.models.hy_v4_flash import attention  # noqa: E402
from vllm_ascend.models.hy_v4_flash import attention_backend as backend  # noqa: E402


def _layer(indexed=True):
    return SimpleNamespace(
        indexer=SimpleNamespace(ratio=4, budget=511) if indexed else None,
        window=5,
        scale=0.5,
        kv_width=4,
        latent_dim=2,
        learnable_sink_param=torch.tensor([-1.0, 1.5]),
        topk_snapshot=None,
        use_cann_prefill=False,
        use_fp8_cache=True,
        fuse_c8_qk=False,
        fuse_c8_prefill_window=False,
        use_eager_prefill_fusions=False,
        batch_verify_attention=False,
    )


def _reference(layer, query, history):
    # Score one row at a time, using only visible keys and a zero-valued sink.
    rows = []
    prefix = len(history) - len(query)
    for end, q in enumerate(query, start=prefix + 1):
        if layer.indexer is None:
            first = max(0, end - layer.window)
        else:
            # The test indexer's scores increase with group position. Keep the
            # most recent complete groups and the visible part of the current one.
            ratio = layer.indexer.ratio
            first = max(0, ((end - 1) // ratio - layer.indexer.budget) * ratio)
        visible = history[first:end].float()
        scores = q.float() @ visible.T * layer.scale
        probs = torch.cat((scores, layer.learnable_sink_param[:, None]), dim=-1).softmax(-1)
        rows.append(probs[:, :-1] @ visible[:, : layer.latent_dim])
    return torch.stack(rows).to(query.dtype)


def _run(layer, n, *, prefix=7, verify=False, reuse_output=False):
    rng = torch.Generator().manual_seed(42)
    query = torch.randn(n, 2, 4, generator=rng).bfloat16()
    history = torch.randn(n + prefix, 4, generator=rng)
    meta = backend.FlashAttentionMetadata(
        query_start_loc=(0, n),
        seq_lens=(len(history),),
        block_table=torch.arange((len(history) + 63) // 64, dtype=torch.int32)[None, :],
        slot_mapping=torch.arange(prefix, prefix + n),
        prefill_reqs=(not verify,),
        precise_decode_reqs=(verify,),
    )
    # Model the page reader's dequantized output, keeping the actual attention and projection.
    layer._gather_attention_rows = Mock(side_effect=lambda cache, table, size, positions: cache[positions])
    layer._attend_decoded = Mock(wraps=attention.AscendHYV4FlashAttention._attend_decoded.__get__(layer))
    cache = history
    if layer.fuse_c8_qk:
        cache = torch.zeros_like(history, dtype=torch.uint8)
        # Stand in for the packed reader and let _attend_decoded compute QK on CPU.
        layer.ops = SimpleNamespace(gather_c8_qk=Mock(side_effect=lambda *args: (None, history[args[-1].clamp_min(0)])))
    wv = torch.eye(2, dtype=query.dtype).repeat(2, 1, 1)
    out = torch.empty(n, 2, 2, dtype=query.dtype)
    result = backend._attend_eager(
        layer, meta, cache, 64, query, query, torch.arange(n), query, wv, out, reuse_output=reuse_output
    )
    torch.testing.assert_close(result, _reference(layer, query, history), atol=1e-3, rtol=1e-2)
    return [call.args[0].shape[0] for call in layer._attend_decoded.call_args_list]


@pytest.mark.parametrize("indexed, n, fallback", [(True, 65, [64, 1]), (False, 129, [128, 1])])
@pytest.mark.parametrize("gemm", [True, False])
def test_dense_prefill_reuses_history(indexed, n, fallback, gemm):
    layer = _layer(indexed)
    if indexed:
        layer.topk_snapshot = torch.full((n, n + 7), -1, dtype=torch.long)
    # Force the NPU-only path on CPU, or exercise the fallback and its tail.
    with patch.object(backend, "_use_dense_prefill_gemm", return_value=gemm):
        chunks = _run(layer, n, reuse_output=gemm)
    assert chunks == ([] if gemm else fallback)
    layer._gather_attention_rows.assert_called_once()
    if indexed:
        positions = torch.arange(n + 7).expand(n, -1)
        expected = positions.masked_fill(positions > torch.arange(7, n + 7)[:, None], -1)
        torch.testing.assert_close(layer.topk_snapshot, expected)


def test_window_prefill_limits_chunk_gather():
    layer = _layer(indexed=False)
    n, prefix = 33, 7
    layer.topk_snapshot = torch.full((n, layer.window), -1, dtype=torch.long)
    with patch.object(backend, "_WINDOW_PREFILL_MAX_GATHER_ELEMENTS", 32 * layer.window * layer.kv_width):
        assert _run(layer, n, prefix=prefix) == [32, 1]
    expected = torch.arange(prefix, prefix + n)[:, None] + torch.arange(1 - layer.window, 1)
    torch.testing.assert_close(layer.topk_snapshot, expected)


def test_dense_prefill_leaves_other_paths_alone():
    layer = _layer()
    with patch.object(backend, "_use_dense_prefill_gemm") as choose:
        assert _run(layer, 16) == [16]
        assert _run(layer, 6, verify=True) == [1] * 6
        layer.use_fp8_cache = False
        assert _run(layer, 33) == [16, 16, 1]
        choose.assert_not_called()
    assert layer._gather_attention_rows.call_count == 3


def test_wide_dense_prefill_limits_chunk_gather():
    layer = _layer()
    layer.indexer.budget = 1024
    # More than 2048 keys still fit this custom indexer's full-recall budget.
    assert _run(layer, 33, prefix=2016) == [16, 16, 1]
    layer._gather_attention_rows.assert_called_once()


@pytest.mark.parametrize(
    "n, seq_len, fused, chunks, reads, first_key",
    [
        (65, 2049, False, [64, 1], [(2049,)], 4),
        (2, 8192, False, [2], [(2, 2048)], 6144),
        (4, 8192, False, [4], [(4, 2048)], 6144),
        (33, 2049, True, [16, 16, 1], [], 4),
    ],
)
def test_sparse_prefill_reads(n, seq_len, fused, chunks, reads, first_key):
    layer = _layer()
    layer.fuse_c8_qk = fused
    layer.incremental_index_pool = False
    layer.topk_snapshot = torch.full((n, 2048), -1, dtype=torch.long)
    # Positive unit queries and increasing keys give a deterministic sparse top-k.
    layer.indexer.encode_queries = lambda *args: (torch.ones(n, 1, 1), torch.ones(n, 1))
    layer._read_index_rows = lambda *args: (torch.arange(seq_len).float()[:, None], torch.arange(seq_len))
    layer.indexer.encode_keys = lambda keys, pos: keys[:: layer.indexer.ratio]
    assert _run(layer, n, prefix=seq_len - n) == chunks
    assert [tuple(call.args[-1].shape) for call in layer._gather_attention_rows.call_args_list] == reads
    last = layer.topk_snapshot[-1]
    torch.testing.assert_close(last[last >= 0], torch.arange(first_key, seq_len))


def test_sparse_prefill_limits():
    layer = _layer()
    layer.kv_width = 576
    plan = backend._sparse_prefill_plan
    assert plan(layer, 64, 8192, use_c8_indexer=False) == (True, 64)
    assert plan(layer, 64, 8193, use_c8_indexer=False) == (False, 64)
    assert plan(layer, 64, 8192, use_c8_indexer=True) == (True, 16)
    # Twice as many candidates must halve the chunk even with a shared history.
    layer.indexer.budget = 1023
    assert plan(layer, 64, 8192, use_c8_indexer=False) == (True, 32)
    assert plan(layer, 64, 8193, use_c8_indexer=False) == (False, 32)


def test_dense_prefill_gemm_limits():
    layer = _layer()
    query = SimpleNamespace(device=torch.device("meta"), dtype=torch.bfloat16, shape=(1024, 8, 4))
    kv = torch.empty(2049, 4, device="meta")
    assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1])
    query.device = SimpleNamespace(type="npu")
    assert backend._use_dense_prefill_gemm(layer, query, kv[:-1])
    assert not backend._use_dense_prefill_gemm(layer, query, kv)
    layer.indexer = None
    layer.topk_snapshot = torch.empty(1024, 5, device="meta")
    assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1])
