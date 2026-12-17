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

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES  # noqa: E402
from vllm_ascend.models.hy_v4_flash import attention  # noqa: E402
from vllm_ascend.models.hy_v4_flash import attention_backend as backend  # noqa: E402
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import dequantize_c8_rows  # noqa: E402

# Keep the reference workload independent of the backend's tuning constants.
_GROUP_SIZE = 4
_RECALL_KEYS = 2048  # Includes the query's own group.
_FIRST_SPARSE_LENGTH = _RECALL_KEYS + 1
_HISTORY_LIMIT = 8192  # Rows in the shared history at the standard HY4 KV width.
_PREFIX = 7


def _layer(indexed=True):
    return SimpleNamespace(
        indexer=SimpleNamespace(ratio=_GROUP_SIZE, budget=_RECALL_KEYS // _GROUP_SIZE - 1) if indexed else None,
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


def _reference(layer, query, history, expected_candidates):
    # Score one row at a time, using only visible keys and a zero-valued sink.
    rows = []
    prefix = len(history) - len(query)
    for i, q in enumerate(query):
        end = prefix + i + 1
        if expected_candidates is not None:
            ids = expected_candidates[i]
            visible = history[ids[ids >= 0]].float()
        elif layer.indexer is None:
            visible = history[max(0, end - layer.window) : end].float()
        else:
            # Full recall or monotonically increasing group scores.
            ratio = layer.indexer.ratio
            first = max(0, ((end - 1) // ratio - layer.indexer.budget) * ratio)
            visible = history[first:end].float()
        scores = q.float() @ visible.T * layer.scale
        probs = torch.cat((scores, layer.learnable_sink_param[:, None]), dim=-1).softmax(-1)
        rows.append(probs[:, :-1] @ visible[:, : layer.latent_dim])
    return torch.stack(rows).to(query.dtype)


def _run(layer, n, *, prefix=_PREFIX, verify=False, reuse_output=False, expected_candidates=None):
    rng = torch.Generator().manual_seed(42)
    heads = layer.learnable_sink_param.numel()
    block_size = 64
    query = torch.randn(n, heads, layer.kv_width, generator=rng).bfloat16()
    history = torch.randn(n + prefix, layer.kv_width, generator=rng)
    num_blocks = (len(history) + block_size - 1) // block_size
    meta = backend.FlashAttentionMetadata(
        query_start_loc=(0, n),
        seq_lens=(len(history),),
        block_table=torch.arange(num_blocks, dtype=torch.int32)[None, :],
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
    wv = torch.eye(layer.latent_dim, dtype=query.dtype).repeat(heads, 1, 1)
    out = torch.empty(n, heads, layer.latent_dim, dtype=query.dtype)
    result = backend._attend_eager(
        layer, meta, cache, block_size, query, query, torch.arange(n), query, wv, out, reuse_output=reuse_output
    )
    if expected_candidates is not None:
        torch.testing.assert_close(layer.topk_snapshot, expected_candidates)
    torch.testing.assert_close(result, _reference(layer, query, history, expected_candidates), atol=1e-3, rtol=1e-2)
    return [len(call.args[0]) for call in layer._attend_decoded.call_args_list]


@pytest.mark.parametrize("indexed, chunk", [(True, 64), (False, 128)])
@pytest.mark.parametrize("gemm", [True, False])
def test_dense_prefill_reuses_history(indexed, chunk, gemm):
    layer = _layer(indexed)
    n = chunk + 1
    seq_len = _PREFIX + n
    if indexed:
        layer.topk_snapshot = torch.full((n, seq_len), -1, dtype=torch.long)
    # Force the NPU-only path on CPU, or exercise the fallback and its tail.
    with patch.object(backend, "_use_dense_prefill_gemm", return_value=gemm):
        chunks = _run(layer, n, reuse_output=gemm)
    assert chunks == ([] if gemm else [chunk, 1])
    layer._gather_attention_rows.assert_called_once()
    if indexed:
        positions = torch.arange(seq_len).expand(n, -1)
        expected = positions.masked_fill(positions > torch.arange(_PREFIX, seq_len)[:, None], -1)
        torch.testing.assert_close(layer.topk_snapshot, expected)


def _c8_kv_width():
    packed_row = torch.zeros(1, C8_ROW_BYTES, dtype=torch.uint8)
    return dequantize_c8_rows(packed_row).shape[-1]


def test_window_prefill_chunk_tail_snapshot():
    layer = _layer(indexed=False)
    layer.window = _PREFIX + 1
    layer.kv_width = _c8_kv_width()
    chunk = 128
    n = chunk + 1
    layer.topk_snapshot = torch.full((n, layer.window), -1, dtype=torch.long)
    assert _run(layer, n) == [chunk, 1]
    expected = torch.arange(_PREFIX, _PREFIX + n)[:, None] + torch.arange(1 - layer.window, 1)
    torch.testing.assert_close(layer.topk_snapshot, expected)


def test_window_prefill_chunk_uses_layer_dimensions():
    layer = _layer(indexed=False)
    layer.kv_width = _c8_kv_width()
    layer.window = 1024
    assert backend._dense_prefill_chunk(layer, layer.window) == 64
    assert backend._dense_prefill_chunk(layer, layer.window // 2) == 128

    # Use a nonstandard shape to catch assumptions about the model dimensions.
    layer.kv_width = 768
    layer.window = 384
    seq_len = 2 * layer.window
    assert backend._dense_prefill_chunk(layer, seq_len) == 128

    layer.window *= 2
    assert backend._dense_prefill_chunk(layer, seq_len) == 64
    # A short history still gathers only the available keys.
    assert backend._dense_prefill_chunk(layer, seq_len // 2) == 128

    layer.kv_width *= 2
    assert backend._dense_prefill_chunk(layer, seq_len) == 32


def test_dense_prefill_leaves_other_paths_alone():
    layer = _layer()
    verify_queries = 6
    fallback = [16, 16, 1]
    with patch.object(backend, "_use_dense_prefill_gemm") as choose:
        assert _run(layer, 16) == [16]
        assert _run(layer, verify_queries, verify=True) == [1] * verify_queries
        layer.use_fp8_cache = False
        assert _run(layer, sum(fallback)) == fallback
        choose.assert_not_called()
    assert layer._gather_attention_rows.call_count == len(fallback)


def test_wide_dense_prefill_limits_chunk_gather():
    layer = _layer()
    # The custom indexer recalls the whole history even past the normal limit.
    layer.indexer.budget += 1
    fallback = [16, 16, 1]
    n = sum(fallback)
    assert _run(layer, n, prefix=_FIRST_SPARSE_LENGTH - n) == fallback
    layer._gather_attention_rows.assert_called_once()


def _monotonic_sparse_layer(seq_len, n, recall_keys):
    layer = _layer()
    layer.incremental_index_pool = False
    layer.indexer.budget = recall_keys // layer.indexer.ratio - 1
    layer.topk_snapshot = torch.full((n, recall_keys), -1, dtype=torch.long)
    # Positive unit queries and increasing keys give a deterministic sparse top-k.
    layer.indexer.encode_queries = lambda *args: (torch.ones(n, 1, 1), torch.ones(n, 1))
    layer._read_index_rows = lambda *args: (torch.arange(seq_len).float()[:, None], torch.arange(seq_len))
    layer.indexer.encode_keys = lambda keys, pos: keys[:: layer.indexer.ratio]
    return layer


@pytest.mark.parametrize(
    "seq_len, fused, chunks, reads, first_key",
    [
        (_FIRST_SPARSE_LENGTH, False, [64, 1], [(_FIRST_SPARSE_LENGTH,)], _GROUP_SIZE),
        (_HISTORY_LIMIT, False, [2], [(2, _RECALL_KEYS)], _HISTORY_LIMIT - _RECALL_KEYS),
        (_HISTORY_LIMIT, False, [4], [(4, _RECALL_KEYS)], _HISTORY_LIMIT - _RECALL_KEYS),
        (_FIRST_SPARSE_LENGTH, True, [16, 16, 1], [], _GROUP_SIZE),
    ],
)
def test_sparse_prefill_reads(seq_len, fused, chunks, reads, first_key):
    n = sum(chunks)
    layer = _monotonic_sparse_layer(seq_len, n, _RECALL_KEYS)
    layer.fuse_c8_qk = fused
    assert _run(layer, n, prefix=seq_len - n) == chunks
    assert [tuple(call.args[-1].shape) for call in layer._gather_attention_rows.call_args_list] == reads
    last = layer.topk_snapshot[-1]
    torch.testing.assert_close(last[last >= 0], torch.arange(first_key, seq_len))


@pytest.mark.parametrize(
    "seq_len, recall_keys, chunks, shared",
    [
        (_HISTORY_LIMIT + 1, _RECALL_KEYS, [16, 1], False),
        (2 * _RECALL_KEYS + 1, 2 * _RECALL_KEYS, [32, 1], True),
        (8 * _RECALL_KEYS + 1, 8 * _RECALL_KEYS, [8, 1], False),
    ],
)
def test_sparse_prefill_applies_chunk_limits_in_loop(seq_len, recall_keys, chunks, shared):
    n = sum(chunks)
    layer = _monotonic_sparse_layer(seq_len, n, recall_keys)
    # Keep the standard one-to-one C8 row budget with the tiny CPU test tensors.
    with patch.object(backend, "_prefill_kv_row_limit", side_effect=lambda layer, rows: rows):
        assert _run(layer, n, prefix=seq_len - n) == chunks
    reads = [(seq_len,)] if shared else [(size, recall_keys) for size in chunks]
    assert [tuple(call.args[-1].shape) for call in layer._gather_attention_rows.call_args_list] == reads


@pytest.mark.parametrize("prefix, read_shape", [(8, (10,)), (10, (2, 6))])
def test_sparse_prefill_selects_noncontiguous_groups_per_query(prefix, read_shape):
    layer = _layer()
    layer.incremental_index_pool = False
    layer.indexer.ratio = 2
    layer.indexer.budget = 2
    # The two queries select groups (0, 2) and (1, 3). The current group
    # would win both rankings if the causal mask were missing.
    queries = torch.eye(2).unsqueeze(1)
    groups = torch.zeros(prefix // layer.indexer.ratio + 1, 2)
    groups[:4] = torch.tensor([[5.0, 1.0], [0.0, 6.0], [8.0, 2.0], [1.0, 7.0]])
    groups[-1] = 10
    keys = groups.repeat_interleave(layer.indexer.ratio, dim=0)
    layer.indexer.encode_queries = lambda *args: (queries, torch.ones(2, 1))
    layer._read_index_rows = lambda *args: (keys, torch.arange(len(keys)))
    layer.indexer.encode_keys = lambda keys, pos: keys[:: layer.indexer.ratio]
    expected = torch.tensor([[0, 1, 4, 5, prefix, -1], [2, 3, 6, 7, prefix, prefix + 1]])
    layer.topk_snapshot = torch.full_like(expected, -1)
    assert _run(layer, len(queries), prefix=prefix, expected_candidates=expected) == [2]
    layer._gather_attention_rows.assert_called_once()
    assert tuple(layer._gather_attention_rows.call_args.args[-1].shape) == read_shape


def test_sparse_prefill_limits():
    layer = _layer()
    layer.kv_width = _c8_kv_width()
    chunk = 64
    plan = backend._sparse_prefill_plan
    assert plan(layer, chunk, _HISTORY_LIMIT, use_c8_indexer=False) == (True, chunk)
    assert plan(layer, chunk, _HISTORY_LIMIT + 1, use_c8_indexer=False) == (False, 16)
    assert plan(layer, chunk, _HISTORY_LIMIT, use_c8_indexer=True) == (True, 16)
    # Wider KV rows consume both the history budget and the gather budget.
    with patch.object(layer, "kv_width", 2 * layer.kv_width):
        assert plan(layer, chunk, _HISTORY_LIMIT // 2, use_c8_indexer=False) == (True, chunk // 2)
        assert plan(layer, chunk, _HISTORY_LIMIT // 2 + 1, use_c8_indexer=False) == (False, 16)
    # Twice as many candidates must halve the chunk even with a shared history.
    layer.indexer.budget = 2 * (layer.indexer.budget + 1) - 1
    assert plan(layer, chunk, _HISTORY_LIMIT, use_c8_indexer=False) == (True, chunk // 2)
    assert plan(layer, chunk, _HISTORY_LIMIT + 1, use_c8_indexer=False) == (False, 16)
    # The direct-read cap must still shrink for very wide candidate sets.
    wide_keys = 8 * _RECALL_KEYS
    layer.indexer.budget = wide_keys // layer.indexer.ratio - 1
    assert plan(layer, chunk, wide_keys + 1, use_c8_indexer=False) == (False, 8)


@pytest.mark.parametrize(
    "num_queries, local_heads, max_keys",
    [(1024, 4, 4096), (1024, 8, 2048), (1024, 16, 1024), (256, 8, 8192), (4096, 1, 4096)],
)
def test_dense_prefill_gemm_limits(num_queries, local_heads, max_keys):
    layer = _layer()
    # Each shape fits exactly, including the long single-head query. One more key must fall back.
    query_shape = (num_queries, local_heads, layer.kv_width)
    query = SimpleNamespace(device=torch.device("meta"), dtype=torch.bfloat16, shape=query_shape)
    kv = torch.empty(max_keys + 1, layer.kv_width, device="meta")
    assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1])
    query.device = SimpleNamespace(type="npu")
    assert backend._use_dense_prefill_gemm(layer, query, kv[:-1])
    assert not backend._use_dense_prefill_gemm(layer, query, kv)
    assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1].unsqueeze(0))
    assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1, :-1])
    padded_kv = torch.empty(max_keys, layer.kv_width + 1, device="meta")
    assert backend._use_dense_prefill_gemm(layer, query, padded_kv)
    for query_width in (layer.kv_width - 1, layer.kv_width + 1):
        with patch.object(query, "shape", (num_queries, local_heads, query_width)):
            assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1])
    with patch.object(query, "shape", (num_queries, local_heads)):
        assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1])
    layer.indexer = None
    layer.topk_snapshot = torch.empty(num_queries, layer.window, device="meta")
    assert not backend._use_dense_prefill_gemm(layer, query, kv[:-1])
