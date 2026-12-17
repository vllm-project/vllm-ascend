# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import gqa
from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import merge_attention_segments


def test_tiled_history_merges_mean_corrected_scores(monkeypatch):
    # Two historical tiles and one causal current segment, with different means.
    q = torch.ones(2, 1, 1, 256)
    calls = []

    def read(plane, scales, table, centers, index, start, stop):
        calls.append((index, start, stop))
        return torch.ones(stop - start, 1, 256)

    monkeypatch.setattr(gqa, "read_history", read)
    monkeypatch.setattr(gqa, "merge_history", merge_attention_segments)
    monkeypatch.setattr(gqa, "project_query", lambda q, b: (q, torch.full(q.shape[:-1], 2.0)))
    monkeypatch.setattr(gqa, "restore_output", lambda y, b: y)
    monkeypatch.setattr(
        gqa.torch_npu,
        "npu_fused_infer_attention_score",
        lambda q, k, v, **kw: (torch.ones_like(q), torch.zeros(q.shape[:-1])),
    )
    monkeypatch.setattr(gqa, "current_attention", lambda *args: (torch.zeros_like(q), torch.zeros(q.shape[:-1])))
    books = SimpleNamespace(key=SimpleNamespace(centers=None), value=SimpleNamespace(centers=None))
    result, lse = gqa.tiled_fia_prefill(q, None, None, 5, (None,) * 3, None, books, 3, 0.5)
    assert calls == [(0, 0, 3), (1, 0, 3), (0, 3, 5), (1, 3, 5)]
    weights = torch.tensor([1.0, 1.0, 0.0])
    torch.testing.assert_close(result, weights.softmax(0)[:2].sum().expand_as(result))
    torch.testing.assert_close(lse, weights.logsumexp(0).expand_as(lse))


def test_empty_history_merge():
    out = torch.randn(2, 1, 1, 8)
    empty = torch.full(out.shape[:-1], -torch.inf)
    actual, lse = merge_attention_segments(torch.zeros_like(out), empty, out, torch.zeros_like(empty))
    torch.testing.assert_close(actual, out)
    assert (lse == 0).all()
