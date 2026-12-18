# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.device_communicators import npu_communicator as comm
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


def test_chunked_gather_requires_nova_tp2_mtp(monkeypatch):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="nova_kv_2bit"),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    monkeypatch.setattr(comm, "get_current_vllm_config_or_none", lambda: config)
    assert comm._use_chunked_nova_gather("tp:0", 2)
    assert not comm._use_chunked_nova_gather("tp:0", 4)
    assert not comm._use_chunked_nova_gather("etp:0", 2)
    config.cache_config.cache_dtype = "bfloat16"
    assert not comm._use_chunked_nova_gather("tp:0", 2)
    config.cache_config.cache_dtype = "nova_kv_2bit"
    config.speculative_config = None
    assert not comm._use_chunked_nova_gather("tp:0", 2)
    monkeypatch.setattr(comm, "get_current_vllm_config_or_none", lambda: None)
    assert not comm._use_chunked_nova_gather("tp:0", 2)


@pytest.mark.parametrize("dim", [0, 1, -1, -2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_chunked_gather_preserves_rank_order(monkeypatch, dim, dtype):
    # A non-contiguous input with a partial final chunk crossing row boundaries.
    x = torch.arange(30, dtype=dtype).view(3, 5, 2).transpose(0, 1)
    peer = -x - 1
    width = 13
    monkeypatch.setattr(comm, "_NOVA_MTP_GATHER_BYTES", width * x.element_size())
    remote = iter(peer.flatten().split(width))

    def gather(self, local, axis):
        assert axis == 0 and local.numel() <= width
        return torch.cat([local, next(remote)])

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_gather", gather)
    group = comm.NPUCommunicator.__new__(comm.NPUCommunicator)
    group.world_size = 2
    group._chunk_nova_gather = True
    actual = group.all_gather(x, dim)
    torch.testing.assert_close(actual, torch.cat([x, peer], dim=dim), atol=0, rtol=0)


@pytest.mark.parametrize(("enabled", "size"), [(False, 33), (True, 32), (True, 0)])
def test_unchanged_gather_delegates_once(monkeypatch, enabled, size):
    monkeypatch.setattr(comm, "_NOVA_MTP_GATHER_BYTES", 128)
    x = torch.ones(1, size, dtype=torch.float32)
    calls = []

    def gather(self, local, axis):
        assert local is x
        calls.append(axis)
        return torch.cat([local, local], dim=axis)

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_gather", gather)
    group = comm.NPUCommunicator.__new__(comm.NPUCommunicator)
    group.world_size = 2
    group._chunk_nova_gather = enabled
    group.all_gather(x, -1)
    assert calls == [-1]
