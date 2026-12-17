# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.ops import nova_kv as ops
from vllm_ascend.ops.nova_kv import _select_history_rows, bounded_fia_prefill, merge_attention_segments
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import planar_cache_views
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import NovaKVCodec


def test_cache_interface_preserves_codec_packets_and_padding_slots(monkeypatch):
    identity = torch.eye(8)[None]
    codec = NovaKVCodec(
        torch.zeros(1, 8),
        identity,
        identity,
        identity,
        torch.randn(1, 2, 256, 4).half(),
        torch.randn(1, 2, 256, 4).half(),
    )
    key, value = torch.randn(257, 1, 8), torch.randn(257, 1, 8)
    expected = codec.encode(key, value, chunk_size=257)
    slots = torch.arange(257, dtype=torch.int32)
    slots[-1] = -1
    chunks = []
    encode_groups = codec._encode_groups

    def record_chunks(rows, books, norms):
        chunks.append(len(rows))
        return encode_groups(rows, books, norms)

    monkeypatch.setattr(codec, "_encode_groups", record_chunks)
    calls = []
    monkeypatch.setattr(ops, "write_planar_packets", lambda *args: calls.append(args))
    ops.encode_and_store_kv(key, value, codec, (), slots)
    assert len(calls) == 1
    assert calls[0][1].dtype == torch.int64
    assert calls[0][1].tolist() == slots.tolist()
    assert chunks == [256, 256, 1, 1]
    for actual, reference in zip(calls[0][2:], expected):
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("old_length", [0, 15])
def test_prefill_dispatch_uses_only_compressed_history(monkeypatch, old_length):
    query, key, value = torch.randn(3, 1, 2, 256), torch.randn(3, 1, 256), torch.randn(3, 1, 256)
    expected = torch.randn_like(query)
    calls = []
    if old_length == 0:

        def fia(q, k, v, **kwargs):
            calls.append(kwargs)
            assert q.shape == (1, 2, 3, 256)
            assert k.shape == v.shape == (1, 1, 3, 256)
            return expected.permute(1, 2, 0, 3).reshape(1, 2, 3, 256), None

        monkeypatch.setattr(ops.torch_npu, "npu_fused_infer_attention_score", fia, raising=False)
    else:
        monkeypatch.setattr(ops, "planar_history_reader", lambda *args: "history")

        def bounded(*args, **kwargs):
            calls.append((args, kwargs))
            assert args[3:] == (15, "history")
            return expected, None

        monkeypatch.setattr(ops, "bounded_fia_prefill", bounded)
    output, _ = ops.nova_kv_prefill_attention(
        query,
        None,
        (None, None, None),
        None,
        1 / 16,
        key=key,
        value=value,
        old_length=old_length,
        kv_tile=128,
    )
    torch.testing.assert_close(output, expected)
    assert len(calls) == 1
    if old_length == 0:
        assert calls[0]["sparse_mode"] == 3
        assert calls[0]["atten_mask"] is ops.get_causal_mask(query.device)


def test_shuffled_page_gather_with_padding_and_offset():
    raw = torch.full((3, 128 * 134 + 64), 251, dtype=torch.uint8)
    cache = raw[:, 32:-32].view(3, 1, 128, 134)
    views = planar_cache_views(cache)
    for page in range(3):
        for i, view in enumerate(views):
            view[page].fill_(page * 10 + i)
    gathered = _select_history_rows(views, torch.tensor([2, 0, 1]), 126, 259)
    for i, rows in enumerate(gathered):
        assert rows[:, 0, 0].tolist() == [20 + i] * 2 + [i] * 128 + [10 + i] * 3
    assert (raw[:, :32] == 251).all() and (raw[:, -32:] == 251).all()


def test_empty_history_merge_and_chunk_limit():
    out = torch.randn(2, 1, 1, 8)
    empty = torch.full(out.shape[:-1], -torch.inf)
    actual, lse = merge_attention_segments(torch.zeros_like(out), empty, out, torch.zeros_like(empty))
    torch.testing.assert_close(actual, out)
    assert (lse == 0).all()
    q = out[:1].expand(8193, -1, -1, -1)
    with pytest.raises(ValueError, match="chunk"):
        bounded_fia_prefill(q, q[:, 0], q[:, 0], 0, None)
