# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for GLM-5.3 MX indexer cache views, prefill chunks and decode replay."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import glm53_mx_indexer as mx

pytestmark = pytest.mark.cpu_test


def _plans(*, decode):
    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=not decode))
    return mx.MXPlans(config, max_reqs=2)


def test_store_preserves_four_scale_bytes_and_shared_page_stride():
    # Each physical page holds 128 keys followed by their four-byte scales.
    slab = torch.empty((2, 128 * (128 + 4)), dtype=torch.uint8)
    keys = slab[:, : 128 * 128].view(2, 128, 1, 128).view(mx.FP8)
    scales = slab[:, 128 * 128 :].view(2, 128, 1, 2, 2).view(mx.MX)
    bits = torch.tensor([[0, 1, 127, 254], [128, 129, 130, 131]], dtype=torch.uint8)
    slots = torch.tensor([2, 129])
    k = torch.empty((2, 128), dtype=mx.FP8)
    with patch.object(mx, "store_indexer_key_scale") as store:
        mx.store_mx((keys, scales), k, bits.view(mx.MX).view(2, 2, 2), slots)
        with pytest.raises(RuntimeError):
            mx.store_mx((keys, scales), k, torch.ones(2, 1), slots)
    store.assert_called_once()
    (_, packed, indices, dst_key, dst_scale), strides = store.call_args
    assert torch.equal(indices, slots)
    assert packed.dtype == dst_scale.dtype == torch.int32
    assert torch.equal(packed.view(torch.uint8), bits)
    assert dst_key.data_ptr() == keys.data_ptr() and dst_scale.data_ptr() == scales.data_ptr()
    assert strides["key_block_stride"] == slab.stride(0)
    assert strides["scale_block_stride"] == slab.stride(0) // 4


def test_prefill_chunk_preserves_causal_context_and_padding(monkeypatch):
    cu = torch.tensor([0, 4097], dtype=torch.int32)
    pages = torch.arange(39, -1, -1, dtype=torch.int32).unsqueeze(0)
    meta = SimpleNamespace(
        query_start_loc=cu, actual_seq_lengths_key=torch.tensor([5000]), block_table=pages, num_actual_tokens=4097
    )
    common = SimpleNamespace(query_start_loc_cpu=cu, num_input_tokens=4098)
    plan = _plans(decode=False).build("prefill", common, meta, short_prefill=False)
    query = torch.empty((4098, 32, 128), dtype=mx.FP8)
    sq = torch.empty((4098, 32, 2, 2), dtype=mx.MX)
    cache = torch.empty((40, 128, 1, 128), dtype=mx.FP8), torch.empty((40, 128, 1, 2, 2), dtype=mx.MX)
    calls = []

    def select(q, key, weights, q_scale, k_scale, offsets, used, table, *, topk):
        assert key is cache[0] and k_scale is cache[1] and torch.equal(table, pages)
        assert len(q) == len(weights) == len(q_scale) == offsets[-1].item()
        calls.append((offsets.tolist(), used.item()))
        return torch.tensor(len(calls), dtype=torch.int32).expand(len(q), 1, topk), None

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(quant_lightning_indexer=select))
    out = mx.select_mx(plan, query, sq, torch.empty((4098, 32)), cache)
    # The first chunk must not see the final query's key.
    assert calls == [([0, 4096], 4999), ([0, 1], 5000)]
    assert out.shape == (4098, 1, 2048)
    assert out[:4096, 0, 0].eq(1).all() and out[4096].eq(2).all() and out[4097].eq(-1).all()


def test_decode_reuses_buffers_per_slot_and_clears_stale_rows():
    plans = _plans(decode=True)

    def build(slot, lengths, pages):
        batch = len(lengths)
        meta = SimpleNamespace(
            query_start_loc=torch.arange(batch + 1),
            actual_seq_lengths_key=torch.tensor(lengths),
            block_table=torch.tensor(pages),
        )
        return plans.build(slot, SimpleNamespace(num_input_tokens=batch), meta, short_prefill=False)

    first = build("main", [12, 35], [[4], [7]])
    draft = build("draft", [25], [[3]])
    next_step = build("main", [36], [[7]])
    for name in ("cu", "used", "table"):
        assert getattr(first, name).data_ptr() == getattr(next_step, name).data_ptr() != getattr(draft, name).data_ptr()
    assert first.cu.tolist() == [0, 1, 1]
    assert first.used.tolist() == [36, 0] and first.table.tolist() == [[7], [0]]
    assert draft.used.tolist() == [25] and draft.table.tolist() == [[3]]
    with pytest.raises(RuntimeError, match="width"):
        build("main", [129], [[7, 9]])
