# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for GLM-5.3 MX indexer cache views, prefill chunks and decode replay."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
from vllm_ascend.models.glm5 import mx_cache as mx
from vllm_ascend.models.glm5 import qli_prolog
from vllm_ascend.models.glm5.indexer import Glm53HiSparseMXIndexerBackend, Glm53MXIndexerBackend

pytestmark = pytest.mark.cpu_test


def _plans(*, decode):
    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=not decode))
    return mx.MXPlans(config, max_reqs=2)


def test_store_preserves_four_scale_bytes_and_shared_page_stride():
    # Each physical page holds 128 keys followed by their four-byte scales.
    slab = torch.empty((2, 128 * (128 + 4)), dtype=torch.uint8)
    keys = slab[:, : 128 * 128].view(2, 128, 1, 128).view(mx.FP8)
    scales = slab[:, 128 * 128 :].view(2, 128, 1, 4).view(mx.MX)
    bits = torch.tensor([[0, 1, 127, 254], [128, 129, 130, 131]], dtype=torch.uint8)
    slots = torch.tensor([2, 129])
    k = torch.empty((2, 128), dtype=mx.FP8)
    with patch.object(mx, "store_indexer_key_scale") as store:
        mx.store_mx((keys, scales), k, bits.view(mx.MX).view(2, 2, 2), slots)
        with pytest.raises(RuntimeError):
            mx.store_mx((keys, scales), k, torch.ones(2, 1), slots)
        with pytest.raises(RuntimeError, match="non-overlapping"):
            mx.store_mx((keys[:1].expand_as(keys), scales), k, bits.view(mx.MX), slots)
    store.assert_called_once()
    (_, packed, indices, dst_key, dst_scale), strides = store.call_args
    assert torch.equal(indices, slots)
    assert packed.dtype == dst_scale.dtype == torch.int32
    assert torch.equal(packed.view(torch.uint8), bits)
    assert dst_key.data_ptr() == keys.data_ptr() and dst_scale.data_ptr() == scales.data_ptr()
    assert strides["key_block_stride"] == slab.stride(0)
    assert strides["scale_block_stride"] == slab.stride(0) // 4


@pytest.mark.parametrize("supports_bound", [True, False])
def test_prefill_chunk_preserves_causal_context_and_padding(monkeypatch, supports_bound):
    cu = torch.tensor([0, 4097], dtype=torch.int32)
    pages = torch.arange(39, -1, -1, dtype=torch.int32).unsqueeze(0)
    meta = SimpleNamespace(
        query_start_loc=cu, actual_seq_lengths_key=torch.tensor([5000]), block_table=pages, num_actual_tokens=4097
    )
    common = SimpleNamespace(query_start_loc_cpu=cu, num_input_tokens=4098)
    query = torch.empty((4098, 32, 128), dtype=mx.FP8)
    sq = torch.empty((4098, 32, 2, 2), dtype=mx.MX)
    cache = torch.empty((40, 128, 1, 128), dtype=mx.FP8), torch.empty((40, 128, 1, 4), dtype=mx.MX)
    calls = []

    def select(q, key, weights, q_scale, k_scale, offsets, used, table, *, topk, max_kv_len=None):
        assert key is cache[0] and torch.equal(table, pages)
        assert max_kv_len == (5008 if supports_bound else None)
        assert k_scale.shape == (40, 128, 1, 2, 2) and k_scale.data_ptr() == cache[1].data_ptr()
        assert len(q) == len(weights) == len(q_scale) == offsets[-1].item()
        calls.append((offsets.tolist(), used.item()))
        return torch.tensor(len(calls), dtype=torch.int32).expand(len(q), 1, topk), None

    def legacy(*args, topk):
        return select(*args, topk=topk)

    kernel = select if supports_bound else legacy
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(quant_lightning_indexer=kernel))
    # The CPU bound includes the cached prefix and can exceed the exact device length.
    common.seq_lens_cpu_upper_bound = torch.tensor([5008])
    plan = _plans(decode=False).build("prefill", common, meta, pcp_prefill=True, short_kv=mx.supports_max_kv_len())
    assert plan.pcp_prefill
    out = mx.select_mx(plan, query, sq, torch.empty((4098, 32)), cache)
    # The first chunk must not see the final query's key.
    assert calls == [([0, 4096], 4999), ([0, 1], 5000)]
    assert out.shape == (4098, 1, 2048)
    assert out[:4096, 0, 0].eq(1).all() and out[4096].eq(2).all() and out[4097].eq(-1).all()


def test_short_kv_uses_only_valid_host_bounds_for_live_pcp_segments():
    offsets = torch.tensor([0, 3, 5], dtype=torch.int32)
    assert mx._short_kv_bound(torch.tensor([4096, 65536, 99999]), offsets, 512) == 65536
    for upper in (
        None,
        torch.empty(2, dtype=torch.int32, device="meta"),
        torch.tensor([4.0, 6.0]),
        torch.tensor([4]),
        torch.tensor([2, 6]),  # shorter than the first local query
        torch.tensor([4, 65537]),
    ):
        assert mx._short_kv_bound(upper, offsets, 1024) is None
    assert mx._short_kv_bound(torch.tensor([4, 129]), offsets, 1) is None


def test_decode_reuses_buffers_per_slot_and_clears_stale_rows():
    plans = _plans(decode=True)

    def build(slot, lengths, pages):
        batch = len(lengths)
        meta = SimpleNamespace(
            query_start_loc=torch.arange(batch + 1),
            actual_seq_lengths_key=torch.tensor(lengths),
            block_table=torch.tensor(pages),
        )
        return plans.build(slot, SimpleNamespace(num_input_tokens=batch), meta)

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


def test_hisparse_mx_plan_uses_remapped_pages_and_write_slots():
    # Each manager block holds two PA128 pages with three intervening pages
    # owned by other layers. Graph replay must refresh the same physical views.
    cls = Glm53HiSparseMXIndexerBackend.get_builder_cls()
    builder = cls.__new__(cls)
    builder.kernel_block_size = 128
    builder.device = torch.device("cpu")
    builder._cache_layers = [SimpleNamespace(hisparse_manager_block_size=256, hisparse_block_stride=5)]
    builder._physical_metadata_buffers = {}
    builder._table_capacity = (2, 2)
    builder._slot_capacity = 3
    builder.mx_plans = _plans(decode=True)
    builder.short_kv = False
    common = SimpleNamespace(num_reqs=1, num_input_tokens=3, slot_mapping=torch.tensor([256, 511, -1]))
    logical = torch.tensor([[2, 3]], dtype=torch.int32)

    def base_metadata(*args, **kwargs):
        return SimpleNamespace(
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            actual_seq_lengths_key=torch.tensor([256], dtype=torch.int32),
            block_table=logical,
            slot_mapping=common.slot_mapping,
        )

    with patch.object(AscendSFAIndexerMetadataBuilder, "_build", base_metadata):
        first = builder.build_for_graph_capture(common)
        assert first.topk_selector.table.tolist() == [[5, 6]]
        assert first.slot_mapping.tolist() == [640, 895, -1]
        assert logical.tolist() == [[2, 3]] and common.slot_mapping.tolist() == [256, 511, -1]
        logical.add_(2)
        common.slot_mapping[:2].add_(256)
        replay = builder.build_for_drafting(common, draft_index=0)
    assert replay.topk_selector.table.data_ptr() == first.topk_selector.table.data_ptr()
    assert replay.slot_mapping.data_ptr() == first.slot_mapping.data_ptr()
    assert replay.topk_selector.table.tolist() == [[10, 11]]
    assert replay.slot_mapping.tolist() == [1280, 1535, -1]


@pytest.mark.parametrize("change", ["in_place", "rebind", "transpose"])
def test_qli_prolog_skips_stale_packed_weights(change, monkeypatch):
    weight = torch.zeros(2048, 4096, dtype=mx.FP8)
    layer = SimpleNamespace(
        wq_b=SimpleNamespace(weight=weight, weight_scale=torch.empty(32, 4096, 2, dtype=torch.uint8)),
        wk_weights_proj=SimpleNamespace(weight=torch.empty(6144, 160, dtype=torch.bfloat16)),
        k_norm=torch.nn.LayerNorm(128),
        q_hadamard=torch.eye(128, dtype=torch.bfloat16),
    )
    op = Mock()
    monkeypatch.setitem(sys.modules, "flashinfer.glm_v5", SimpleNamespace(qli_prolog=op))
    adapter = qli_prolog.prepare(layer)
    if change == "in_place":
        weight.view(torch.uint8)[0, 0] = 1
    elif change == "transpose":
        layer.q_hadamard.data = layer.q_hadamard.t()
    else:
        weight.data = weight.clone()
    hidden = torch.empty(1, 6144, dtype=torch.bfloat16)
    q_c = torch.empty(1, 2048, dtype=mx.FP8), torch.empty(1, 64, dtype=mx.MX)
    meta = SimpleNamespace(num_actual_tokens=1, kv_gather_block_ids=None)
    assert adapter.run(layer, hidden, q_c, hidden, meta) is None
    op.assert_not_called()


def test_mx_rejects_missing_plan_before_projection_or_write():
    backend = Glm53MXIndexerBackend.__new__(Glm53MXIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.prolog = Mock()
    backend.write_cache = Mock()
    meta = SimpleNamespace(topk_selector=None, num_actual_tokens=1)
    with pytest.raises(RuntimeError, match="matching FlashInfer plan"):
        backend.forward(None, None, None, meta)
    backend.prolog.run.assert_not_called()
    backend.write_cache.assert_not_called()


@pytest.mark.parametrize("backend_cls", [Glm53MXIndexerBackend, Glm53HiSparseMXIndexerBackend])
def test_mx_fused_projection_gathers_and_writes_once_before_selection(monkeypatch, backend_cls):
    backend = backend_cls.__new__(backend_cls)
    torch.nn.Module.__init__(backend)
    backend.n_head, backend.head_dim = 32, 128
    backend.k_cache = SimpleNamespace(kv_cache=(Mock(), Mock()))
    backend.prolog = Mock()
    query = torch.empty(1, 32, 128, dtype=mx.FP8)
    scales = torch.empty(1, 32, 2, 2, dtype=mx.MX)
    weights = torch.empty(1, 32)
    key, key_scale, slots = torch.empty(1, 128, dtype=mx.FP8), torch.empty(1, 4, dtype=mx.MX), torch.tensor([3])
    backend.prolog.run.return_value = (query, scales, key, key_scale, weights)
    events = []

    def finish():
        events.append("wait")
        return key.view(torch.uint8), key_scale.view(torch.uint8), slots

    backend._gather_cache_inputs = Mock(return_value=finish)
    store = Mock(side_effect=lambda *_: events.append("write"))
    monkeypatch.setattr(mx, "store_mx", store)
    plan = mx.MXPlan(torch.tensor([0, 1]), torch.tensor([1]), torch.tensor([[0]]), 1)
    meta = SimpleNamespace(topk_selector=plan, num_actual_tokens=1, cache_scatter_indices=None)
    monkeypatch.setattr(mx, "select_mx", lambda *_: events.append("select"))
    backend.forward(None, None, None, meta)
    backend._gather_cache_inputs.assert_called_once_with(key, key_scale, meta)
    store.assert_called_once()
    cache, written, scales_out, written_slots = store.call_args.args
    assert cache is backend.k_cache.kv_cache and written_slots is slots
    assert written.dtype == mx.FP8 and written.data_ptr() == key.data_ptr()
    assert scales_out.dtype == mx.MX and scales_out.data_ptr() == key_scale.data_ptr()
    assert events == ["wait", "write", "select"]
