# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.dcp_prefill import DCPReadLayout


def test_ragged_rank_major_pages():
    table = torch.tensor([[3, 1, 4], [2, -1, -1], [-1, -1, -1]])
    lengths = torch.tensor([513, 128, 0])
    plan = DCPReadLayout.build(table, lengths, 513, 128, 2)
    assert plan.local_page_ids.tolist() == [3, 1, 4, 2]

    class Pair:
        def all_gather(self, local, dim):
            return torch.cat((local, local + 100), dim=dim)

    gathered = plan.gather(torch.arange(5), Pair())
    assert gathered[plan.block_table[0, :5].long()].tolist() == [3, 103, 1, 101, 4]
    assert gathered[plan.block_table[1, :1].long()].tolist() == [2]
    assert plan.block_table[2].count_nonzero() == 0


def test_empty_read_and_short_table():
    table = torch.zeros((1, 1), dtype=torch.int)
    plan = DCPReadLayout.build(table, torch.tensor([0]), 0, 128, 2)
    assert plan.gather(torch.arange(1), None).numel() == 0
    with pytest.raises(ValueError, match="block table"):
        DCPReadLayout.build(table, torch.tensor([257]), 257, 128, 2)


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_partial_last_stripe_on_multiple_ranks(world_size):
    block_size = 128
    lengths = torch.tensor([world_size * block_size + 1, block_size, 0])
    # The same physical ID is local to each rank. Use distinct payloads
    # per rank so a wrong owner or a wrong row offset changes the result.
    table = torch.tensor([[7, 3], [1, -1], [-1, -1]])
    plan = DCPReadLayout.build(table, lengths, int(lengths.max()), block_size, world_size)

    class Group:
        def all_gather(self, local, dim):
            return torch.cat([local + 100 * rank for rank in range(world_size)], dim=dim)

    gathered = plan.gather(torch.arange(8), Group())
    expected = [7 + 100 * rank for rank in range(world_size)] + [3]
    assert gathered[plan.block_table[0, : world_size + 1].long()].tolist() == expected
    assert gathered[plan.block_table[1, 0]] == 1
    assert plan.block_table[2].count_nonzero() == 0


def test_empty_query_rank_supplies_folded_index_and_long_kv(monkeypatch):
    from vllm_ascend.attention import dsa_v41

    # An empty PCP query view still holds a page needed by another worker.
    layout = DCPReadLayout.build(torch.tensor([[1]]), torch.tensor([2]), 2, 1, 2)
    layout = layout.for_query_rows((), 0)
    assert layout.block_table.size(0) == 0

    @dataclass
    class Plane:
        dcp_read_layout: DCPReadLayout
        block_table: torch.Tensor

    plane = Plane(layout, layout.block_table)
    swa = SimpleNamespace(num_actual_tokens=0)
    metadata = SimpleNamespace(swa=swa, indexer=SimpleNamespace(cache=plane), attention=plane)
    cache = torch.tensor([0, 10])
    context = SimpleNamespace(
        attn_metadata={},
        no_compile_layers={
            "idx": SimpleNamespace(kv_cache=(cache, cache + 1)),
            "idx_folded": SimpleNamespace(kv_cache=cache + 2),
            "kv": SimpleNamespace(kv_cache=cache + 3),
        },
    )
    calls = []

    class Group:
        def all_gather(self, local, dim):
            calls.append(local.item())
            return torch.cat((local, local), dim=dim)

    monkeypatch.setattr(dsa_v41, "get_dcp_group", Group)
    monkeypatch.setattr(dsa_v41, "get_forward_context", lambda: context)
    monkeypatch.setattr(dsa_v41, "wait_for_kv_layer_from_connector", lambda *args: None)
    monkeypatch.setattr(dsa_v41, "maybe_save_kv_layer_to_connector", lambda *args: None)
    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.role = SimpleNamespace(has_long_context=True, is_index_source=True, uses_candidate_filter=True)
    impl.index_k_source_prefix, impl.long_kv_source_prefix = "idx", "kv"
    impl._get_layer_metadata = lambda _: metadata
    impl._prepare_inputs_and_caches = lambda *args: (None, None)
    impl._project_output = lambda *args, **kwargs: None
    attn = SimpleNamespace(
        v41_layer_name="layer",
        n_local_heads=1,
        head_dim=1,
        indexer=SimpleNamespace(packed_cache_ops=object()),
        dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=cache)),
    )
    impl.forward(attn, torch.empty(0), torch.empty(0, 1))
    assert calls == [12, 13]


@pytest.mark.parametrize("window,expected", [(None, [9, 3, 8, 2, 7, 5, 1]), (3, [3, 8, 2, 5, 1])])
def test_packed_read_layout_preserves_logical_page_order_and_chunk_history(window, expected):
    from vllm_ascend.models.deepseek_v41.dcp_prefill import PackedPageReadLayout

    table = torch.tensor([[9, 3, 8, 2], [7, 5, 1, 0], [0, 0, 0, 0]])
    lengths = torch.tensor([13, 9, 12])
    # Two live fragments and one padded row. Their visible windows cross pages.
    offsets = torch.tensor([0, 5, 6, 6])
    plan = PackedPageReadLayout.build(table, lengths, offsets, 13, 4, window)
    assert plan.page_ids.tolist() == expected
    for row, cols in enumerate([range(4), range(3)] if window is None else [range(1, 4), range(1, 3)]):
        for col in cols:
            assert plan.page_ids[plan.block_table[row, col]] == table[row, col]
    assert plan.block_table[2].count_nonzero() == 0


@pytest.mark.parametrize("empty", [False, True])
def test_dcp_long_kv_reuse_is_scoped_to_source_write_and_last_consumer(monkeypatch, empty):
    from vllm_ascend.attention import dsa_v41

    layout = DCPReadLayout.build(torch.tensor([[1]]), torch.tensor([2]), 2, 1, 2)
    if empty:
        layout = layout.for_query_rows((), 0)
    plane = SimpleNamespace(dcp_read_layout=layout, reuse_dcp_long_kv=True, dcp_long_kv_snapshot=None)
    cache = torch.tensor([0, 10])
    calls = []

    class Pair:
        def all_gather(self, local, dim):
            calls.append(local.clone())
            return torch.cat((local, local + 100), dim=dim)

    monkeypatch.setattr(dsa_v41, "get_dcp_group", Pair)
    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.long_kv_source_prefix = "kv"
    impl.last_dcp_consumer = 2
    for value in (10, 20):
        cache[1] = value
        for layer in range(3):
            impl.role = SimpleNamespace(layer_idx=layer, is_kv_source=layer == 0)
            assert impl._read_dcp_long_kv(plane, cache).tolist() == [value, value + 100]
        assert plane.dcp_long_kv_snapshot is None
    assert len(calls) == 2


def test_packed_long_kv_reuse_checks_layout_and_source_writes(monkeypatch):
    from vllm_ascend.attention import dsa_v41

    layout = DCPReadLayout.build(torch.tensor([[1]]), torch.tensor([2]), 2, 1, 2)
    plane = SimpleNamespace(dcp_read_layout=layout, reuse_dcp_long_kv=True, dcp_long_kv_snapshot=None)
    cache = torch.tensor([0, 10])
    packed_calls = []

    class Pair:
        def all_gather(self, local, dim):
            return torch.cat((local, local + 100), dim=dim)

    class Ordered:
        def __init__(self, ids):
            self.ids = ids

        def gather(self, pages):
            packed_calls.append(self)
            return pages[self.ids]

    first = Ordered([1, 0])
    second = Ordered([0, 1])
    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.long_kv_source_prefix = "source"
    impl.last_dcp_consumer = 4
    monkeypatch.setattr(dsa_v41, "get_dcp_group", Pair)
    for value in (10, 20):
        cache[1] = value
        # Empty-query ranks request the raw view. Other consumers may use different layouts.
        for layer, order in enumerate((None, first, first, second, second)):
            impl.role = SimpleNamespace(layer_idx=layer, is_kv_source=layer == 0)
            actual = impl._read_dcp_long_kv(plane, cache, order)
            raw = torch.tensor([value, value + 100])
            assert torch.equal(actual, raw if order is None else raw[order.ids])
        assert plane.dcp_long_kv_snapshot is None
    assert packed_calls == [first, second, first, second]
