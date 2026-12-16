# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.context_parallel.dsa_v41_dcp import DCPReadLayout


@pytest.mark.parametrize("dcp", [1, 2])
def test_cache_spec_follows_producer_dcp_path(dcp):
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend, DeepseekV41CacheLayer
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
    from vllm_ascend.models.deepseek_v41.cache_config import make_folded_index_cache_spec

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2, decode_context_parallel_size=dcp),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    fields = dict(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.float32)
    layer_configs = {
        "long_kv": FullAttentionManager.layer_config(AscendMLAAttentionSpec(**fields)),
        "index_k": FullAttentionManager.layer_config(AscendMLAAttentionSpec(**fields, scale_dim=1)),
        "index_k_folded": FullAttentionManager.layer_config(make_folded_index_cache_spec(block_size=128)),
        "swa": SlidingWindowManager.layer_config(AscendMLAAttentionSpec(**fields), sliding_window=4),
        "compressor_state": CircularBufferManager.layer_config(
            AttentionSpec(**fields, head_size_v=0, tokens_per_state=2)
        ),
    }
    for name, layer_config in layer_configs.items():
        layer = DeepseekV41CacheLayer(config, name, layer_config, DeepseekV41CacheBackend)
        assert config.compilation_config.static_forward_context[name] is layer
        assert layer.supports_dcp is (dcp > 1 and name in {"long_kv", "index_k", "index_k_folded"})
        if dcp > 1:
            assert layer.spec.dcp_sharded is layer.supports_dcp
        else:
            assert layer.spec is layer_config.spec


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


def test_query_rows_reorder_repeat_and_pad():
    plan = DCPReadLayout(torch.tensor([8, 9]), torch.tensor([[1, 2], [3, 4]]))
    rows = torch.tensor([1, 0, 1])
    view = plan.for_query_rows(rows, padded_rows=4)
    assert view.block_table.tolist() == [[3, 4], [1, 2], [3, 4], [0, 0]]
    assert view.local_page_ids is plan.local_page_ids
    with pytest.raises(ValueError, match="3 rows for 2 request slots"):
        plan.for_query_rows(rows, padded_rows=2)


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
    # Simulate the collective sequentially. All returned views are complete
    # once every rank has contributed its own three pages.
    rank_buffers = torch.full((world_size, 3), -1)
    results = []

    class Group:
        def __init__(self, rank):
            self.rank = rank

        def all_gather(self, local, dim):
            assert dim == 0
            rank_buffers[self.rank].copy_(local)
            return rank_buffers.flatten()

    for rank in range(world_size):
        first, tail, second = ((page + rank) % 8 for page in (7, 3, 1))
        table = torch.tensor([[first, tail], [second, -1], [-1, -1]])
        cache = torch.full((8,), -1)
        cache[[first, tail, second]] = torch.tensor([rank, world_size + rank, 2 * world_size + rank])
        plan = DCPReadLayout.build(table, lengths, int(lengths.max()), block_size, world_size)
        results.append((plan.block_table, plan.gather(cache, Group(rank))))

    for block_table, gathered in results:
        assert gathered[block_table[0, : world_size + 1].long()].tolist() == list(range(world_size + 1))
        assert gathered[block_table[1, 0]] == 2 * world_size
        assert block_table[2].count_nonzero() == 0


def test_empty_query_rank_supplies_all_dcp_planes(monkeypatch):
    from vllm_ascend.attention import dsa_v41
    from vllm_ascend.attention.context_parallel import dsa_v41_cp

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
        attn_metadata={"swa": swa},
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

    monkeypatch.setattr(dsa_v41_cp, "get_dcp_group", Group)
    for module in (dsa_v41, dsa_v41_cp):
        monkeypatch.setattr(module, "get_forward_context", lambda: context)
    monkeypatch.setattr(dsa_v41, "wait_for_kv_layer_from_connector", lambda *args: None)
    monkeypatch.setattr(dsa_v41, "maybe_save_kv_layer_to_connector", lambda *args: None)
    monkeypatch.setattr(dsa_v41_cp, "is_pcp_enabled", lambda: True)
    _, impl_cls = dsa_v41_cp.get_v41_cp_classes()
    impl = impl_cls.__new__(impl_cls)
    impl.swa_prefix = "swa"
    impl.role = SimpleNamespace(has_long_context=True, is_index_source=True, uses_candidate_filter=True)
    impl.index_k_source_prefix, impl.long_kv_source_prefix = "idx", "kv"
    impl._get_layer_metadata = lambda _: metadata
    impl._prepare_inputs_and_caches = lambda *args: (None, None)
    impl._project_output = lambda *args, **kwargs: None
    projector = SimpleNamespace(_parallel_o_proj=SimpleNamespace(batch=lambda **kwargs: nullcontext()))
    attn = SimpleNamespace(
        v41_layer_name="layer",
        n_local_heads=1,
        head_dim=1,
        indexer=SimpleNamespace(packed_cache_ops=object()),
        dsa_attn=SimpleNamespace(
            swa_cache_layer=SimpleNamespace(kv_cache=cache), dsa_attn=SimpleNamespace(impl=projector)
        ),
    )
    impl.forward(attn, torch.empty(0), torch.empty(0, 1))
    assert calls == [10, 11, 12, 13]
