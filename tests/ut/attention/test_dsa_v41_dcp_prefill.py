# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.dcp_prefill import DCPReadLayout


@pytest.mark.parametrize(
    "role,pcp,dcp,sharded",
    [
        (None, 2, 2, False),
        ("kv_consumer", 2, 2, False),
        ("kv_both", 2, 2, False),
        ("kv_producer", 2, 1, False),
        ("kv_producer", 1, 2, False),
        ("kv_producer", 2, 2, True),
    ],
)
def test_cache_spec_follows_producer_dcp_path(role, pcp, dcp, sharded):
    from vllm.config import KVTransferConfig

    from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "MooncakeConnectorV2", "kv_role": role},
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": role,
                        "kv_connector_extra_config": {"use_layerwise": True},
                    },
                ],
            },
        )
        if role
        else None,
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
    )
    spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.float32)
    layer = DeepseekV41CacheLayer(config, "cache", spec)
    assert layer.supports_dcp is sharded
    assert (layer.spec is spec) is (not sharded)
    if sharded:
        assert layer.spec.dcp_sharded
    assert config.compilation_config.static_forward_context == {"cache": layer}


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


def test_empty_query_rank_supplies_all_dcp_planes(monkeypatch):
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
    assert calls == [10, 11, 12, 13]
