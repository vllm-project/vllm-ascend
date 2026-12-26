# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.attention_v1 import FIAParamProvider
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.worker.v2.spec_decode.dflash import packed_fia
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.packed_fia import PackedFIAReplay, supports_packed_replay


@pytest.mark.parametrize("pitch", [1, 2, 3])
def test_packed_fia_groups_and_live_lengths(monkeypatch, pitch):
    original = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: original(*args, dtype=kwargs["dtype"]))
    monkeypatch.setattr(torch.npu, "Event", Mock)
    raw = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5], [6]])]
    groups = [
        NS(layer_names=["a", "b"], kv_cache_group_id=0, map_to_kernel_block_table=Mock(side_effect=lambda x: x + 1)),
        NS(layer_names=["c"], kv_cache_group_id=1, map_to_kernel_block_table=Mock(side_effect=lambda x: x)),
    ]
    spec = NS(
        num_query_per_req=6,
        pcp_manager=None,
        dcp_size=1,
        attn_architecture="GQA",
        speculative_config=NS(method="dflash", enable_adaptive_verification=False),
        attn_groups=[groups],
        input_buffers=NS(seq_lens=torch.tensor([121, 123])),
        block_tables=NS(input_block_tables=raw),
    )
    graph = Mock(spec=UpdatableGraph)
    graph.provider_sizes = {FIAParamProvider(n, 4096 if n != "c" else None, is_draft_model=True): 1 for n in "abc"}
    # Simulate the optional pitch supplied by a packed-layout provider.
    monkeypatch.setattr(packed_fia, "_pitch", lambda _: pitch)

    def resolve(provider, meta):
        params = original_resolve(provider, meta)
        params["block_table"] = params["block_table"] * pitch
        return params

    original_resolve = FIAParamProvider.resolve
    monkeypatch.setattr(FIAParamProvider, "resolve", resolve)
    desc = NS(num_reqs=2, num_tokens=12)
    assert supports_packed_replay(spec, desc, graph, 2)
    assert not supports_packed_replay(spec, desc, graph, 1)
    spec.speculative_config.method = "dspark"
    assert not supports_packed_replay(spec, desc, graph, 2)
    spec.speculative_config.method = "dflash"
    spec.dcp_size = 2
    assert not supports_packed_replay(spec, desc, graph, 2)
    spec.dcp_size = 1
    plan = PackedFIAReplay(spec, desc, graph)
    plan.prepare(spec)
    metadata = {
        n: NS(
            actual_seq_lengths_q=[6, 12],
            max_query_len=6,
            seq_lens_list=[121, 123],
            block_tables=raw[0] + 1 if n != "c" else raw[1],
        )
        for n in "abc"
    }
    assert plan.matches(metadata)
    groups[0].map_to_kernel_block_table.assert_called_once()
    spec.input_buffers.seq_lens[0] += 4
    raw[0][0, 0] = 19
    plan.prepare(spec)
    assert not plan.matches(metadata)
    a, b, c = [plan.get(provider)[0] for provider in graph.provider_sizes]
    assert a["actual_seq_lengths_kv"] == [125, 123]
    assert a["block_table"] is b["block_table"]
    assert torch.equal(a["block_table"], (raw[0] + 1) * pitch)
    assert torch.equal(c["block_table"], raw[1] * pitch)


def test_plan_is_bound_to_current_graph(monkeypatch):
    from collections import namedtuple

    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: torch.zeros(*args, dtype=kwargs["dtype"]))
    monkeypatch.setattr(torch.npu, "Event", Mock)
    desc = namedtuple("Desc", "num_reqs num_tokens")(2, 12)
    graph = Mock(spec=UpdatableGraph)
    graph.provider_sizes = {FIAParamProvider("a", None, is_draft_model=True): 1}
    spec = NS(
        num_query_per_req=6,
        pcp_manager=None,
        dcp_size=1,
        attn_architecture="GQA",
        speculative_config=NS(method="dflash", enable_adaptive_verification=False),
        input_buffers=NS(seq_lens=torch.tensor([12, 15])),
        block_tables=NS(input_block_tables=[torch.tensor([[1], [2]])]),
        attn_groups=[[NS(layer_names=["a"], kv_cache_group_id=0, map_to_kernel_block_table=lambda t: t)]],
    )
    manager = NS(speculator=spec, graphs={desc: graph}, _packed_plans={})
    prepare = DFlashAclGraphManager.prepare_packed
    assert not prepare(manager, desc, 2)
    first = manager._prepared_plan
    manager._packed_plans[desc] = first
    assert prepare(manager, desc, 2)
    assert not prepare(manager, desc, 1)
    assert manager._prepared_plan is None
    new_graph = Mock(spec=UpdatableGraph)
    new_graph.provider_sizes = graph.provider_sizes
    manager.graphs[desc] = new_graph
    assert not prepare(manager, desc, 2)
    assert manager._prepared_plan is not first
    manager._packed_plans[desc] = None
    assert not prepare(manager, desc, 2)
    assert manager._prepared_plan is None
