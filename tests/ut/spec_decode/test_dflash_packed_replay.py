# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder, FIAParamProvider
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.spec_decode.dflash.packed_fia import PackedFIAReplay, supports_packed_replay


def test_rejection_snapshot_reorders_and_preserves_inactive_rows():
    counts = np.array([7, 8, 9], dtype=np.int32)
    runner = NS(
        speculator=object(),
        speculative_config=NS(method="dflash", enable_adaptive_verification=False),
        parallel_config=NS(pipeline_parallel_size=1),
        _can_skip_spec_cpu_length_sync=lambda: False,
        num_computed_tokens_event=Mock(),
        num_computed_tokens_cpu=torch.tensor([13, 25, 37], dtype=torch.int32),
        req_states=NS(req_id_to_index={"a": 0, "b": 2}, num_computed_tokens_np=counts),
        input_buffers=NS(seq_lens_np=np.zeros(2, dtype=np.int32)),
    )
    scheduler = NS(scheduled_cached_reqs=NS(req_ids=["a", "b"]), num_scheduled_tokens={"a": 6, "b": 3})
    assert NPUModelRunner._update_seq_lens_cpu(runner, scheduler, ["b", "a"])
    runner.num_computed_tokens_event.synchronize.assert_called_once()
    assert counts.tolist() == [13, 8, 37]
    assert runner.input_buffers.seq_lens_np.tolist() == [40, 19]


@pytest.mark.parametrize("pitch", [2, 3])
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
        input_batch=NS(num_reqs=2),
        attn_groups=[groups],
        input_buffers=NS(seq_lens=torch.tensor([121, 123])),
        block_tables=NS(input_block_tables=raw),
    )
    graph = Mock(spec=UpdatableGraph)
    graph.provider_sizes = {FIAParamProvider(n, 4096 if n != "c" else None, packed_draft=pitch): 1 for n in "abc"}
    desc = NS(num_reqs=2, num_tokens=12)
    assert supports_packed_replay(spec, desc, graph)
    spec._draft_metadata_num_reqs = 1
    assert not supports_packed_replay(spec, desc, graph)
    spec._draft_metadata_num_reqs = 2
    spec.dcp_size = 2
    assert not supports_packed_replay(spec, desc, graph)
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


def test_verifier_snapshot_is_local_to_current_batch():
    read = AscendAttentionMetadataBuilder._host_lengths
    builder = NS()
    common = NS(has_exact_decode_lengths=True, seq_lens=torch.tensor([10]), seq_lens_cpu=torch.tensor([10]))
    assert read(builder, common, common.seq_lens) == [10]
    assert builder._verified_snapshot
    common.seq_lens_cpu[0] = 14
    common.seq_lens[0] = 14
    assert read(builder, common, common.seq_lens) == [14]
    assert read(builder, common, torch.tensor([18])) == [18]
    common.has_exact_decode_lengths = False
    common.seq_lens[0] = 19
    assert read(builder, common, common.seq_lens) == [19]
    common.has_exact_decode_lengths = True
    mismatch = NS()
    assert read(mismatch, common, common.seq_lens) == [19]
    assert mismatch._verified_snapshot is False
    common.seq_lens[0] = 21
    assert read(mismatch, common, common.seq_lens) == [21]


@pytest.mark.parametrize("rows, graph_rows", [(32, 32), (32, 33), (34, 36), (35, 36), (1, 64), (63, 64)])
def test_verified_snapshot_avoids_device_readback(rows, graph_rows):
    values = torch.arange(1, graph_rows + 1, dtype=torch.int32)
    values[rows:] = 0
    device = Mock()
    device.__len__ = Mock(return_value=graph_rows)
    device.tolist.side_effect = AssertionError("unexpected sequence length readback")
    common = NS(has_exact_decode_lengths=True, seq_lens=device, seq_lens_cpu=values)
    result = AscendAttentionMetadataBuilder._host_lengths(NS(_verified_snapshot=True), common, device)
    assert result == values.tolist()
    device.tolist.assert_not_called()
