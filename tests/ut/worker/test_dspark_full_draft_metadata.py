# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from vllm_ascend.worker.v2.spec_decode.dflash import aclgraph
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as dspark


@pytest.fixture
def draft(monkeypatch):
    spec = dspark.AscendDSparkSpeculator.__new__(dspark.AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.attn_architecture = None
    spec._build_full_metadata_in_graph_manager = True
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.num_query_per_req = 5
    spec._group_causal = {0: False}
    spec.input_batch = SimpleNamespace(num_reqs=2)
    spec.input_buffers = SimpleNamespace(positions=torch.arange(20))
    monkeypatch.setattr(dspark.AscendDSparkSpeculator, "attn_vllm_config", SimpleNamespace(parallel_config=None))
    monkeypatch.setattr(dspark, "build_attn_metadata_wrapper", nullcontext)
    factory = Mock(side_effect=lambda *a, **kw: nullcontext())
    monkeypatch.setattr(dspark, "build_attn_metadata_factory", factory)
    build = Mock(
        side_effect=lambda **kw: {
            "ends": kw["query_start_loc_np"].tolist(),
            "lengths": kw["seq_lens_cpu_upper_bound"].tolist(),
        }
    )
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", build)
    return spec, build, factory


def _prepare(spec, lengths, *, mode=CUDAGraphMode.FULL, width=5, slots=4, tokens=None):
    return spec._build_uniform_attn_metadata(
        num_reqs=spec.input_batch.num_reqs,
        batch_desc=BatchExecutionDescriptor(
            cg_mode=mode, num_tokens=slots * width if tokens is None else tokens, num_reqs=slots
        ),
        num_query_per_req=width,
        seq_lens_cpu_upper_bound=lengths,
        step=width,
        causal=spec._group_causal,
    )


def test_graph_manager_builds_once_from_current_live_rows(draft, monkeypatch):
    spec, build, factory = draft
    manager = aclgraph.DFlashAclGraphManager.__new__(aclgraph.DFlashAclGraphManager)
    manager.speculator = spec
    spec.attn_backends = {"draft.0": object}
    monkeypatch.setattr(aclgraph, "use_updatable_graph", lambda _: False)
    # Replace only device replay. The graph manager must request the build.
    manager._graph_replay = Mock(side_effect=lambda desc, backend, tokens, metadata: metadata[0])
    lengths = torch.zeros(4, dtype=torch.int32)
    spec.input_batch.seq_lens_cpu_upper_bound = lengths
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=20, num_reqs=4)
    for live, start in ((3, 20), (1, 31), (3, 50), (0, 0), (2, 60)):
        spec.input_batch.num_reqs = live
        lengths.zero_()
        lengths[:live] = torch.arange(start, start + live)
        before = build.call_count
        assert _prepare(spec, lengths) is None
        assert build.call_count == before
        result = manager.run_fullgraph(desc)
        assert result == {"ends": list(range(0, (live + 1) * 5, 5)), "lengths": lengths.tolist()}
        assert build.call_count == before + 1

    assert manager._graph_replay.call_count == build.call_count == factory.call_count == 5
    args, kwargs = factory.call_args
    assert args[0] is spec.input_buffers.positions
    assert args[1] == 20
    assert kwargs["is_prefilling"].tolist() == [False] * 4
    assert kwargs["attn_state"] == dspark.AscendAttentionState.ChunkedPrefill


@pytest.mark.parametrize("reason", ["backend", "pcp", "dcp", "eager"])
def test_proposal_build_is_unchanged_outside_opted_in_full_path(draft, reason):
    spec, build, factory = draft
    spec._build_full_metadata_in_graph_manager = reason != "backend"
    spec.pcp_manager = object() if reason == "pcp" else None
    spec.use_dcp = reason == "dcp"
    result = _prepare(
        spec,
        torch.tensor([20, 30]),
        mode=CUDAGraphMode.NONE if reason == "eager" else CUDAGraphMode.FULL,
    )
    assert result == {"ends": [0, 5, 10], "lengths": [20, 30]}
    build.assert_called_once()
    factory.assert_not_called()


def test_failed_replay_build_does_not_affect_next_call(draft):
    spec, build, _ = draft
    lengths = torch.tensor([20, 30])
    normal_build = build.side_effect
    build.side_effect = RuntimeError("metadata build failed")
    with pytest.raises(RuntimeError, match="metadata build failed"):
        spec.build_draft_attn_metadatas(4, lengths)
    build.side_effect = normal_build
    spec._draft_metadata_num_reqs = 1
    result = spec.build_draft_attn_metadatas(4, lengths)[0]
    assert result == {"ends": [0, 5], "lengths": [20, 30]}


def test_preserves_upstream_slot_mapping_override(draft):
    spec, build, _ = draft
    slots = torch.tensor([[1, 2, 3]])
    spec._build_attn_metadata(
        num_reqs=1,
        batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=3, num_reqs=1),
        query_start_loc_np=np.array([0, 3]),
        seq_lens_cpu_upper_bound=torch.tensor([5]),
        step=3,
        slot_mappings=slots,
    )
    assert build.call_args.kwargs["slot_mappings"] is slots


def test_a3_mla_sink_keeps_metadata_refresh_in_the_graph_manager(draft):
    spec, build, factory = draft
    spec.use_a3_mla_sink = True
    spec._build_full_metadata_in_graph_manager = False
    lengths = torch.tensor([20, 30], dtype=torch.int32)

    assert _prepare(spec, lengths) is None
    build.assert_not_called()
    factory.assert_not_called()

    result = spec.build_draft_attn_metadatas(4, lengths)[0]
    assert result == {"ends": [0, 5, 10], "lengths": [20, 30]}
    build.assert_called_once()
    factory.assert_called_once()
