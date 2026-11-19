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

from vllm_ascend.worker.v2.spec_decode.dspark import speculator as dspark


@pytest.fixture
def draft(monkeypatch):
    spec = dspark.AscendDSparkSpeculator.__new__(dspark.AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.attn_architecture = None
    spec._uses_v41_draft_backend = True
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


def test_full_draft_metadata_clears_between_proposals_with_changing_live_rows(draft):
    spec, build, factory = draft
    lengths = torch.zeros(4, dtype=torch.int32)
    for live, start, consume in ((3, 20, False), (1, 31, True), (3, 50, True)):
        spec.input_batch.num_reqs = live
        lengths.zero_()
        lengths[:live] = torch.arange(start, start + live)
        with spec._draft_metadata_scope():
            assert spec._full_draft_metadata is None
            prepared = _prepare(spec, lengths)
            assert prepared == {"ends": list(range(0, (live + 1) * 5, 5)), "lengths": lengths.tolist()}
            if consume:
                before = build.call_count
                assert spec.build_draft_attn_metadatas(4, lengths)[0] is prepared
                assert build.call_count == before
                assert spec.build_draft_attn_metadatas(4, lengths)[0] is not prepared
                assert build.call_count == before + 1
        assert spec._full_draft_metadata is None

    assert build.call_count == factory.call_count == 5
    args, kwargs = factory.call_args
    assert args[0] is spec.input_buffers.positions
    assert args[1] == 20
    assert kwargs["is_prefilling"].tolist() == [False] * 4
    assert kwargs["attn_state"] == dspark.AscendAttentionState.ChunkedPrefill


@pytest.mark.parametrize("mismatch", ["bucket", "requests", "length_source", "width", "tokens", "eager"])
def test_full_draft_metadata_rebuilds_on_mismatch(draft, mismatch):
    spec, build, factory = draft
    lengths = torch.tensor([20, 30], dtype=torch.int32)
    with spec._draft_metadata_scope():
        prepared = _prepare(
            spec,
            lengths,
            mode=CUDAGraphMode.NONE if mismatch == "eager" else CUDAGraphMode.FULL,
            width=4 if mismatch == "width" else 5,
            tokens=15 if mismatch == "tokens" else None,
        )
        if mismatch == "requests":
            spec._draft_metadata_num_reqs = 1
        result = spec.build_draft_attn_metadatas(
            3 if mismatch == "bucket" else 4, lengths.clone() if mismatch == "length_source" else lengths
        )[0]
        assert result is not prepared
        assert build.call_count == 2
        assert spec._full_draft_metadata is None
        if mismatch in ("width", "tokens", "eager"):
            factory.assert_called_once()
        if mismatch == "requests":
            assert result["ends"] == [0, 5]


def test_full_draft_metadata_clears_on_error(draft):
    spec, _, _ = draft
    with pytest.raises(RuntimeError, match="proposal failed"), spec._draft_metadata_scope():
        _prepare(spec, torch.tensor([20, 30]))
        assert spec._full_draft_metadata is not None
        raise RuntimeError("proposal failed")
    assert spec._full_draft_metadata is None
    assert not spec._reuse_full_draft_metadata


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


@pytest.mark.parametrize("opt_out", [None, "backend", "pcp", "dcp", "draft_eager", "dummy", "profile"])
def test_only_eligible_proposal_reuses_full_metadata(draft, monkeypatch, opt_out):
    spec, build, _ = draft
    spec._uses_v41_draft_backend = opt_out != "backend"
    # The current upstream sets this to None in Speculator.__init__.
    spec.pcp_manager = object() if opt_out == "pcp" else None
    spec.use_dcp = opt_out == "dcp"
    spec.input_buffers.seq_lens = torch.tensor([20, 30], dtype=torch.int32)
    spec.speculative_config = SimpleNamespace(enforce_eager=opt_out == "draft_eager")
    spec.max_num_tokens = 20
    spec.input_batch.is_prefilling_np = np.zeros(2, dtype=bool)
    lengths = torch.tensor([20, 30])

    def parent(self, *args, **kwargs):
        prepared = _prepare(self, lengths)
        result = self.build_draft_attn_metadatas(4, lengths)[0]
        assert (result is prepared) == (opt_out is None)
        return result

    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    empty = torch.empty(0)
    spec.propose(
        spec.input_batch,
        {},
        {},
        empty,
        None,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        dummy_run=opt_out == "dummy",
        is_profile=opt_out == "profile",
    )
    assert build.call_count == (1 if opt_out is None else 2)
    assert spec._full_draft_metadata is None


def test_a3_mla_sink_keeps_metadata_refresh_in_the_graph_manager(draft):
    spec, build, factory = draft
    spec.use_a3_mla_sink = True
    spec._uses_v41_draft_backend = False
    lengths = torch.tensor([20, 30], dtype=torch.int32)

    assert _prepare(spec, lengths) is None
    build.assert_not_called()
    factory.assert_not_called()

    result = spec.build_draft_attn_metadatas(4, lengths)[0]
    assert result == {"ends": [0, 5, 10], "lengths": [20, 30]}
    build.assert_called_once()
    factory.assert_called_once()
