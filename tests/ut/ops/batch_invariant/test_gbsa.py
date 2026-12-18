# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.batch_invariant import gbsa


@pytest.mark.parametrize("capture", [False, True])
def test_qsa_uses_one_query_per_row(capture):
    from tests.ut.models.qwen4_exp.test_attention_dispatch import _common

    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    builder = gbsa.BatchInvariantQSABackend.get_builder_cls()(None, ["main"], config, torch.device("cpu"))
    common = _common([1, 1] if capture else [1, 33], pad_size=2 if capture else -1)
    common.is_prefilling = torch.tensor([False, not capture])
    meta = builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)
    assert meta.block_table is common.block_table_tensor
    assert meta.qsa_request_plan is None
    assert meta.qsa_request_cu_q is None
    assert getattr(meta, "qsa_graph_query_offsets", None) is None
    assert not meta.qsa_qli_decode


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 65])
def test_batch_invariant_gbsa_keeps_logical_rows_across_tiles(monkeypatch, rows):
    def attention(q, k, v, ids, pages, req, pos, lengths, dest):
        assert len(q) == len(ids) == len(req) == len(pos) == 32
        assert torch.equal(ids[:, 0], pos)
        assert torch.equal(req, pos % 2)
        dest[:, 0, 0] = q[:, 0, 0] + pages[req, 0] + lengths[req]

    monkeypatch.setattr(gbsa, "qsa_gbsa_attention", attention)
    pos = torch.arange(rows)
    q = pos.float().reshape(-1, 1, 1)
    cache = torch.empty(0)
    table = torch.tensor([[7], [2]])
    lengths = torch.tensor([101, 103])
    out = torch.empty_like(q)
    gbsa.batch_invariant_gbsa(q, cache, cache, pos[:, None], table, pos % 2, pos, lengths, out)
    assert torch.equal(out.flatten(), pos + torch.where(pos % 2 == 0, 108, 105))
