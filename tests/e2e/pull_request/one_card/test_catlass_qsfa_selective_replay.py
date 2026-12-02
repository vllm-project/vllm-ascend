# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from .test_catlass_qsfa_prefill import _prefill_inputs


@pytest.mark.parametrize("outlier_rows", [(0,), (32,), (95,), (0, 32, 95)])
@pytest.mark.parametrize("outlier_head", [0, 63])
def test_catlass_qsfa_replays_only_guarded_queries(monkeypatch, outlier_rows, outlier_head):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.catlass import mixed_quant_sparse_flash_mla_quant_mode2 as op

    q, cache, tables, indices, offsets, limits, keys, values = _prefill_inputs((96,), (4096,), None, False)
    original = q.clone()
    for row in outlier_rows:
        q[row, outlier_head, 0] = 1024 if row % 2 == 0 else -1024
    query = q.npu()
    cache, tables, indices = cache.npu(), tables.npu(), indices.npu()
    starts = torch.tensor(offsets, dtype=torch.int32, device="npu")
    lengths = torch.tensor([4096], dtype=torch.int32, device="npu")
    guards = []
    empty = torch.empty

    def capture_guard(*args, **kwargs):
        result = empty(*args, **kwargs)
        if result.ndim == 2 and result.shape[0] > 96 and result.shape[1] == 16 and result.device == query.device:
            guards.append(result)
        return result

    monkeypatch.setattr(op.torch, "empty", capture_guard)

    def attend():
        return op.run(
            query,
            2,
            ori_kv=cache,
            ori_sparse_indices=indices,
            ori_block_table=tables,
            cu_seqlens_q=starts,
            seqused_ori_kv=lengths,
            softmax_scale=0.0625,
            ori_mask_mode=3,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=offsets,
        )[0]

    output = attend()
    torch.npu.synchronize()
    blocks = guards[-1].shape[0] - 96
    flags = guards[-1].view(torch.int32).cpu()[blocks:]
    flagged = ((flags[:, 0] | flags[:, 8]) != 0).nonzero().flatten().tolist()
    assert flagged == sorted(outlier_rows)
    result = output.cpu().float()
    assert torch.isfinite(result).all()
    for row in sorted({0, 1, 31, 32, 63, 64, 95, *outlier_rows}):
        logical = indices[row, 0].cpu().long()
        logical = logical[(logical >= 0) & (logical < limits[row])]
        physical = tables[0].cpu()[logical // 128].long() * 128 + logical % 128
        reference = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
        assert (result[row] - reference).norm() / reference.norm() < 0.008

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = attend()
    captured_guard = guards[-1]
    # Reuse the same buffers with all guards cleared, then with a different
    # guarded query and a shorter live prefix. Padding must never cause replay.
    for live, bad in [(96, ()), (48, (1,))]:
        changed = original.clone()
        for row in bad:
            changed[row, outlier_head, 0] = -1024
        if live < 96:
            changed[live:] = float("nan")
        query.copy_(changed.npu())
        starts.copy_(torch.tensor([0, live], dtype=torch.int32, device="npu"))
        graph.replay()
        torch.npu.synchronize()
        flags = captured_guard.view(torch.int32).cpu()[blocks : blocks + live]
        assert ((flags[:, 0] | flags[:, 8]) != 0).nonzero().flatten().tolist() == list(bad)
        expected = attend()
        torch.testing.assert_close(captured, expected, rtol=0.008, atol=0.001)
        assert torch.isfinite(captured).all()
        assert torch.count_nonzero(captured[live:]) == 0
