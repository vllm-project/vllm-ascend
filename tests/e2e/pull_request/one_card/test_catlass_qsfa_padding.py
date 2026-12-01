# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch


def _padding_case(rows):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    rng = torch.Generator().manual_seed(548)
    pages = 24
    q = torch.randn(rows, 64, 576, generator=rng).bfloat16().npu()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    cache = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2).npu()
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(2)]).int().npu()
    indices = torch.randint(0, 2600, (rows, 1, 2048), generator=rng, dtype=torch.int32).npu()
    starts = torch.zeros(3, dtype=torch.int32, device="npu")
    lengths = torch.tensor([3000, 3072], dtype=torch.int32, device="npu")

    def attend(offsets, physical_rows=None):
        extent = rows if physical_rows is None else physical_rows
        return run(
            q[:extent],
            2,
            ori_kv=cache,
            ori_sparse_indices=indices[:extent],
            ori_block_table=table,
            cu_seqlens_q=starts,
            seqused_ori_kv=lengths,
            softmax_scale=0.0625,
            ori_mask_mode=3,
            return_softmax_lse=True,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=offsets,
        )

    return q, indices, starts, lengths, attend


@pytest.mark.parametrize("rows", [8, 57, 2050])
def test_pcp_padding_ignores_poisoned_rows(rows):
    q, indices, starts, _, attend = _padding_case(rows)
    live = rows - 2
    offsets = (0, 2, live)
    starts.copy_(torch.tensor(offsets, dtype=torch.int32, device="npu"))
    q[live:].fill_(float("nan"))
    indices[live:].fill_(torch.iinfo(torch.int32).max)
    expected, expected_lse = attend(offsets, live)
    actual, actual_lse = attend(offsets)
    torch.npu.synchronize()
    torch.testing.assert_close(actual[:live], expected, rtol=0.008, atol=0.002)
    torch.testing.assert_close(actual_lse[:, :live], expected_lse, rtol=0.008, atol=0.002)
    assert torch.count_nonzero(actual[live:]).item() == 0
    assert torch.isneginf(actual_lse[:, live:]).all().item()


@pytest.mark.parametrize("rows", [8, 57])
def test_graph_replay_changes_live_prefix_and_all_padding(rows):
    q, indices, starts, lengths, attend = _padding_case(rows)
    saved_q = q.clone()
    saved_indices = indices.clone()
    captured_offsets = (0, 3, rows - 2)
    starts.copy_(torch.tensor(captured_offsets, dtype=torch.int32, device="npu"))
    attend(captured_offsets)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured, captured_lse = attend(captured_offsets)

    for offsets in ((0, 1, rows), (0, 0, rows - 3), (0, 2, 4), (0, 0, 0), captured_offsets):
        live = offsets[-1]
        q.copy_(saved_q)
        indices.copy_(saved_indices)
        q[live:].fill_(float("nan"))
        indices[live:].fill_(torch.iinfo(torch.int32).max)
        starts.copy_(torch.tensor(offsets, dtype=torch.int32, device="npu"))
        lengths.copy_(torch.tensor([3000 if offsets[1] else 0, 3072 if live else 0], dtype=torch.int32, device="npu"))
        expected, expected_lse = attend(offsets, live)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured[:live], expected, rtol=0.008, atol=0.002)
        torch.testing.assert_close(captured_lse[:, :live], expected_lse, rtol=0.008, atol=0.002)
        assert torch.count_nonzero(captured[live:]).item() == 0
        assert torch.isneginf(captured_lse[:, live:]).all().item()
