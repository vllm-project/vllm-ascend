# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import torch

from vllm_ascend.hisparse import ascend_hisparse_cache_handle as handles


def test_c8_follower_plan_layout():
    suffix = 8
    rows, topk = 4, 2048
    physical = torch.empty((rows, topk), dtype=torch.int32)
    group = NS(shared_topk=NS(physical_topk_indices=physical))
    workspace = NS(first_refs=torch.arange(rows * (topk + 8), dtype=torch.int32))
    runtime = NS(
        index_group=group,
        device="cpu",
        is_group_leader=False,
        cache_ops=NS(workspace=workspace, overlap_host_cache=torch.empty(1)),
        _step_rows=lambda n: slice(n),
    )
    handle = handles.AscendHiSparseCacheHandle(NS(runtime=runtime, view=NS()), fuse_prefetched_followers=True)
    _, reused, _ = handle.swap_in(torch.zeros(rows, dtype=torch.int32), physical, 128, torch.tensor([rows]))
    assert reused.shape == (rows, topk + suffix)
    assert reused.data_ptr() == workspace.first_refs.data_ptr()
    assert reused[1, 0].item() == topk + suffix
    all_hits, _ = handle.all_hit_inputs(rows)
    assert all_hits.shape == reused.shape
    assert torch.all(all_hits[:, :topk] == -1)
    assert torch.all(all_hits[:, topk:] == 0)
