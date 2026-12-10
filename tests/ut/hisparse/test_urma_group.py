# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for pure Follower URMA group dispatch (standalone & PR #23973 cooperative)."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.hisparse import urma_group, urma_sync


def _make_case():
    dispatch = urma_group.UrmaGroup()
    device = torch.device("cpu")
    class _Stream:
        stream_id = npu_stream = 7
        def __init__(self, d): self.device = d
        def wait_stream(self, _s): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    copy_stream = _Stream(device)
    shared = SimpleNamespace(
        swap_host_physical_rows=torch.zeros((4, 8), dtype=torch.int32),
        swap_device_physical_rows=torch.zeros((4, 8), dtype=torch.int32),
        swap_counts=torch.zeros((4,), dtype=torch.int32),
    )
    followers = [
        SimpleNamespace(
            cache_ops=type("_Ops", (), {"urma_group": dispatch})(),
            _layer_ready_event=SimpleNamespace(record=lambda s: None),
            _swap_staged=False,
        )
        for _ in range(3)
    ]
    group = SimpleNamespace(followers=followers, copy_stream=copy_stream, shared_topk=shared)
    leader = SimpleNamespace(
        index_group=group,
        backend=SimpleNamespace(is_current_stream_capturing=lambda: True),
        cache_ops=SimpleNamespace(urma_group=dispatch, urma_prefetch_resources=object()),
    )
    members = [SimpleNamespace(draft_layer=False) for _ in range(4)]
    cache = SimpleNamespace(
        runtime=leader,
        prefetch_decode_group=True,
        index_group_caches=members,
        swap_in=lambda *a, **kw: "orig",
    )
    members[0] = cache
    metadata = SimpleNamespace(
        num_prefills=0,
        pcp_has_global_prefill=False,
        num_decode_tokens=4,
        num_actual_tokens=4,
    )
    mode = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    return SimpleNamespace(dispatch=dispatch, cache=cache, group=group, leader=leader, metadata=metadata, mode=mode)


@pytest.mark.parametrize("condition", ["eager", "piecewise", "mixed", "draft", "short", "unarmed"])
def test_ineligible_keeps_original(condition):
    case = _make_case()
    if condition == "eager":
        case.mode.cudagraph_runtime_mode = CUDAGraphMode.NONE
        case.leader.backend.is_current_stream_capturing = lambda: False
    elif condition == "piecewise":
        case.mode.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    elif condition == "mixed":
        case.metadata.num_prefills = 1
    elif condition == "draft":
        case.cache.index_group_caches[2].draft_layer = True
    elif condition == "short":
        case.group.followers.pop()
    scope = nullcontext() if condition == "unarmed" else urma_sync.capture_scope(SimpleNamespace())
    with patch.object(urma_group, "get_forward_context", return_value=case.mode), scope:
        assert case.dispatch.select_swap_in(case.cache, case.metadata) is case.cache.swap_in
        assert not case.dispatch.stage_all_followers_urma(case.cache, slice(0, 4), case.metadata)


def test_cooperative_stage_all_followers_urma():
    case = _make_case()
    calls = []
    ticket = urma_sync.LayerWaits(case.group.copy_stream)
    ticket.payload_events = [[SimpleNamespace()], [SimpleNamespace()], [SimpleNamespace()]]
    compute = SimpleNamespace(stream_id=9, device=torch.device("cpu"), wait_event=lambda e: calls.append(("wait", e)))

    def fake_prefetch(leader, followers, src, dst, cnt, stream):
        calls.append(("prefetch", len(followers), src.shape))
        return ticket

    graph = SimpleNamespace()
    with (
        patch.object(urma_group, "get_forward_context", return_value=case.mode),
        patch("vllm_ascend.hisparse.urma_prefetch.prefetch_followers", side_effect=fake_prefetch),
        patch.object(torch, "accelerator", SimpleNamespace(current_stream=lambda: compute), create=True),
        patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: compute), create=True),
        urma_sync.capture_scope(graph),
    ):
        assert case.dispatch.stage_all_followers_urma(case.cache, slice(0, 4), case.metadata)
        for follower in case.group.followers:
            assert follower._swap_staged is True
            assert follower._layer_ready_event is not None
            urma_sync.wait_for_follower(follower.cache_ops)

    assert calls[0] == ("prefetch", 3, (4, 8))
    assert sum(1 for c in calls if c[0] == "wait") == 3
