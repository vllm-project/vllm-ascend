# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for standalone Follower URMA group dispatch."""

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
    copy_stream = SimpleNamespace(stream_id=7, device=device)
    shared = SimpleNamespace(
        swap_host_physical_rows=torch.zeros((4, 8), dtype=torch.int32),
        swap_device_physical_rows=torch.zeros((4, 8), dtype=torch.int32),
        swap_counts=torch.zeros((4,), dtype=torch.int32),
    )
    followers = [
        SimpleNamespace(
            cache_ops=type("_Ops", (), {"urma_group": dispatch})(),
        )
        for _ in range(3)
    ]
    group = SimpleNamespace(followers=followers, copy_stream=copy_stream, shared_topk=shared)
    leader = SimpleNamespace(
        index_group=group,
        backend=SimpleNamespace(is_current_stream_capturing=lambda: True),
        cache_ops=SimpleNamespace(urma_group=dispatch, urma_prefetch_workspace=object()),
    )
    members = [SimpleNamespace(draft_layer=False) for _ in range(4)]

    def fake_swap_in(*_args, **_kwargs):
        assert not dispatch.gather_follower(leader.cache_ops, None, None, None)
        for f in followers:
            assert dispatch.gather_follower(
                f.cache_ops,
                shared.swap_host_physical_rows,
                shared.swap_device_physical_rows,
                shared.swap_counts,
            )
        return "physical"

    cache = SimpleNamespace(
        runtime=leader,
        prefetch_decode_group=True,
        index_group_caches=members,
    )
    members[0] = cache
    metadata = SimpleNamespace(
        num_prefills=0,
        pcp_has_global_prefill=False,
        num_decode_tokens=4,
        num_actual_tokens=4,
    )
    mode = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    case = SimpleNamespace(dispatch=dispatch, cache=cache, group=group, leader=leader, metadata=metadata, mode=mode)
    return case, fake_swap_in


@pytest.mark.parametrize("condition", ["eager", "mixed", "unarmed", "too_many_rows"])
def test_ineligible_keeps_original(condition):
    case, resolver = _make_case()
    if condition == "eager":
        case.mode.cudagraph_runtime_mode = CUDAGraphMode.NONE
        case.leader.backend.is_current_stream_capturing = lambda: False
    elif condition == "mixed":
        case.metadata.num_prefills = 1
    elif condition == "too_many_rows":
        case.metadata.num_decode_tokens = case.metadata.num_actual_tokens = 1025
    scope = nullcontext() if condition == "unarmed" else urma_sync.capture_scope(SimpleNamespace())
    with patch.object(urma_group, "get_forward_context", return_value=case.mode), scope:
        assert case.dispatch.select_swap_in(case.cache, case.metadata, resolver) is resolver


def test_standalone_select_swap_in_and_gather_follower():
    case, resolver = _make_case()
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
        patch.object(torch, "npu", SimpleNamespace(current_stream=lambda *_: compute), create=True),
        urma_sync.capture_scope(graph),
    ):
        swap_in = case.dispatch.select_swap_in(case.cache, case.metadata, resolver)
        assert swap_in is not resolver
        assert swap_in() == "physical"
        for follower in case.group.followers:
            urma_sync.wait_for_follower(follower.cache_ops)

    assert calls[0] == ("prefetch", 3, (4, 8))
    assert sum(1 for c in calls if c[0] == "wait") == 3


@pytest.mark.parametrize(
    "order,match",
    [
        ((), "expected 3 follower gathers in order, got 0"),
        ((1, 2), "expected 3 follower gathers in order, got 2"),
        ((3, 2), "out-of-order"),
        ((1, 3), "out-of-order"),
        ((1, 1), "out-of-order"),
        ((1, 2, 3, 3), "out-of-order"),
    ],
)
def test_select_swap_in_rejects_invalid_follower_order(order, match):
    case, _ = _make_case()
    shared = case.group.shared_topk

    def resolve():
        for index in order:
            assert case.dispatch.gather_follower(
                case.group.followers[index - 1].cache_ops,
                shared.swap_host_physical_rows,
                shared.swap_device_physical_rows,
                shared.swap_counts,
            ), "Unexpected AIV fallback"

    with (
        patch.object(urma_group, "get_forward_context", return_value=case.mode),
        patch("vllm_ascend.hisparse.urma_prefetch.prefetch_followers"),
        pytest.raises(RuntimeError, match=match),
        urma_sync.capture_scope(SimpleNamespace()),
    ):
        case.dispatch.select_swap_in(case.cache, case.metadata, resolve)()

    assert not case.dispatch.gather_follower(case.group.followers[0].cache_ops, None, None, None)


def test_disabled_hisparse_short_circuits_before_runtime_probe():
    disabled = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))
    with patch.object(urma_group, "_is_urma_runtime_available", return_value=True) as probe:
        assert not urma_group.is_urma_prefetch_available(None)
        assert not urma_group.is_urma_prefetch_available(disabled)
        probe.assert_not_called()


def test_is_urma_prefetch_available_non_a5():
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace()),
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        kv_transfer_config=None,
    )
    urma_group._is_urma_runtime_available.cache_clear()
    fake_profile = SimpleNamespace(supports=lambda _cap: False)
    try:
        with patch.object(urma_group, "get_current_hardware_profile", return_value=fake_profile):
            assert urma_group.is_urma_prefetch_available(config) is False
    finally:
        urma_group._is_urma_runtime_available.cache_clear()
