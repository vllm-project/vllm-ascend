# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for standalone Follower URMA group dispatch."""

import sys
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
            is_group_leader=False,
            cache_ops=type("_Ops", (), {"urma_group": dispatch})(),
        )
        for _ in range(3)
    ]
    group = SimpleNamespace(followers=followers, copy_stream=copy_stream, shared_topk=shared)
    leader = SimpleNamespace(
        is_group_leader=True,
        index_group=group,
        backend=SimpleNamespace(is_current_stream_capturing=lambda: True),
        cache_ops=SimpleNamespace(urma_group=dispatch, urma_prefetch_workspace=object()),
    )
    members = [SimpleNamespace(runtime=runtime, draft_layer=False) for runtime in (leader, *followers)]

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

    cache = SimpleNamespace(runtime=leader, index_group_caches=members)
    if urma_group.vllm_version_is("0.36.0"):
        cache.prefetch_decode_group = True
    else:
        cache.forward = SimpleNamespace(prefetch_decode_group=True)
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
    case, _ = _make_case()
    if condition == "eager":
        case.mode.cudagraph_runtime_mode = CUDAGraphMode.NONE
        case.leader.backend.is_current_stream_capturing = lambda: False
    elif condition == "mixed":
        case.metadata.num_prefills = 1
    elif condition == "too_many_rows":
        case.metadata.num_decode_tokens = case.metadata.num_actual_tokens = 1025
    scope = nullcontext() if condition == "unarmed" else urma_sync.capture_scope(SimpleNamespace())
    with patch.object(urma_group, "get_forward_context", return_value=case.mode), scope:
        entry = urma_group.select_batch_resolver(case.cache, case.metadata)
        assert entry is urma_group.resolve_direct
        assert entry(case.cache, lambda value: value, "physical") == "physical"


@pytest.mark.parametrize("legacy", [True, False], ids=["v0.36.0", "main"])
def test_batch_selection_reads_current_prefetch_flag(legacy):
    with patch.object(urma_group, "vllm_version_is", return_value=legacy):
        case, _ = _make_case()
        with (
            patch.object(urma_group, "get_forward_context", return_value=case.mode),
            urma_sync.capture_scope(SimpleNamespace()),
        ):
            assert urma_group.select_batch_resolver(case.cache, case.metadata) == case.dispatch.resolve_and_wait
            if legacy:
                case.cache.prefetch_decode_group = False
            else:
                case.cache.forward = SimpleNamespace(prefetch_decode_group=False)
            assert urma_group.select_batch_resolver(case.cache, case.metadata) is urma_group.resolve_direct


@pytest.mark.parametrize(("requests", "query_len"), [(4, 1), (2, 2)], ids=["decode", "mtp-verify"])
def test_batch_selection_with_core_cache_handles(requests, query_len):
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    case, _ = _make_case()
    # Let the installed Core publish its own per-batch state, including its storage location.
    members = []
    for runtime in (case.leader, *case.group.followers):
        runtime.begin_forward = lambda: None
        runtime.max_swap_rows = 4
        runtime.eager_host_mirror = False
        members.append(HiSparseCacheHandle(runtime))
    for member in members:
        member.index_group_caches = members

    cache = members[0]
    metadata = SimpleNamespace(**vars(case.metadata), num_reqs=requests, max_query_len=query_len, req_id_per_token=None)
    with (
        patch.object(urma_group, "get_forward_context", return_value=case.mode),
        urma_sync.capture_scope(SimpleNamespace()),
    ):
        for batch in (metadata, None, metadata):
            cache.prepare_group_for_batch(batch)
            expected = urma_group.resolve_direct if batch is None else case.dispatch.resolve_and_wait
            assert urma_group.select_batch_resolver(cache, batch) == expected


def test_group_resolves_then_waits_at_each_consumer():
    case, resolver = _make_case()
    calls: list[tuple[str, object] | tuple[str, int, object]] = []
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
        entry = urma_group.select_batch_resolver(case.cache, case.metadata)
        assert entry(case.cache, resolver) == "physical"
        assert calls == [("prefetch", 3, (4, 8))]

        def resolve_follower(index, *, result):
            calls.append(("resolve", index))
            return result

        for i, member in enumerate(case.cache.index_group_caches[1:]):
            assert entry(member, resolve_follower, i, result=i) == i
            assert calls[-2:] == [("resolve", i), ("wait", ticket.payload_events[i][0])]
        assert len(calls) == 7


def test_batch_selection_is_refreshed_for_mixed_and_unbound_batches():
    case, _ = _make_case()
    with (
        patch.object(urma_group, "get_forward_context", return_value=case.mode),
        urma_sync.capture_scope(SimpleNamespace()),
    ):
        assert urma_group.select_batch_resolver(case.cache, case.metadata) == case.dispatch.resolve_and_wait
        case.metadata.num_prefills = 1
        assert urma_group.select_batch_resolver(case.cache, case.metadata) is urma_group.resolve_direct
        case.metadata.num_prefills = 0
        case.leader.cache_ops = None
        assert urma_group.select_batch_resolver(case.cache, case.metadata) is urma_group.resolve_direct
        assert urma_group.select_batch_resolver(None, None) is urma_group.resolve_direct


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
def test_batch_resolver_rejects_invalid_follower_order(order, match):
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
        entry = urma_group.select_batch_resolver(case.cache, case.metadata)
        entry(case.cache, resolve)

    assert not case.dispatch.gather_follower(case.group.followers[0].cache_ops, None, None, None)


def test_disabled_hisparse_short_circuits_before_runtime_probe():
    disabled = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))
    with patch.object(urma_group, "_aicpu_runtime_error", return_value=None) as probe:
        assert not urma_group.resolve_prefetch_mode(None).enabled
        assert not urma_group.resolve_prefetch_mode(disabled).enabled
        probe.assert_not_called()


def test_non_a5_disables_collocated_prefetch():
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace()),
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        kv_transfer_config=None,
    )
    urma_group._select_prefetch_mode.cache_clear()
    fake_profile = SimpleNamespace(supports=lambda _cap: False)
    try:
        with patch.object(urma_group, "get_current_hardware_profile", return_value=fake_profile):
            assert urma_group.resolve_prefetch_mode(config) is urma_group.PrefetchMode.DISABLED
    finally:
        urma_group._select_prefetch_mode.cache_clear()


def test_shared_runtime_probe_does_not_require_local():
    sdk = SimpleNamespace(
        Scene=SimpleNamespace(SHARED=1),
        Executor=SimpleNamespace(AICPU=1),
        OffloadConfig=object,
        Offload=SimpleNamespace(get_dva=lambda: None, sparse_copy=lambda: None),
    )
    with (
        patch.dict(sys.modules, memfabric_hybrid=SimpleNamespace(offload=sdk)),
        patch.object(urma_group, "get_current_hardware_profile") as profile,
        patch("vllm_ascend.hisparse.urma_prefetch._device_builder"),
    ):
        profile.return_value.supports.return_value = True
        assert urma_group._aicpu_runtime_error() is None
        sdk.Offload.sparse_copy = None
        assert "sparse_copy" in urma_group._aicpu_runtime_error()
        del sdk.Offload.get_dva
        assert "get_dva" in urma_group._aicpu_runtime_error()


def test_sdma_runtime_probe_requires_local_and_a3_capability():
    sdk = SimpleNamespace(
        Scene=SimpleNamespace(LOCAL=1),
        Executor=SimpleNamespace(AICPU=1),
        OffloadConfig=object,
        Offload=SimpleNamespace(get_dva=lambda: None, sparse_copy=lambda: None),
    )
    with (
        patch.dict(sys.modules, memfabric_hybrid=SimpleNamespace(offload=sdk)),
        patch.object(urma_group, "get_current_hardware_profile") as profile,
        patch("vllm_ascend.hisparse.urma_prefetch._device_builder"),
    ):
        profile.return_value.supports.side_effect = (
            lambda cap: cap is urma_group.HardwareCapability.HISPARSE_SDMA_PREFETCH
        )
        assert urma_group._aicpu_runtime_error(sdma=True) is None
        assert "950" in urma_group._aicpu_runtime_error()
        del sdk.Scene.LOCAL
        assert "LOCAL" in urma_group._aicpu_runtime_error(sdma=True)
        profile.return_value.supports.side_effect = lambda cap: False
        assert "A3" in urma_group._aicpu_runtime_error(sdma=True)
