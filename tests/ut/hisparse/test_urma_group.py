# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise the device-specific dispatch inside Core's real group staging loop."""

from contextlib import nullcontext
from inspect import signature
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.hisparse.runtime import HiSparseRuntime

from vllm_ascend.hisparse import urma_group, urma_prefetch, urma_sync
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps


@pytest.fixture
def group_case(monkeypatch):
    copy_stream = MagicMock()
    compute_stream = Mock()
    calls = []
    pool = SimpleNamespace(zero_size=4096)
    mapping = SimpleNamespace(_urma_pool=pool)
    counts = MagicMock()
    rows = MagicMock()
    rows.numel.return_value = 128
    group = SimpleNamespace(
        copy_stream=copy_stream,
        logical_topk_ready=None,
        shared_topk=SimpleNamespace(swap_host_physical_rows=rows, swap_device_physical_rows=rows, swap_counts=counts),
    )
    backend = SimpleNamespace(is_current_stream_capturing=lambda: True)
    caches = []
    for index in range(4):
        ops = HiSparseNPUOps(mapping)
        ops._gather = Mock(side_effect=lambda *args, index=index: calls.append(("gather", index)))
        runtime = SimpleNamespace(
            index_group=group,
            backend=backend,
            cache_ops=ops,
            host_cache=Mock(),
            hot=SimpleNamespace(cache=Mock()),
            device="npu:0",
            kv_dtype=torch.float8_e4m3fn,
            _layer_ready_event=Mock(),
        )
        runtime._swap_rows = MethodType(HiSparseRuntime._swap_rows, runtime)
        runtime._layer_ready_event.record.side_effect = lambda stream, index=index: calls.append(
            ("ready", index, stream)
        )
        caches.append(SimpleNamespace(runtime=runtime, draft_layer=False))
    leader_cache = caches[0]
    leader_cache.index_group_caches = caches
    leader_cache.prefetch_decode_group = True
    group.leader = leader_cache.runtime
    group.followers = [cache.runtime for cache in caches[1:]]
    group.leader._resolve_residency = Mock(
        side_effect=lambda **kwargs: calls.append(
            ("resolve", group.leader.cache_ops.urma_group.signed_plan_for(group.leader.cache_ops))
        )
    )
    mode = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    metadata = SimpleNamespace(num_prefills=0, num_decode_tokens=4, num_actual_tokens=4, pcp_has_global_prefill=False)
    monkeypatch.setattr(urma_group, "get_forward_context", lambda: mode)
    monkeypatch.setattr(urma_group, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: compute_stream), raising=False)
    monkeypatch.setattr(urma_group, "_cache_layout", lambda host, hot: (656, 4, 64, 2624))
    monkeypatch.setattr(urma_prefetch, "prepare_prefetch", Mock(return_value=object()))
    for cache in caches:
        urma_group.bind_urma_group(cache.runtime, cache.runtime.cache_ops)

    def publish(leader, followers, source, destination, count, stream):
        assert leader is group.leader and followers == tuple(group.followers)
        assert source is rows.__getitem__.return_value and count is counts.__getitem__.return_value
        calls.append(("publish", stream))
        return SimpleNamespace(wait_layer=lambda index, stream: calls.append(("wait", index, stream)))

    monkeypatch.setattr(urma_prefetch, "prefetch_followers", publish)
    monkeypatch.setattr("torch.accelerator.current_stream", lambda: compute_stream)

    def original_swap_in():
        HiSparseRuntime._resolve_and_stage_group(
            group.leader,
            resident=leader_cache,
            req_id_per_token=None,
            block_table=None,
            logical_topk_indices=None,
            block_size=4,
            return_valid_counts=False,
            shared_rows=slice(0, 4),
            attention_indices_out=None,
            valid_counts_out=None,
            num_valid_rows=None,
        )

    leader_cache.swap_in = original_swap_in
    return SimpleNamespace(
        cache=leader_cache,
        metadata=metadata,
        dispatch=group.leader.cache_ops.urma_group,
        calls=calls,
        compute_stream=compute_stream,
        mode=mode,
        group=group,
    )


@pytest.mark.parametrize("fuse_leader", [False, True])
def test_group_defers_payload_waits_to_follower_attention(group_case, fuse_leader):
    case = group_case
    stream = case.group.copy_stream
    ops = case.group.leader.cache_ops
    ops.leader_plan = torch.full((8, 32), -1, dtype=torch.int32)
    with urma_sync.capture_scope(SimpleNamespace()):
        swap_in, plan = case.dispatch.select_swap_in(case.cache, case.metadata, fuse_leader=fuse_leader)
        if fuse_leader:
            assert plan.shape == (4, 32) and plan.data_ptr() == ops.leader_plan.data_ptr()
        else:
            assert plan is None
        swap_in()
        assert case.dispatch.signed_plan_for(ops) is None
        assert case.calls == [
            ("resolve", plan),
            ("publish", stream),
            *([] if fuse_leader else [("gather", 0)]),
            ("ready", 0, stream),
            ("ready", 1, stream),
            ("ready", 2, stream),
            ("ready", 3, stream),
        ]
        for member in case.cache.index_group_caches:
            HiSparseRuntime.wait_for_staged_swap(member.runtime)
            case.compute_stream.wait_event.assert_called_with(member.runtime._layer_ready_event)
            urma_sync.wait_for_follower(member.runtime.cache_ops)
        assert case.calls[-3:] == [("wait", layer, case.compute_stream) for layer in range(3)]
    # A standalone gather from the same binding has no active group ticket.
    case.group.followers[0]._swap_rows(slice(0, 1))
    assert case.calls[-1] == ("gather", 1)


@pytest.mark.parametrize("fuse_leader", [False, True])
def test_resolver_preserves_compact_outputs_alongside_signed_plan(fuse_leader):
    ops = HiSparseNPUOps(None)
    compact = tuple(torch.empty((4, 32), dtype=torch.int32) for _ in range(2))
    counts = torch.empty(4, dtype=torch.int32)
    plan = torch.empty_like(compact[0]) if fuse_leader else None
    ops.urma_group = SimpleNamespace(signed_plan_for=lambda _: plan)
    arguments = dict.fromkeys(signature(ops.hisparse_resolve_residency).parameters)
    arguments.update(
        global_indices=compact[0],
        host_cache=torch.empty((128, 656)),
        hot_cache=torch.empty((1, 128, 656)),
        swap_host_physical_rows=compact[0],
        swap_device_physical_rows=compact[1],
        swap_counts=counts,
    )
    launch = Mock()
    workspace = SimpleNamespace(
        first_refs=torch.empty(4 * 32, dtype=torch.int32),
        errors=torch.empty(4, 8),
        native=SimpleNamespace(hisparse_resolve_residency=launch),
    )
    ops._resolve(workspace, arguments)
    args, kwargs = launch.call_args
    assert all(actual is expected for actual, expected in zip(args[14:18], (*compact, counts, plan), strict=True))
    assert kwargs == ({"signed_plan": True} if fuse_leader else {})


@pytest.mark.parametrize(
    "condition",
    [
        "eager",
        "piecewise",
        "warmup",
        "unarmed",
        "mixed",
        "remote_prefill",
        "draft",
        "short",
        "stale_binding",
        "no_group",
    ],
)
def test_ineligible_batch_keeps_original_swap(group_case, condition):
    case = group_case
    if condition == "eager":
        case.mode.cudagraph_runtime_mode = CUDAGraphMode.NONE
    elif condition == "piecewise":
        case.mode.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    elif condition == "warmup":
        case.group.leader.backend.is_current_stream_capturing = lambda: False
    elif condition == "mixed":
        case.metadata.num_prefills = 1
    elif condition == "remote_prefill":
        case.metadata.pcp_has_global_prefill = True
    elif condition == "draft":
        case.cache.index_group_caches[2].draft_layer = True
    elif condition == "short":
        case.group.followers.pop()
    elif condition == "stale_binding":
        case.group.followers[1].cache_ops.urma_group = None
    elif condition == "no_group":
        case.cache.prefetch_decode_group = False
    scope = nullcontext() if condition == "unarmed" else urma_sync.capture_scope(SimpleNamespace())
    with scope:
        assert case.dispatch.select_swap_in(case.cache, case.metadata, fuse_leader=True) == (case.cache.swap_in, None)


def test_partial_group_capture_raises_and_resets_context(group_case):
    case = group_case
    case.cache.swap_in = lambda: case.group.leader._swap_rows(slice(0, 4))
    with (
        urma_sync.capture_scope(SimpleNamespace()),
        pytest.raises(RuntimeError, match="before all followers were staged"),
    ):
        swap_in, _ = case.dispatch.select_swap_in(case.cache, case.metadata)
        swap_in()
    case.group.followers[0]._swap_rows(slice(0, 4))
    assert case.calls[-1] == ("gather", 1)


def test_foreign_arena_cannot_join_the_group(group_case):
    case = group_case
    follower = case.group.followers[1]
    ops = HiSparseNPUOps(SimpleNamespace(_urma_pool=SimpleNamespace(zero_size=4096)))
    urma_group.bind_urma_group(follower, ops)
    follower.cache_ops = ops
    assert ops.urma_group is None
    with urma_sync.capture_scope(SimpleNamespace()):
        assert case.dispatch.select_swap_in(case.cache, case.metadata) == (case.cache.swap_in, None)


def test_index_groups_reuse_a_single_stream_outside_the_default_pool(monkeypatch):
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    logical = torch.empty((32, 128), dtype=torch.int32)
    builder = SimpleNamespace(logical_topk_indices=logical, max_decode_rows=32, current_group=None)
    allocate = Mock()
    calls = []

    class ComputeStream:
        stream_id = 2

        @property
        def npu_stream(self):
            calls.append("submit queued record")
            return 2

    class Stream:
        stream_id = 1

        def __init__(self, **kwargs):
            self.device = kwargs["device"]
            allocate(**kwargs)

        def wait_event(self, event):
            calls.append(("wait", event))

    monkeypatch.setattr(torch, "Stream", Mock(side_effect=AssertionError("default stream allocated")))
    monkeypatch.setattr(torch, "Event", Mock(side_effect=object))
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Stream=Stream, current_stream=lambda _: ComputeStream()),
        raising=False,
    )
    monkeypatch.setattr(HiSparseMLAIndexGroup, "register_layer", Mock(return_value=0))
    urma_group.shared_copy_stream.cache_clear()
    try:
        producer = urma_group.shared_copy_stream(logical.device)
        ready = object()
        producer.wait_event(ready)
        assert calls == ["submit queued record", ("wait", ready)]
        for _ in range(19):
            group, _ = urma_group.register_urma_index_layer(
                builder, True, None, row_width=656, kv_cache_dtype="fp8_ds_mla"
            )
            assert group.side_stream is producer
            assert group.physical_topk_indices.shape == (33, 128)
            follower_group, _ = urma_group.register_urma_index_layer(
                builder, False, None, row_width=656, kv_cache_dtype="fp8_ds_mla"
            )
            assert follower_group is group
        allocate.assert_called_once_with(device=logical.device, is_sync_launch=1)
    finally:
        urma_group.shared_copy_stream.cache_clear()


def test_unsupported_hardware_does_not_prepare_transport(group_case, monkeypatch):
    leader = group_case.group.leader
    ops = HiSparseNPUOps(leader.cache_ops.host_mapping)
    monkeypatch.setattr(urma_group, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    prepare = Mock()
    monkeypatch.setattr(urma_prefetch, "prepare_prefetch", prepare)
    urma_group.bind_urma_group(leader, ops)
    assert ops.urma_group is None
    prepare.assert_not_called()
