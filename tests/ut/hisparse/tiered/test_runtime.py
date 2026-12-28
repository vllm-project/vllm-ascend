# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Role-tiered HiSparse data plane on CPU: streams become stand-ins and the
compiled ops record what each stream launches, and in which order."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import vllm.utils.torch_utils as torch_utils
import vllm.v1.hisparse.runtime as hisparse_runtime
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.runtime import HiSparseForwardState, HiSparseRuntime, ResolvedHiSparseConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

import vllm_ascend.hisparse.tiered.runtime as runtime_module
import vllm_ascend.hisparse.tiered.runtime as tiered_runtime
from vllm_ascend.hisparse.backend import AscendHiSparseBackend
from vllm_ascend.hisparse.tiered.runtime import (
    AscendHiSparseCacheHandle,
    AscendHiSparseIndexGroup,
    AscendHiSparseMLAIndexGroup,
    AscendHiSparseRuntime,
    AscendHiSparseSlotInvalidator,
    AscendSparseMLAIndexGroupBuilder,
    assign_residency_classes,
)
from vllm_ascend.hisparse.tiered.spec import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_HOT_SUFFIX,
    HISPARSE_LEADER_CLASS,
    HISPARSE_RESIDENCY_CLASSES,
    AscendHiSparseHotPageSpec,
    AscendHiSparsePageSpec,
)

TOP_K = 4
_BLOCK_SIZE = 64
_ROW_WIDTH = 8
_PAGE_BYTES = _BLOCK_SIZE * _ROW_WIDTH * 4


class _FakeEvent:
    def record(self, stream: Any = None) -> None:
        pass


class _FakeStream:
    """A stream that orders nothing: the recording ops capture the order."""

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def wait_stream(self, other: Any) -> None:
        pass

    def wait_event(self, event: Any) -> None:
        pass


@pytest.fixture
def cpu_streams(monkeypatch):
    """Stand-ins for the streams a CPU host lacks: ``torch.accelerator``
    resolves to the unlinked NPU backend in the CPU UT session, and asking it
    for the current stream aborts the process."""
    compute = _FakeStream()
    monkeypatch.setattr(torch, "Stream", lambda *args, **kwargs: _FakeStream())
    monkeypatch.setattr(torch, "Event", lambda *args, **kwargs: _FakeEvent())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda *args, **kwargs: compute)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch_utils, "current_stream", lambda *args, **kwargs: compute)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    return compute


@pytest.fixture
def recording_backend(cpu_streams, monkeypatch):
    """The Ascend backend with its kernels replaced by the recording ops,
    installed where Core's runtime and the Ascend runtime look it up."""
    backend = _RecordingHiSparseBackend()
    monkeypatch.setattr(hisparse_runtime, "get_hisparse_backend", lambda: backend)
    monkeypatch.setattr(tiered_runtime, "get_hisparse_backend", lambda: backend)
    return backend


class _RecordingCacheOps:
    """Stands in for the compiled HiSparse ops on CPU: a resolver launch fills
    its output rows with a new mark and, when asked for, the valid counts."""

    def __init__(self) -> None:
        # Slot map of each resolved class, in launch order.
        self.resolved_slot_maps: list[int] = []
        # (op, launching stream, slot map or waited-for stream), in order.
        self.timeline: list[tuple[str, str, int | str]] = []
        self.stream = "compute"
        self.marks = 0

    def hisparse_resolve_residency(self, *args: Any) -> None:
        top_k, slot_map = args[3], args[5]
        physical, counts = args[11], args[16]
        self.resolved_slot_maps.append(slot_map.data_ptr())
        self.timeline.append(("resolve", self.stream, slot_map.data_ptr()))
        self.marks += 1
        physical.fill_(self.marks)
        if counts is not None:
            counts.fill_(top_k.shape[1])
        args[17].fill_(-1)
        args[18].fill_(-1)
        args[19].zero_()

    def hisparse_gather_compact(self, *args: Any) -> None:
        self.timeline.append(("gather", self.stream, ""))


def _labelled_copy_stream(stream: torch.Stream, ops: _RecordingCacheOps) -> torch.Stream:
    """A copy stream of the same type that tells the recording ops which stream
    launches what and which stream it waits for; its waits stay real."""
    base = type(stream)

    class _Labelled(base):
        def __enter__(self) -> Any:
            base.__enter__(self)
            ops.stream = "copy"
            return self

        def __exit__(self, *exc: Any) -> Any:
            ops.stream = "compute"
            return base.__exit__(self, *exc)

        def wait_stream(self, other: torch.Stream) -> None:
            ops.timeline.append(("copy waits", "copy", ops.stream))
            base.wait_stream(self, other)

    device = getattr(stream, "device", None)
    return _Labelled(device=device) if device is not None else _Labelled()


class _RecordingHiSparseBackend(AscendHiSparseBackend):
    """Runs the resolve paths on CPU by recording launches, not kernels."""

    def __init__(self) -> None:
        super().__init__()
        self.cache_ops = _RecordingCacheOps()

    def check_available(self) -> None:
        pass

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        return self.cache_ops

    def is_current_stream_capturing(self) -> bool:
        # Host tensors cannot record a stream; the capture branch skips it.
        return True


def _make_cpu_hisparse_runtime(
    backend: _RecordingHiSparseBackend,
    *,
    max_num_reqs: int = 2,
    row_width: int = 8,
    block_size: int = 64,
    top_k: int = TOP_K,
    device_buffer_size: int = 5,
    max_swap_rows: int | None = None,
    index_group: AscendHiSparseIndexGroup | None = None,
    device: str = "cpu",
) -> AscendHiSparseRuntime:
    """A bound runtime on ``device``; the NPU nightly test passes "npu"."""
    runtime = AscendHiSparseRuntime(
        config=ResolvedHiSparseConfig(
            top_k=top_k,
            device_buffer_size=device_buffer_size,
            max_union_rows=device_buffer_size,
        ),
        max_num_reqs=max_num_reqs,
        row_width=row_width,
        kv_dtype=torch.float32,
        device=device,
        max_swap_rows=max_swap_rows,
        index_group=index_group,
    )
    blocks_per_request = cdiv(runtime.hot_buffer_stride, block_size)
    num_blocks = max_num_reqs * blocks_per_request + 1
    runtime.bind_hot_cache(
        torch.zeros(num_blocks * block_size * row_width, dtype=torch.float32, device=device).view(torch.int8),
        byte_offset=0,
        block_stride=block_size * row_width * 4,
        num_blocks=num_blocks,
        block_size=block_size,
        block_table=torch.arange(max_num_reqs * blocks_per_request, dtype=torch.int32, device=device).view(
            max_num_reqs, blocks_per_request
        ),
    )
    runtime.request_state_indices = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
    return runtime


def _resolve_cpu(
    handle: AscendHiSparseCacheHandle,
    logical: torch.Tensor,
    *,
    num_reqs: int,
    block_size: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    return handle.resolve_residency(
        torch.arange(num_reqs, dtype=torch.int32, device=device),
        torch.arange(1, num_reqs + 1, dtype=torch.int32, device=device).view(-1, 1),
        logical,
        block_size=block_size,
        num_valid_rows=torch.tensor([num_reqs], dtype=torch.int32, device=device),
        return_valid_counts=True,
    )


def _role_tiered_layout(
    backend: _RecordingHiSparseBackend,
    hot_class_of: dict[str, str] | None = None,
) -> tuple[KVCacheConfig, dict[str, Any]]:
    """The role-tiered layout of six layers: L0 leads index group A, whose
    followers L1 and L4 reuse its top-k; L2 leads index group B alone; L3
    leads index group C alone; R reads L0's KV across layers.

    Leaders and followers draw their own device and hot groups, and the
    packer fills the leader block with the leaders of both index groups.
    ``hot_class_of`` moves a layer's hot group to the other class.
    """
    roles = {
        "L0": HISPARSE_LEADER_CLASS,
        "L1": HISPARSE_FOLLOWER_CLASS,
        "L2": HISPARSE_LEADER_CLASS,
        "L3": HISPARSE_LEADER_CLASS,
        "L4": HISPARSE_FOLLOWER_CLASS,
    }
    hot_class_of = {**roles, **(hot_class_of or {})}
    forward_context: dict[str, Any] = {}
    for name, role in roles.items():
        # Followers read the top-k that L0's index group produces.
        group = forward_context["L0"].hisparse_cache.runtime.index_group if role == HISPARSE_FOLLOWER_CLASS else None
        runtime = _make_cpu_hisparse_runtime(backend, max_num_reqs=4, max_swap_rows=4, index_group=group)
        forward_context[name] = SimpleNamespace(hisparse_cache=AscendHiSparseCacheHandle(runtime))
    reader = _make_cpu_hisparse_runtime(backend, max_num_reqs=4, max_swap_rows=4)
    forward_context["R"] = SimpleNamespace(
        kv_sharing_target_layer_name="L0", hisparse_cache=AscendHiSparseCacheHandle(reader)
    )

    def page_group(manager, suffix, spec_cls, names, residency_class):
        spec = spec_cls(block_size=_BLOCK_SIZE, page_size=_PAGE_BYTES, residency_class=residency_class)
        return KVCacheGroup(
            kv_cache_specs={f"{name}{suffix}": spec for name in names},
            manager_config=manager,
            block_size=_BLOCK_SIZE,
        )

    host_spec = AttentionSpec(block_size=_BLOCK_SIZE, num_kv_heads=1, head_size=_ROW_WIDTH, dtype=torch.float32)
    kv_cache_groups = [
        KVCacheGroup(
            kv_cache_specs=dict.fromkeys(roles, host_spec),
            manager_config=HiSparseHostManager.config(),
            block_size=_BLOCK_SIZE,
            host_resident=True,
        )
    ]
    for residency_class in HISPARSE_RESIDENCY_CLASSES:
        device_layers = [name for name, role in roles.items() if role == residency_class]
        hot_layers = [name for name, cls in hot_class_of.items() if cls == residency_class]
        kv_cache_groups.append(
            page_group(
                HiSparseDeviceManager.config(),
                HISPARSE_DEVICE_SUFFIX,
                AscendHiSparsePageSpec,
                device_layers,
                residency_class,
            )
        )
        kv_cache_groups.append(
            page_group(
                HiSparseHotManager.config(blocks_per_request=1),
                HISPARSE_HOT_SUFFIX,
                AscendHiSparseHotPageSpec,
                hot_layers,
                residency_class,
            )
        )
    return KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups), forward_context


def test_hisparse_multi_step_resolves_each_row_window(recording_backend):
    """Every step of a multi-step forward resolves its own row window.

    One ``begin_forward`` covers all the steps, so a class resolved for the
    rows of step 0 must not count as resolved for the rows of later steps.
    """
    block_size, num_reqs, query_len, top_k = 64, 2, 3, 4
    runtime = _make_cpu_hisparse_runtime(
        recording_backend,
        device_buffer_size=query_len * top_k,
        max_swap_rows=num_reqs * query_len,
    )
    host = torch.zeros((num_reqs + 1) * block_size, 8)
    runtime.bind_host_cache(host, registered_host_pool=host)
    handle = AscendHiSparseCacheHandle(runtime)
    logical = torch.arange(num_reqs * query_len * top_k, dtype=torch.int32).view(num_reqs, query_len, top_k)

    runtime.begin_forward()
    step_marks = torch.zeros((num_reqs, query_len), dtype=torch.int32)
    valid_counts = torch.zeros((num_reqs, query_len), dtype=torch.int32)
    for step in range(query_len):
        physical, counts = _resolve_cpu(handle, logical[:, step], num_reqs=num_reqs, block_size=block_size)
        step_marks[:, step] = physical[:, 0]
        valid_counts[:, step] = counts

    slot_map = runtime.residency_class.device_global_indices.data_ptr()
    assert recording_backend.cache_ops.resolved_slot_maps == [slot_map] * query_len
    assert (step_marks[:, 1:] != step_marks[:, :-1]).all()
    torch.testing.assert_close(valid_counts, torch.full_like(valid_counts, top_k))


@pytest.mark.parametrize("prefetch_decode_group", [True, False])
def test_hisparse_follower_class_resolves_with_valid_counts(recording_backend, prefetch_decode_group):
    """A follower class resolved on the follower's behalf still produces the
    valid counts the follower's attention asks for.

    With the group prefetch the leader resolves the follower class ahead of
    it on the copy stream; a mixed batch has the follower resolve its own
    class. Either way the resolver must be asked for the counts.
    """
    block_size, num_reqs, top_k = 64, 2, 4
    leader = _make_cpu_hisparse_runtime(recording_backend, device_buffer_size=top_k, max_swap_rows=num_reqs)
    follower = _make_cpu_hisparse_runtime(
        recording_backend, device_buffer_size=top_k, max_swap_rows=num_reqs, index_group=leader.index_group
    )
    leader.assign_residency_class(leader.create_residency_class(HISPARSE_LEADER_CLASS))
    follower.assign_residency_class(leader.create_residency_class(HISPARSE_FOLLOWER_CLASS))
    host = torch.zeros((num_reqs + 1) * block_size, 8)
    leader.bind_host_cache(host, registered_host_pool=host)
    follower.bind_host_cache(host.clone(), registered_host_pool=host)
    leader_handle = AscendHiSparseCacheHandle(leader)
    # Core keeps the per-forward answers on the handle's forward state.
    leader_handle._forwards[None] = HiSparseForwardState(
        decode_batch=prefetch_decode_group, prefetch_decode_group=prefetch_decode_group
    )
    follower_handle = AscendHiSparseCacheHandle(follower)
    logical = torch.arange(num_reqs * top_k, dtype=torch.int32).view(num_reqs, top_k)

    leader.begin_forward()
    _resolve_cpu(leader_handle, logical, num_reqs=num_reqs, block_size=block_size)
    _, follower_counts = _resolve_cpu(follower_handle, logical, num_reqs=num_reqs, block_size=block_size)

    slot_maps = [cls.device_global_indices.data_ptr() for cls in (leader.residency_class, follower.residency_class)]
    assert recording_backend.cache_ops.resolved_slot_maps == slot_maps
    torch.testing.assert_close(follower_counts, torch.full_like(follower_counts, top_k))


@pytest.mark.parametrize("prefetch_decode_group", [True, False])
def test_hisparse_overlap_launches_followers_after_the_leaders_gather(recording_backend, prefetch_decode_group):
    """With the overlap, the copy stream launches the follower resolves only
    after the leader's resolver and gather.

    The resolver takes every vector core while it runs. A follower resolver
    started beside the leader's resolver holds back the small kernels the
    leader's op queues behind it, which cost more per step than the overlap
    saves. Without the overlap the resolves run in sequence on the compute
    stream and only the gathers move to the copy stream.
    """
    block_size, num_reqs, top_k = 64, 2, 4
    leader = _make_cpu_hisparse_runtime(recording_backend, device_buffer_size=top_k, max_swap_rows=num_reqs)
    follower = _make_cpu_hisparse_runtime(
        recording_backend,
        device_buffer_size=top_k,
        max_swap_rows=num_reqs,
        index_group=leader.index_group,
    )
    group = leader.index_group
    group.copy_stream = _labelled_copy_stream(group.copy_stream, recording_backend.cache_ops)
    leader.assign_residency_class(leader.create_residency_class(HISPARSE_LEADER_CLASS))
    follower.assign_residency_class(leader.create_residency_class(HISPARSE_FOLLOWER_CLASS))
    host = torch.zeros((num_reqs + 1) * block_size, 8)
    leader.bind_host_cache(host, registered_host_pool=host)
    follower.bind_host_cache(host.clone(), registered_host_pool=host)
    leader_handle = AscendHiSparseCacheHandle(leader)
    # Core keeps the per-forward answers on the handle's forward state.
    leader_handle._forwards[None] = HiSparseForwardState(
        decode_batch=prefetch_decode_group, prefetch_decode_group=prefetch_decode_group
    )
    follower_handle = AscendHiSparseCacheHandle(follower)
    logical = torch.arange(num_reqs * top_k, dtype=torch.int32).view(num_reqs, top_k)
    classes = {
        cls.device_global_indices.data_ptr(): name
        for cls, name in (
            (leader.residency_class, "leader"),
            (follower.residency_class, "follower"),
        )
    }

    def run() -> list[tuple[str, str, str]]:
        recording_backend.cache_ops.timeline.clear()
        leader.begin_forward()
        follower.begin_forward()
        _resolve_cpu(leader_handle, logical, num_reqs=num_reqs, block_size=block_size)
        _resolve_cpu(follower_handle, logical, num_reqs=num_reqs, block_size=block_size)
        return [
            (op, stream, classes.get(detail, detail) if op == "resolve" else detail)
            for op, stream, detail in recording_backend.cache_ops.timeline
        ]

    if not prefetch_decode_group:
        # A mixed batch: each layer resolves its own class on the compute
        # stream and gathers it on the copy stream.
        assert run() == [
            ("resolve", "compute", "leader"),
            ("copy waits", "copy", "compute"),
            ("gather", "copy", ""),
            ("resolve", "compute", "follower"),
            ("copy waits", "copy", "compute"),
            ("gather", "copy", ""),
        ]
        return
    assert run() == [
        ("copy waits", "copy", "compute"),  # stage the top-k
        ("resolve", "compute", "leader"),
        ("gather", "compute", ""),  # the leader's own gather
        ("copy waits", "copy", "compute"),  # the followers wait for that
        ("resolve", "copy", "follower"),
        ("gather", "copy", ""),
    ]


def test_assign_residency_classes_shares_a_class_per_index_group_and_device_group(recording_backend):
    """The layers of one index group in one device group share one class; the
    leaders of other index groups packed into that device group get classes
    of their own with the same name. A KV-sharing reader tracks rows in its
    target's class."""
    kv_cache_config, forward_context = _role_tiered_layout(recording_backend)
    l0, l1, l2, l3, l4, reader = (
        forward_context[name].hisparse_cache.runtime for name in ("L0", "L1", "L2", "L3", "L4", "R")
    )

    assign_residency_classes(kv_cache_config, forward_context)

    leader_class, follower_class = l0.residency_class, l1.residency_class
    # Group A's followers share the class of their device group.
    assert l4.residency_class is follower_class
    assert follower_class.name == HISPARSE_FOLLOWER_CLASS
    assert follower_class.members == [l1, l4]
    assert follower_class.representative is l1
    # The leaders of groups A and B share a device group, not a class.
    assert l2.residency_class is not leader_class
    assert {leader_class.name, l2.residency_class.name} == {HISPARSE_LEADER_CLASS}
    assert l2.residency_class.members == [l2]
    # A third index group's leader packed into the same block has a class of its own.
    assert l3.residency_class is not leader_class and l3.residency_class is not l2.residency_class
    assert l3.residency_class.name == HISPARSE_LEADER_CLASS
    # The reader tracks rows in its target's class.
    assert reader.residency_class is leader_class
    assert reader.kv_sharing_reader
    assert set(leader_class.members) == {l0, reader}


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        # A hot group of the other class would gather its rows against the
        # block table of another class.
        ("hot_group", "disagree on the residency class of L2"),
        # A model that built its index group with Core's builder would resolve
        # both classes through one slot map.
        ("core_runtime", "needs the Ascend one"),
    ],
)
def test_assign_residency_classes_rejects_inconsistent_layers(recording_backend, broken, message):
    kw = {"hot_class_of": {"L2": HISPARSE_FOLLOWER_CLASS}} if broken == "hot_group" else {}
    kv_cache_config, forward_context = _role_tiered_layout(recording_backend, **kw)
    if broken == "core_runtime":
        forward_context["L2"] = SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=SimpleNamespace()))

    with pytest.raises(RuntimeError, match=message):
        assign_residency_classes(kv_cache_config, forward_context)


@pytest.mark.skipif(not torch.npu.is_available(), reason="register_layer initializes the NPU runtime")
def test_the_models_builder_keeps_sharing_layers_when_it_becomes_the_ascend_builder(recording_backend, monkeypatch):
    """The model hands every layer the same builder, and a layer that reuses the
    top-k joins the group the previous layer opened on it. The Ascend impl
    re-classes that object; the sharing must survive, with the group building
    the Ascend runtime instead of Core's."""
    from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

    monkeypatch.setattr(tiered_runtime, "current_platform", SimpleNamespace(device_type="cpu"))
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(
            hisparse_config=SimpleNamespace(device_buffer_size=TOP_K, eager_host_mirror=True)
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        speculative_config=None,
        model_config=SimpleNamespace(),
        additional_config={},
    )
    builder = SparseMLAIndexGroupBuilder(torch.empty((8, TOP_K), dtype=torch.int32))
    builder.__class__ = AscendSparseMLAIndexGroupBuilder

    group, leader_index = builder.register_layer(True, vllm_config, row_width=_ROW_WIDTH, kv_cache_dtype="float32")
    _, follower_index = builder.register_layer(False, vllm_config, row_width=_ROW_WIDTH, kv_cache_dtype="float32")

    assert (leader_index, follower_index) == (0, 1)
    assert isinstance(group, AscendHiSparseMLAIndexGroup)
    leader, follower = (cache.runtime for cache in group.caches)
    assert leader.is_group_leader and follower.index_group is leader.index_group
    assert leader.index_group.followers == [follower]
    # One class serves the whole index group until the caches are bound.
    assert leader.residency_class is follower.residency_class


def test_slot_invalidator_drops_every_residency_class(recording_backend, monkeypatch):
    """Core's invalidator hands the kernel the index-group leaders' slot maps.
    With follower classes every class owns a slot map, so the Ascend one
    hands the kernel one table over all of the group's classes."""
    monkeypatch.setattr(
        runtime_module,
        "async_tensor_h2d",
        lambda values, device, dtype: torch.tensor(values, dtype=dtype, device=device),
    )
    leader = _make_cpu_hisparse_runtime(recording_backend)
    follower = _make_cpu_hisparse_runtime(recording_backend, index_group=leader.index_group)
    leader.assign_residency_class(leader.create_residency_class(HISPARSE_LEADER_CLASS))
    follower.assign_residency_class(leader.create_residency_class(HISPARSE_FOLLOWER_CLASS))
    calls: list[tuple] = []
    leader.cache_ops = SimpleNamespace(hisparse_invalidate_written_slots=lambda *args: calls.append(args))
    state_indices = torch.arange(leader.max_num_reqs, dtype=torch.int64)

    AscendHiSparseSlotInvalidator(state_indices)([leader], torch.tensor([3, 4]), torch.tensor([0, 1]))

    assert len(calls) == 1
    group_table, table_states, req_ids, slots = calls[0][:4]
    assert table_states is state_indices
    assert req_ids.tolist() == [0, 1] and slots.tolist() == [3, 4]
    expected = sorted(
        table.data_ptr()
        for table in (
            leader.residency_class.device_global_indices,
            follower.residency_class.device_global_indices,
        )
    )
    assert sorted(group_table.tolist()) == expected


def test_resolver_core_mode_follows_the_residency_class():
    """Core's runtime runs the all-core wave; a follower class one AIV per
    request group; a leader class the wave on few blocks, since its pages stay
    on the device and the launch is what the device-hit exit costs."""
    from vllm_ascend.hisparse.backend import resolver_core_mode

    assert resolver_core_mode(SimpleNamespace()) == 0
    assert resolver_core_mode(SimpleNamespace(residency_class_name="leader")) == 2
    assert resolver_core_mode(SimpleNamespace(residency_class_name="follower")) == 1
