# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm_ascend.distributed.expert_transfer import expert_offload_manager as mod
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import prepare_batch


class Task:
    def __init__(self, action, dependencies):
        self.action, self.dependencies, self.done = action, dependencies, False

    def run(self, visiting=()):
        assert self not in visiting, "cyclic stream dependency"
        if not self.done:
            for task in self.dependencies:
                task.run((*visiting, self))
            self.action()
            self.done = True

    def depends_on(self, other):
        return other in self.dependencies or any(task.depends_on(other) for task in self.dependencies)


class Stream:
    def __init__(self, name, calls):
        self.name, self.calls, self.tail = name, calls, None

    def submit(self, action=lambda: None, dependencies=()):
        self.tail = Task(action, (*dependencies, *((self.tail,) if self.tail else ())))
        return self.tail

    def wait_stream(self, other):
        self.calls.append((self.name, "wait", other.name))
        self.submit(dependencies=(other.tail,) if other.tail else ())

    def record_event(self):
        return self.submit()

    def wait_event(self, event):
        self.submit(dependencies=(event,))

    def synchronize(self):
        self.calls.append((self.name, "sync"))
        if self.tail:
            self.tail.run()


def make_pool(monkeypatch, layers=4, *, wrap_prefetch=False):
    calls: list[tuple[str, str] | tuple[str, str, str | int]] = []
    compute, load = Stream("compute", calls), Stream("load", calls)
    manager = mod.ExpertOffloadManager()
    pool = manager.full_pool
    pool.wrap_prefetch = wrap_prefetch
    state = SimpleNamespace(compute=compute, fail=None, copies={}, capturing=False)
    bindings = [
        SimpleNamespace(
            layer_name=str(i),
            device=SimpleNamespace(type="npu"),
            manager=manager,
            adapter=i,
            host_store=None,
            resident={},
            slot_to_expert=(0,),
            num_experts=4,
        )
        for i in range(layers)
    ]
    pool.bindings = bindings
    pool.buffers = [{"layer": None} for _ in range(2)]
    pool.tensors = pool.buffers[0]
    pool.owners = [None] * len(pool.buffers)
    pool.load_stream = load

    def copy(adapter, store, destination, loads, device, *, stream=None, **kwargs):
        synchronize = stream is None
        stream = stream or state.compute
        calls.append((stream.name, "copy", adapter))
        state.copies[adapter] = stream.submit(lambda: destination.update(layer=adapter))
        if synchronize or state.fail == adapter:
            stream.synchronize()
        if state.fail == adapter:
            raise RuntimeError("copy failed")

    def synchronize(device):
        calls.append(("graph", "sync"))
        compute.synchronize()
        load.synchronize()

    monkeypatch.setattr(
        mod.torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda _: state.compute,
            is_current_stream_capturing=lambda: state.capturing,
            synchronize=synchronize,
            Stream=lambda **kwargs: load,
        ),
        raising=False,
    )
    monkeypatch.setattr(mod.TorchExpertTransfer, "copy_experts", copy)
    return manager, pool, bindings, state, load, calls


def submit_compute(pool, binding, state):
    weights, _ = pool.load_layer(binding)

    def read():
        assert weights["layer"] == binding.adapter, "buffer overwritten before computation finished"

    task = state.compute.submit(read)
    pool.finish_layer(binding)
    return task


@pytest.mark.parametrize("load_first", [False, True])
def test_prefetch_overlaps_compute_and_preserves_weights(monkeypatch, load_first):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch)
    addresses = list(map(id, pool.buffers))
    for _ in range(2):
        for index, binding in enumerate(bindings):
            compute = submit_compute(pool, binding, state)
            if index + 1 < len(bindings):
                following_copy = state.copies[index + 1]
                assert not following_copy.depends_on(compute)
                assert not compute.depends_on(following_copy)
        streams = (load, state.compute) if load_first else (state.compute, load)
        for stream in streams:
            stream.synchronize()
    assert list(map(id, pool.buffers)) == addresses
    assert sum(call[:2] == ("compute", "copy") for call in calls) == 2


@pytest.mark.parametrize("layers", [3, 4])
def test_wrap_prefetch_overlaps_both_sides_of_batch_boundary(monkeypatch, layers):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch, layers, wrap_prefetch=True)
    addresses = list(map(id, pool.buffers))
    submit_compute(pool, bindings[0], state)
    for _ in range(2):
        for binding in bindings[1:]:
            last = submit_compute(pool, binding, state)
        head, second = state.copies[0], state.copies[1]
        assert not last.depends_on(head) and not head.depends_on(last)
        assert second.depends_on(last)
        first = submit_compute(pool, bindings[0], state)
        assert first.depends_on(head)
        assert not first.depends_on(second) and not second.depends_on(first)
        assert state.copies[1] is second
    load.synchronize()
    state.compute.synchronize()
    assert list(map(id, pool.buffers)) == addresses
    assert [call for call in calls if call[:2] == ("compute", "copy")] == [("compute", "copy", 0)]


@pytest.mark.parametrize("graph", [False, True])
def test_wrap_prefetch_drains_before_resident_changes(monkeypatch, graph):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch, wrap_prefetch=True)
    for binding in bindings:
        submit_compute(pool, binding, state)
    assert not state.copies[1].done
    if graph:
        manager.graph_streams.add(object())
        # A prompt tail can run a decode graph while has_prefill is still true.
        manager.run_fullgraph(lambda: None)
        state.capturing = True
        pool.finish_layer(bindings[-1])
        state.capturing = False
    else:
        manager.has_prefill = False
        for binding in bindings:
            submit_compute(pool, binding, state)
    assert state.copies[1].done and not pool.inflight
    assert calls.count(("load", "sync")) == 1
    manager.has_prefill = True
    for binding in bindings:
        submit_compute(pool, binding, state)
    load.synchronize()
    state.compute.synchronize()


@pytest.mark.parametrize("failed_head", [0, 1])
def test_wrap_failure_invalidates_destination_and_allows_retry(monkeypatch, failed_head):
    _, pool, bindings, state, load, _ = make_pool(monkeypatch, layers=3, wrap_prefetch=True)
    for binding in bindings[:-1]:
        submit_compute(pool, binding, state)
    state.fail = failed_head
    with pytest.raises(RuntimeError, match="copy failed"):
        submit_compute(pool, bindings[-1], state)
    assert pool.owners[1 - failed_head] is None
    state.fail = None
    for binding in bindings:
        submit_compute(pool, binding, state)
    load.synchronize()
    state.compute.synchronize()


@pytest.mark.parametrize("fail", [False, True])
def test_last_moe_releases_its_buffer_only_after_success(monkeypatch, load_hook_class, fail):
    _, pool, bindings, state, load, _ = make_pool(monkeypatch, layers=3, wrap_prefetch=True)
    for binding in bindings[:-1]:
        submit_compute(pool, binding, state)
    tail = bindings[-1]
    tail.prepare = lambda layer, ids, weights: (pool.load_layer(tail)[0], ids, weights, "offload")
    context = SimpleNamespace(moe_comm_method="original")

    class Reader:
        def apply(self, layer, **kwargs):
            def read():
                assert layer["layer"] == tail.adapter

            task = state.compute.submit(read)
            if fail:
                raise RuntimeError("partial MoE")
            return task

    method = load_hook_class(
        "vllm_ascend/distributed/expert_transfer/expert_offload_method.py",
        "ExpertOffloadMoEMethod",
        {"apply"},
        Reader,
        {"_EXTRA_CTX": context},
    )()
    layer = SimpleNamespace(_expert_offload_binding=tail)
    if fail:
        with pytest.raises(RuntimeError, match="partial MoE"):
            method.apply(layer, None, None, None)
        assert pool.owners[0] is tail
    else:
        reader = method.apply(layer, None, None, None)
        assert state.copies[1].depends_on(reader)
    assert context.moe_comm_method == "original"
    submit_compute(pool, bindings[0], state)
    load.synchronize()
    state.compute.synchronize()


@pytest.mark.parametrize("switch_stream", [False, True])
@pytest.mark.parametrize("wrap_prefetch", [False, True])
def test_interrupted_order_and_partial_compute_are_fenced(monkeypatch, switch_stream, wrap_prefetch):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch, wrap_prefetch=wrap_prefetch)
    submit_compute(pool, bindings[0], state)
    # Simulate an interrupted MoE order and a possible compute stream change.
    if switch_stream:
        state.compute = Stream("replacement", calls)
    for index in (3, 0, 1, 2):
        submit_compute(pool, bindings[index], state)
    load.synchronize()
    state.compute.synchronize()


@pytest.mark.parametrize("captured_graph", [False, True])
def test_decode_drains_once_before_resident_updates(monkeypatch, captured_graph):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch)
    if captured_graph:
        manager.graph_streams.add(object())
        manager.capture(lambda: None)
        pool.load_layer(bindings[0])  # Resolve capture callbacks before measuring eager steps.
        calls.clear()
        manager.has_prefill = True
    submit_compute(pool, bindings[0], state)
    assert not state.copies[1].done
    runner = SimpleNamespace(
        model=SimpleNamespace(_expert_offload_manager=manager),
        model_state=SimpleNamespace(kvpp_is_dummy_run=False),
    )
    for _ in range(3):
        prepare_batch(runner, SimpleNamespace(has_prefill=False))
        for binding in bindings:
            submit_compute(pool, binding, state)
    assert state.copies[1].done
    assert not pool.inflight
    assert calls.count(("load", "sync")) == 1
    assert ("graph", "sync") not in calls
    state.compute.synchronize()


def test_prompt_tail_full_replay_drains_and_fences_before_pool_miss(monkeypatch):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch)
    manager.graph_streams.add(object())
    runner = SimpleNamespace(
        model=SimpleNamespace(_expert_offload_manager=manager),
        model_state=SimpleNamespace(kvpp_is_dummy_run=False),
    )
    prepare_batch(runner, SimpleNamespace(has_prefill=True, decode_graph_eligible=True))
    submit_compute(pool, bindings[0], state)
    assert not state.copies[1].done

    def replay(desc):
        assert manager.has_prefill and not pool.inflight and state.copies[1].done
        assert pool.graph_residency_pending
        state.compute.submit(lambda: setattr(bindings[2], "slot_to_expert", (2,)))
        return desc

    graph = SimpleNamespace(
        device=bindings[0].device, _capture_descs={}, _candidates={}, capture=lambda: None, run_fullgraph=replay
    )
    manager.prepare_graph_capture(graph, lambda: True)
    assert graph.run_fullgraph("prompt-tail") == "prompt-tail"
    assert bindings[2].slot_to_expert == (0,)  # Replay callback is still pending.
    copy = mod.TorchExpertTransfer.copy_experts

    def checked_copy(*args, **kwargs):
        if args[0] == 2:
            assert kwargs["resident_loads"] == ((0, 2),), "planned from stale graph residency"
        return copy(*args, **kwargs)

    monkeypatch.setattr(mod.TorchExpertTransfer, "copy_experts", checked_copy)
    submit_compute(pool, bindings[2], state)  # Evict layer 0 from the first buffer.
    load.synchronize()
    state.compute.synchronize()
    assert calls.count(("graph", "sync")) == 1


def test_graph_decode_returns_to_prefetch_with_one_fence(monkeypatch):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch)
    manager.graph_streams.add(object())
    for _ in range(2):
        manager.has_prefill = False
        manager.run_fullgraph(lambda: None)
        manager.has_prefill = True
        for binding in bindings:
            submit_compute(pool, binding, state)
        load.synchronize()
        state.compute.synchronize()
    assert calls.count(("graph", "sync")) == 2
    assert sum(call[:2] == ("load", "copy") for call in calls) == 6


def test_failed_graph_fence_retries_before_reusing_cached_weights(monkeypatch):
    manager, pool, bindings, state, _, calls = make_pool(monkeypatch, layers=1)
    submit_compute(pool, bindings[0], state)
    manager.graph_streams.add(object())
    manager.has_prefill = False
    manager.run_fullgraph(lambda: None)
    manager.has_prefill = True
    synchronize = mod.torch.npu.synchronize

    def fail(device):
        raise RuntimeError("graph fence failed")

    monkeypatch.setattr(mod.torch.npu, "synchronize", fail)
    with pytest.raises(RuntimeError, match="graph fence failed"):
        pool.load_layer(bindings[0])
    assert pool.graph_residency_pending
    monkeypatch.setattr(mod.torch.npu, "synchronize", synchronize)
    submit_compute(pool, bindings[0], state)
    assert not pool.graph_residency_pending
    assert calls.count(("compute", "copy", 0)) == 1


def test_failed_prefetch_invalidates_buffer_and_can_retry(monkeypatch):
    manager, pool, bindings, state, load, _ = make_pool(monkeypatch)
    state.fail = 1
    with pytest.raises(RuntimeError, match="copy failed"):
        pool.load_layer(bindings[0])
    assert pool.owners[1] is None
    manager.has_prefill = False
    assert not pool.inflight
    manager.has_prefill = True
    state.fail = None
    for binding in bindings:
        submit_compute(pool, binding, state)
    load.synchronize()
    state.compute.synchronize()


@pytest.mark.parametrize("wrap_prefetch", [False, True])
def test_single_layer_keeps_two_buffers_without_prefetch(monkeypatch, wrap_prefetch):
    _, pool, bindings, state, _, calls = make_pool(monkeypatch, layers=1, wrap_prefetch=wrap_prefetch)
    for _ in range(2):
        submit_compute(pool, bindings[0], state)
    state.compute.synchronize()
    assert calls.count(("compute", "copy", 0)) == 1
    assert not pool.inflight
    assert len(pool.buffers) == 2
    assert not any(call[:2] == ("load", "copy") for call in calls)


def test_two_layers_need_no_wrap_copies(monkeypatch):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch, layers=2, wrap_prefetch=True)
    for _ in range(2):
        for binding in bindings:
            submit_compute(pool, binding, state)
    load.synchronize()
    state.compute.synchronize()
    assert [call for call in calls if call[1] == "copy"] == [("compute", "copy", 0), ("load", "copy", 1)]


@pytest.mark.parametrize("layers", [1, 2, 4])
@pytest.mark.parametrize("device_type", ["cpu", "npu"])
def test_native_allocation_always_uses_two_buffers(monkeypatch, layers, device_type):
    _, _, bindings, _, load, _ = make_pool(monkeypatch, layers=layers)
    pool = mod.FullExpertPool()
    for binding in bindings:
        binding.device = SimpleNamespace(type=device_type)
        binding.adapter = SimpleNamespace(allocate_weights=lambda *args: {"layer": None})
    monkeypatch.setattr(pool, "_expert_layout", lambda _: None)
    monkeypatch.setattr(mod.torch.npu, "Stream", lambda **kwargs: load, raising=False)
    pool.allocate(bindings)
    assert len(pool.buffers) == 2
    assert len({id(buffer) for buffer in pool.buffers}) == 2
    assert (pool.load_stream is not None) == (device_type == "npu")


def make_static_pool(monkeypatch, layers, *, slots=2, wrap=True, prefetch=True, combined=True, sparse=False):
    """Drive the real planner and dual-stream submission with deferred CPU memmoves."""
    import ctypes
    import sys
    from contextlib import nullcontext
    from unittest.mock import Mock

    import torch

    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer import static_policy
    from vllm_ascend.expert_rotation.config import ExpertRotationConfig
    from vllm_ascend.quantization.quant_type import QuantType

    events: list[tuple[str, str] | tuple[str, str, str | int]] = []

    class Event:
        def record(self, stream=None):
            self.task = (stream or compute).record_event()

    class Queue(Stream):
        def wait_event(self, event):
            super().wait_event(event.task)

    compute, upload, gather = [Queue(name, events) for name in ("compute", "h2d", "d2d")]
    streams = iter((upload, gather))
    npu = SimpleNamespace(
        Stream=lambda **kw: next(streams),
        Event=Event,
        current_stream=lambda *a: compute,
        stream=lambda _: nullcontext(),
        is_current_stream_capturing=lambda: False,
        synchronize=lambda: [s.synchronize() for s in (compute, upload, gather)],
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=lambda _: 0))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(
            _EXTRA_CTX=SimpleNamespace(capturing=False, moe_comm_type=None), MoECommType=SimpleNamespace(FUSED_MC2=1)
        ),
    )
    cfg = ExpertOffloadConfig(
        enabled=True,
        residency_policy="static",
        num_device_experts=2,
        wrap_prefetch=wrap,
        num_layer_buffers=slots,
        prefetch_enabled=prefetch,
        host_allocator="memfabric" if sparse else "torch",
        transfer_backend="memfabric" if sparse else "acl",
        memfabric_pool_size_gb=1 if sparse else None,
    )
    policy = static_policy.StaticExpertPolicy(
        SimpleNamespace(
            expert_rotation_config=ExpertRotationConfig(enabled=True, num_rotating_experts=4, pre_sized=True),
            expert_offload_config=cfg,
        )
    )
    policy.merged_gmm = combined
    policy._registered = layers
    policy.memfabric = Mock(prepare=lambda records, device: records) if sparse else None
    originals = []
    for mid in range(layers):
        original = torch.arange(mid * 6, mid * 6 + 6, dtype=torch.uint8).view(6, 1)
        originals.append(original)
        layer = SimpleNamespace(layer_name=str(mid), local_num_experts=6)
        runner = SimpleNamespace(
            moe_instance_id=mid,
            moe_config=SimpleNamespace(num_local_experts=6),
            routed_experts=layer,
            quant_type=QuantType.NONE,
        )
        b = static_policy.StaticLayerBinding(
            policy,
            runner,
            {"w1": original[:2].clone()},
            {"w1": mod.PreparedExpertTensor(original[2:].clone(), 1, first_local_expert=2)},
            {"w1": None},
        )
        b.device = SimpleNamespace(type="npu")
        policy.layers[mid] = b
    state = SimpleNamespace(fail=None, copies=[], epochs=[])

    def enqueue(records, stream):
        for dst, src, size, kind in records:
            assert stream is ((upload if kind == 1 else gather) if prefetch else compute)
            task = stream.submit(lambda d=dst, s=src, n=size: ctypes.memmove(d, s, n))
            state.copies.append((kind, task))
            if state.fail == kind:
                raise RuntimeError("copy failed")

    policy.acl_submit = enqueue
    if policy.memfabric is not None:
        policy.memfabric.submit.side_effect = lambda records, device: enqueue(records, upload)
    pool = mod.FullExpertPool()
    pool.allocate(reversed(list(policy.layers.values())))

    def forward(mid, *, completed=True):
        ctx = policy.make_runtime_ctx(mid)
        policy.wait_slot_ready(ctx)

        def read():
            expected = originals[mid] if combined else originals[mid][2:]
            assert torch.equal(pool.buffers[ctx.slot_idx]["w1"], expected), mid

        task = compute.submit(read)
        state.epochs.append(task)
        policy.mark_slot_consumed(ctx, completed=completed)
        return task

    return SimpleNamespace(
        policy=policy, pool=pool, state=state, forward=forward, compute=compute, events=events, npu=npu
    )


@pytest.mark.parametrize(
    "layers,slots,wrap,prefetch,combined,sparse",
    [
        (1, 2, True, True, True, False),
        (2, 2, True, True, True, False),
        (5, 2, True, True, True, False),
        (6, 2, True, True, True, True),
        (8, 4, False, True, True, False),
        (9, 4, False, True, False, False),
        (6, 2, False, False, True, False),
        (6, 2, False, True, False, True),
    ],
)
def test_static_lookahead_and_dual_stream_readers(monkeypatch, layers, slots, wrap, prefetch, combined, sparse):
    env = make_static_pool(
        monkeypatch, layers, slots=slots, wrap=wrap, prefetch=prefetch, combined=combined, sparse=sparse
    )
    assert len(env.pool.buffers) == slots
    for epoch in range(3):
        env.pool.set_batch_phase(epoch != 1)
        for mid in range(layers):
            env.forward(mid)
        if wrap and layers > 2:
            assert env.pool.owners == env.pool.bindings[:2]
            assert [kind for kind, _ in env.state.copies].count(1) == (epoch + 1) * layers + 2
    assert not [e for e in env.events if e[1] == "sync"]
    for mid in (layers - 1, 0, layers // 2, 0):
        env.forward(mid)
    env.npu.synchronize()
    assert all(task.done for task in env.state.epochs)
    if not combined:
        assert all(kind == 1 for kind, _ in env.state.copies)
    if sparse:
        assert env.policy.memfabric.submit.called


@pytest.mark.parametrize("layers", [5, 6])
def test_static_wrap_waits_only_for_its_own_last_reader(monkeypatch, layers):
    env = make_static_pool(monkeypatch, layers)
    for i in range(layers - 1):
        env.forward(i)
    ctx = env.policy.make_runtime_ctx(layers - 1)
    slot = ctx.slot_idx
    assert env.pool.owners[slot] is env.pool.bindings[-1]
    assert env.pool.owners[1 - slot] is env.pool.bindings[1 - slot]
    env.policy.wait_slot_ready(ctx)
    final = env.compute.submit()
    env.policy.mark_slot_consumed(ctx)
    assert env.pool.owners == env.pool.bindings[:2]
    last_upload, last_gather = env.state.copies[-2:]
    assert last_upload[1].depends_on(final) and last_gather[1].depends_on(final)
    assert not last_upload[1].depends_on(last_gather[1])
    env.forward(0)
    env.npu.synchronize()


@pytest.mark.parametrize("kind", [1, 3])
def test_failed_static_prefetch_drains_both_streams_before_retry(monkeypatch, kind):
    env = make_static_pool(monkeypatch, 5)
    env.forward(0)
    env.state.fail = kind
    with pytest.raises(RuntimeError, match="copy failed"):
        env.forward(1)
    assert env.pool.owners[0] is None
    assert ("h2d", "sync") in env.events and ("d2d", "sync") in env.events
    env.state.fail = None
    for i in range(1, 5):
        env.forward(i, completed=i != 4)
    assert env.pool.owners[0] is env.pool.bindings[-1]
    env.forward(0)
    env.npu.synchronize()
