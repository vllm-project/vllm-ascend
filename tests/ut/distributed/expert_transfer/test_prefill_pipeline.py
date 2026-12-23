# SPDX-License-Identifier: Apache-2.0
import ctypes
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import ascend_forward_context
from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer import expert_offload_manager as mod
from vllm_ascend.distributed.expert_transfer import expert_offload_method
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import prepare_batch
from vllm_ascend.distributed.expert_transfer.static_policy import StaticExpertPolicy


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
        self.submit(dependencies=(getattr(event, "task", event),))

    def synchronize(self):
        self.calls.append((self.name, "sync"))
        if self.tail:
            self.tail.run()


def make_streams(monkeypatch):
    calls: list[tuple[str, str] | tuple[str, str, str | int]] = []
    compute, load = Stream("compute", calls), Stream("load", calls)
    state = SimpleNamespace(compute=compute, fail=None, copies={}, capturing=False)

    class Event:
        def record(self, stream=None):
            self.task = (stream or state.compute).record_event()

    def synchronize(device=None):
        calls.append(("graph", "sync"))
        compute.synchronize()
        load.synchronize()

    monkeypatch.setattr(
        mod.torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda *_: state.compute,
            stream=lambda _: nullcontext(),
            Event=Event,
            is_current_stream_capturing=lambda: state.capturing,
            synchronize=synchronize,
            Stream=lambda **kwargs: load,
        ),
        raising=False,
    )
    return state, load, calls


def make_pool(monkeypatch, layers=4, *, wrap_prefetch=False):
    state, load, calls = make_streams(monkeypatch)
    manager = mod.ExpertOffloadManager()
    pool = manager.full_pool
    pool.wrap_prefetch = wrap_prefetch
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


@pytest.mark.parametrize("fail", [False, True])
def test_last_moe_releases_its_buffer_only_after_success(monkeypatch, fail):
    _, pool, bindings, state, load, _ = make_pool(monkeypatch, layers=3, wrap_prefetch=True)
    for binding in bindings[:-1]:
        submit_compute(pool, binding, state)
    tail = bindings[-1]
    tail.prepare = lambda layer, ids, weights: (pool.load_layer(tail)[0], ids, weights, "offload")
    context = SimpleNamespace(moe_comm_method="original")
    monkeypatch.setattr(expert_offload_method, "_EXTRA_CTX", context)

    def apply(layer, **kwargs):
        def read():
            assert layer["layer"] == tail.adapter

        task = state.compute.submit(read)
        if fail:
            raise RuntimeError("partial MoE")
        return task

    method = object.__new__(expert_offload_method.ExpertOffloadMoEMethod)
    method.quant_method = SimpleNamespace(apply=apply)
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


@pytest.mark.parametrize("wrap_prefetch", [False, True])
@pytest.mark.parametrize("captured_graph", [False, True])
def test_decode_drains_once_before_resident_updates(monkeypatch, captured_graph, wrap_prefetch):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch, wrap_prefetch=wrap_prefetch)
    if captured_graph:
        manager.graph_streams.add(object())
        manager.capture(lambda: None)
        pool.load_layer(bindings[0])  # Resolve capture callbacks before measuring eager steps.
        calls.clear()
        manager.has_prefill = True
    for binding in bindings if wrap_prefetch else bindings[:1]:
        submit_compute(pool, binding, state)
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


@pytest.mark.parametrize("wrap_prefetch", [False, True])
def test_prompt_tail_full_replay_drains_and_fences_before_pool_miss(monkeypatch, wrap_prefetch):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch, wrap_prefetch=wrap_prefetch)
    manager.graph_streams.add(object())
    runner = SimpleNamespace(
        model=SimpleNamespace(_expert_offload_manager=manager),
        model_state=SimpleNamespace(kvpp_is_dummy_run=False),
    )
    prepare_batch(runner, SimpleNamespace(has_prefill=True, decode_graph_eligible=True))
    for binding in bindings if wrap_prefetch else bindings[:1]:
        submit_compute(pool, binding, state)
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
    state.capturing = True
    pool.finish_layer(bindings[-1])
    state.capturing = False
    assert not pool.inflight and calls.count(("load", "sync")) == 1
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


@pytest.mark.parametrize("wrap,failed_layer,slot", [(False, 1, 1), (True, 0, 1), (True, 1, 0)])
def test_failed_prefetch_invalidates_buffer_and_can_retry(monkeypatch, wrap, failed_layer, slot):
    manager, pool, bindings, state, load, _ = make_pool(monkeypatch, layers=3, wrap_prefetch=wrap)
    if wrap:
        for binding in bindings[:-1]:
            submit_compute(pool, binding, state)
    state.fail = failed_layer
    with pytest.raises(RuntimeError, match="copy failed"):
        submit_compute(pool, bindings[-1] if wrap else bindings[0], state)
    assert pool.owners[slot] is None
    if not wrap:
        manager.has_prefill = False
        assert not pool.inflight
        manager.has_prefill = True
    state.fail = None
    for binding in bindings:
        submit_compute(pool, binding, state)
    load.synchronize()
    state.compute.synchronize()


@pytest.mark.parametrize("layers,wrap", [(1, False), (1, True), (2, True)])
def test_short_models_reuse_buffers_without_wrap_copies(monkeypatch, layers, wrap):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch, layers=layers, wrap_prefetch=wrap)
    for binding in bindings * 2:
        submit_compute(pool, binding, state)
    assert len(pool.buffers) == 2
    if layers == 1:
        assert not pool.inflight
    load.synchronize()
    state.compute.synchronize()
    assert [call for call in calls if call[1] == "copy"] == [("compute", "copy", 0), ("load", "copy", 1)][:layers]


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


def make_static_pool(monkeypatch, layers, *, wrap=True, prefetch=True, sparse=False):
    """Each write to a physical suffix is visible at every VA for that slot."""
    state, upload, calls = make_streams(monkeypatch)
    extra = SimpleNamespace(capturing=False, moe_comm_type=None, moe_comm_method=None)
    monkeypatch.setattr(ascend_forward_context, "_EXTRA_CTX", extra)
    cfg = ExpertOffloadConfig(
        enabled=True,
        residency_policy="static",
        num_device_experts=2,
        wrap_prefetch=wrap,
        prefetch_enabled=prefetch,
        host_allocator="memfabric" if sparse else "torch",
        transfer_backend="memfabric" if sparse else "acl",
        memfabric_pool_size_gb=1 if sparse else None,
    )
    policy = StaticExpertPolicy(SimpleNamespace(expert_offload_config=cfg, enable_fused_mc2=0))
    manager = mod.ExpertOffloadManager()
    pool = manager.full_pool
    originals = torch.arange(layers * 6, dtype=torch.uint8).view(layers, 6, 1)
    destinations = {}
    for mid, original in enumerate(originals):
        b = policy.bind_layer()
        b.num_experts, b.num_static, b.num_rotating = 6, 2, 4
        b.manager = manager
        b.device = SimpleNamespace(type="npu")
        prepared = mod.PreparedExpertTensor(original[2:].clone(), 1, first_local_expert=2)
        b.host_store = SimpleNamespace(prepared={"w1": prepared})
        b.weights = tuple({"w1": original.clone()} for _ in range(2))
        for slot, bundle in enumerate(b.weights):
            dst = bundle["w1"][2:].zero_().data_ptr()
            destinations[dst] = mid, slot

    def enqueue(records, stream):
        [(dst, src, size, kind)] = records
        mid, slot = destinations[dst]
        assert kind == 1 and size == 4 and stream is (upload if prefetch else state.compute)
        assert src == policy.bindings[mid].host_store.prepared["w1"].data.data_ptr()

        def copy():
            for binding in policy.bindings:
                ctypes.memmove(binding.weights[slot]["w1"][2:].data_ptr(), src, size)

        calls.append((stream.name, "copy", mid))
        state.copies[mid] = stream.submit(copy)
        if state.fail == mid:
            raise RuntimeError("copy failed")

    if sparse:
        policy.memfabric.prepare = lambda records, device, *, sparse: records if sparse else None
        policy.memfabric.submit = lambda records, device: enqueue(records, upload if prefetch else state.compute)
    else:
        policy.acl_submit = enqueue
    pool.allocate(reversed(policy.bindings))

    def forward(mid, *, completed=True):
        binding = policy.bindings[mid]
        view, *_ = binding.prepare(None, None, None)

        def read():
            assert torch.equal(view.w1, originals[mid]), mid

        reader = state.compute.submit(read)
        pool.finish_layer(binding, completed=completed)
        return reader

    return manager, state, calls, forward


@pytest.mark.parametrize(
    "layers,wrap,prefetch",
    [(1, True, True), (2, True, True), (5, True, True), (6, True, True), (6, False, False), (6, False, True)],
)
@pytest.mark.parametrize("sparse", [False, True])
def test_static_shared_suffix_readers(monkeypatch, layers, wrap, prefetch, sparse):
    manager, state, calls, forward = make_static_pool(monkeypatch, layers, wrap=wrap, prefetch=prefetch, sparse=sparse)
    pool = manager.full_pool
    assert not pool.buffers
    for epoch in range(3):
        manager.prepare_batch(None if epoch == 0 else SimpleNamespace(has_prefill=epoch != 1))
        if prefetch:
            assert all(b in pool.owners for b in pool.bindings[:2])
        elif not epoch:
            assert not state.copies
        for mid in range(layers):
            reader = forward(mid)
            if prefetch and mid + 2 < layers:
                assert pool.bindings[mid + 2] in pool.owners and state.copies[mid + 2].depends_on(reader)
            if mid == 0 and epoch and wrap and layers > 2:
                assert reader.depends_on(state.copies[0]) and not reader.depends_on(state.copies[1])
        if wrap and layers > 2:
            assert [c[2] for c in calls if c[1] == "copy"] == list(range(layers)) * (epoch + 1) + [0, 1]
            head_slot = (epoch + 1) * layers % 2
            assert pool.owners[head_slot] is pool.bindings[0] and pool.owners[1 - head_slot] is pool.bindings[1]
            head, second = state.copies[0], state.copies[1]
            assert not head.depends_on(reader) and not reader.depends_on(head)
            assert second.depends_on(reader)
    assert not any(e[1] == "sync" for e in calls)
    for mid in (layers - 1, 0, layers // 2, 0):
        forward(mid)
    torch.npu.synchronize()


def test_failed_static_prefetch_drains_before_retry(monkeypatch):
    manager, state, calls, forward = make_static_pool(monkeypatch, 5)
    pool = manager.full_pool
    manager.prepare_batch(None)
    state.fail = 2
    with pytest.raises(RuntimeError, match="copy failed"):
        forward(0)
    assert pool.owners[0] is None and ("load", "sync") in calls
    state.fail = None
    for mid in range(1, 5):
        forward(mid, completed=mid != 4)
    assert pool.owners[0] is pool.bindings[-1]
    forward(0)
    torch.npu.synchronize()
