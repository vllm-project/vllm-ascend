# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from vllm_ascend.ascend_config import AscendConfig, ExpertOffloadConfig
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.distributed.expert_transfer import expert_offload_manager as mod
from vllm_ascend.distributed.expert_transfer import static_policy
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
        self.submit(dependencies=(getattr(event, "task", event),))

    def synchronize(self):
        self.calls.append((self.name, "sync"))
        if self.tail:
            self.tail.run()


def make_pool(monkeypatch, layers=4):
    calls: list[tuple[str, str] | tuple[str, str, str | int]] = []
    compute, load = Stream("compute", calls), Stream("load", calls)
    manager = mod.ExpertOffloadManager()
    pool = manager.full_pool
    state = SimpleNamespace(compute=compute, fail=None, copies={})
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

    class Event:
        def synchronize(self):
            self.task.run()

        def record(self, stream=None):
            self.task = (stream or state.compute).record_event()

    monkeypatch.setattr(
        mod.torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda *_: state.compute,
            is_current_stream_capturing=lambda: False,
            Event=Event,
            stream=lambda _: nullcontext(),
            synchronize=synchronize,
            Stream=lambda **kwargs: load,
        ),
        raising=False,
    )
    monkeypatch.setattr(mod.TorchExpertTransfer, "copy_experts", copy)
    return manager, pool, bindings, state, load, calls


def submit_compute(pool, binding, state):
    if pool.static_policy:
        static_policy.StaticLayerBinding.prepare(binding, None, None, None)
        weights = binding.weights[pool.owners.index(binding)]
    else:
        weights, _ = pool.load_layer(binding)

    def read():
        assert weights["layer"] == binding.adapter, "buffer overwritten before computation finished"

    return state.compute.submit(read)


@pytest.mark.parametrize("load_first", [False, True])
def test_prefetch_overlaps_compute_and_preserves_weights(monkeypatch, load_first):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch)
    pool.wrap_prefetch = False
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


@pytest.mark.parametrize("switch_stream", [False, True])
def test_interrupted_order_and_partial_compute_are_fenced(monkeypatch, switch_stream):
    _, pool, bindings, state, load, calls = make_pool(monkeypatch)
    submit_compute(pool, bindings[0], state)
    # Simulate a partial MoE submission followed by an exception: no finish hook.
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
    pool.wrap_prefetch = False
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


def test_single_layer_keeps_two_buffers_without_prefetch(monkeypatch):
    _, pool, bindings, state, _, calls = make_pool(monkeypatch, layers=1)
    for _ in range(2):
        submit_compute(pool, bindings[0], state)
    state.compute.synchronize()
    assert calls.count(("compute", "copy", 0)) == 1
    assert not pool.inflight
    assert len(pool.buffers) == 2
    assert not any(call[:2] == ("load", "copy") for call in calls)


@pytest.mark.parametrize("layers", [1, 2, 4])
@pytest.mark.parametrize("device_type,enabled", [("cpu", True), ("npu", True), ("npu", False)])
def test_native_allocation_always_uses_two_buffers(monkeypatch, layers, device_type, enabled):
    _, _, bindings, _, load, _ = make_pool(monkeypatch, layers=layers)
    pool = mod.FullExpertPool()
    pool.prefetch_enabled = enabled
    for binding in bindings:
        binding.device = SimpleNamespace(type=device_type)
        binding.adapter = SimpleNamespace(allocate_weights=lambda *args: {"layer": None})
    monkeypatch.setattr(pool, "_expert_layout", lambda _: None)
    monkeypatch.setattr(mod.torch.npu, "Stream", lambda **kwargs: load, raising=False)
    pool.allocate(bindings)
    assert len(pool.buffers) == 2
    assert len({id(buffer) for buffer in pool.buffers}) == 2
    assert (pool.load_stream is not None) == (enabled and device_type == "npu")


@pytest.mark.parametrize("mode", [1, 2])
def test_normalized_mc2_weight_layout(monkeypatch, mode):
    monkeypatch.setattr("vllm_ascend.ascend_config.importlib.util.find_spec", lambda name: object())
    config = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), enable_fused_mc2=mode)
    assert config.enable_fused_mc2 == 1
    assert static_policy.StaticExpertPolicy(config).mega_mode is (mode == 2)


@pytest.mark.parametrize("layers", [1, 2, 3, 4])
@pytest.mark.parametrize("mode", [None, 0, 2])
def test_wrap_prefetch(monkeypatch, layers, mode):
    manager, pool, bindings, state, load, calls = make_pool(monkeypatch, layers)
    if mode is not None:
        mega = mode == 2
        comm = MoECommType.FUSED_MC2 if mega else MoECommType.MC2
        ctx = SimpleNamespace(capturing=False, moe_comm_type=comm, use_mega_moe=mega, moe_comm_method=None)
        monkeypatch.setattr("vllm_ascend.ascend_forward_context._EXTRA_CTX", ctx)
        opts = ExpertOffloadConfig(enabled=True, num_device_experts=2)
        config = SimpleNamespace(expert_offload_config=opts, enable_fused_mc2=int(mega), _megamoe_supported=mega)
        policy = static_policy.StaticExpertPolicy(config)
        policy.bindings = bindings
        for i, b in enumerate(bindings):
            b.static_policy, b.moe_instance_id = policy, i
            b.num_static, b.num_rotating, b.weights, b.plans = 2, 2, pool.buffers, []
            b.host_store = i
        copy = mod.TorchExpertTransfer.copy_experts
        monkeypatch.setattr(mod.TorchExpertTransfer, "_copy_parameters", lambda i, dst, *_: (i, dst))
        monkeypatch.setattr(static_policy, "submit_acl", lambda p, s: copy(p[0], None, p[1], (), None, stream=s))
        pool.allocate(bindings)

    for epoch in range(3):
        manager.prepare_batch(None)
        for i, binding in enumerate(bindings):
            reader = submit_compute(pool, binding, state)
            if i == 0:
                first = reader
            elif i == 2:
                assert first.done is (mode == 2)
                assert not state.copies[i].done
            pool.finish_layer(binding)
            if i == 0 and epoch and layers > 2:
                assert reader.depends_on(state.copies[0]) and not reader.depends_on(state.copies[1])
        if layers > 2:
            assert not state.copies[0].depends_on(reader) and state.copies[1].depends_on(reader)
        load.synchronize()
        state.compute.synchronize()
    expected = list(range(layers))
    assert [c[2] for c in calls if c[1] == "copy"] == (expected * 3 + [0, 1] if layers > 2 else expected)
