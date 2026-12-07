#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor

import vllm_ascend.worker.device_metadata as device_metadata
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataExecutor,
    DeviceMetadataStage,
    DeviceMetadataTask,
    wait_for_device_metadata,
)


class _FakeStream:
    def __init__(self, name: str, calls: list[tuple]) -> None:
        self.name = name
        self.calls = calls

    def wait_event(self, event: "_FakeEvent") -> None:
        self.calls.append((self.name, "wait", event.name))

    def wait_stream(self, stream: "_FakeStream") -> None:
        self.calls.append((self.name, "wait_stream", stream.name))


class _FakeEvent:
    def __init__(self, name: str, calls: list[tuple]) -> None:
        self.name = name
        self.calls = calls

    def record(self, stream: _FakeStream) -> None:
        self.calls.append((stream.name, "record", self.name))


class _FakeExternalEvent(_FakeEvent):
    def wait(self, stream: _FakeStream) -> None:
        self.calls.append((stream.name, "external_wait", self.name))

    def reset(self, stream: _FakeStream) -> None:
        self.calls.append((stream.name, "reset", self.name))


@pytest.fixture
def executor_env(monkeypatch):
    calls: list[tuple] = []
    allocations: list[str] = []
    model_stream = _FakeStream("model", calls)
    metadata_stream = _FakeStream("metadata", calls)
    event_names = iter(("inputs", "reusable", "compressor", "attention", "indexer", "extra-0", "extra-1", "extra-2"))
    external_event_names = iter(f"external-{index}" for index in range(12))

    def make_stream():
        allocations.append("stream")
        return metadata_stream

    def make_event():
        name = next(event_names)
        allocations.append(name)
        return _FakeEvent(name, calls)

    def make_external_event():
        name = next(external_event_names)
        allocations.append(name)
        return _FakeExternalEvent(name, calls)

    monkeypatch.setattr(torch.npu, "Stream", make_stream)
    monkeypatch.setattr(torch.npu, "Event", make_event)
    monkeypatch.setattr(torch.npu, "ExternalEvent", make_external_event, raising=False)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: model_stream)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())

    return DeviceMetadataExecutor(), calls, allocations


def _tasks(calls: list[tuple]) -> tuple[DeviceMetadataTask, ...]:
    return (
        DeviceMetadataTask(
            DeviceMetadataStage.COMPRESSOR,
            lambda: calls.append(("task", "compressor")),
            1,
        ),
        DeviceMetadataTask(
            DeviceMetadataStage.INDEXER,
            lambda: calls.append(("task", "indexer")),
            2,
        ),
        DeviceMetadataTask(
            DeviceMetadataStage.ATTENTION,
            lambda: calls.append(("task", "attention")),
            3,
        ),
    )


def test_submission_identity_is_shared_only_within_one_submit(executor_env):
    executor, _, _ = executor_env
    identities = []
    task = DeviceMetadataTask(
        DeviceMetadataStage.ATTENTION,
        lambda: identities.append(device_metadata.get_device_metadata_submission()),
        1,
    )
    assert device_metadata.get_device_metadata_submission() is None
    for _ in range(2):
        executor.submit((task, task))
        assert device_metadata.get_device_metadata_submission() is None
        executor.release()
    assert identities[0] is not None
    assert identities[0] is identities[1]
    assert identities[2] is identities[3]
    assert identities[0] is not identities[2]


def test_submission_identity_restores_outer_scope_after_failure(executor_env):
    executor, _, _ = executor_env
    identities = []

    def fail():
        identities.append(device_metadata.get_device_metadata_submission())
        raise ValueError("producer failed")

    with device_metadata._device_metadata_submission_scope():
        outer = device_metadata.get_device_metadata_submission()
        with pytest.raises(ValueError, match="producer failed"):
            executor.submit((DeviceMetadataTask(DeviceMetadataStage.ATTENTION, fail, 1),))
        assert identities[0] is not None and identities[0] is not outer
        assert device_metadata.get_device_metadata_submission() is outer
        # Preserve the existing executor failure protocol: its owner retires work.
        assert executor.submission_in_flight
        executor.release()
    assert device_metadata.get_device_metadata_submission() is None


def test_stream_lifecycle_and_stage_frontiers(executor_env):
    executor, calls, allocations = executor_env
    assert allocations == [
        "stream",
        "inputs",
        "reusable",
    ]
    tasks = tuple(reversed(_tasks(calls)))
    executor.submit(tasks)
    assert executor.submission_in_flight
    assert allocations == [
        "stream",
        "inputs",
        "reusable",
        "compressor",
        "attention",
        "indexer",
    ]

    assert calls == [
        ("model", "record", "inputs"),
        ("metadata", "wait", "inputs"),
        ("task", "compressor"),
        ("metadata", "record", "compressor"),
        ("task", "attention"),
        ("metadata", "record", "attention"),
        ("task", "indexer"),
        ("metadata", "record", "indexer"),
    ]
    executor.wait(DeviceMetadataStage.INDEXER, 2)
    executor.wait(DeviceMetadataStage.INDEXER, 2)
    assert calls.count(("model", "wait", "indexer")) == 1
    with pytest.raises(RuntimeError, match="has not been released"):
        executor.submit(tasks)
    executor.release()
    assert not executor.submission_in_flight
    assert calls[-2:] == [
        ("model", "wait", "indexer"),
        ("model", "record", "reusable"),
    ]
    calls.clear()
    executor.submit(tasks)

    assert calls[:3] == [
        ("model", "record", "inputs"),
        ("metadata", "wait", "inputs"),
        ("metadata", "wait", "reusable"),
    ]


def test_external_events_are_reused_per_batch_descriptor(executor_env):
    executor, calls, allocations = executor_env
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)

    executor.submit(_tasks(calls), descriptor)
    assert executor.uses_external_events
    assert allocations[-3:] == ["external-0", "external-1", "external-2"]
    executor.wait(DeviceMetadataStage.INDEXER, 2)
    executor.wait(DeviceMetadataStage.INDEXER, 2)
    assert calls[-2:] == [
        ("model", "external_wait", "external-2"),
        ("model", "reset", "external-2"),
    ]
    assert calls.count(("model", "external_wait", "external-2")) == 1
    assert calls.count(("model", "reset", "external-2")) == 1
    assert calls.index(("metadata", "record", "external-2")) < calls.index(("model", "external_wait", "external-2"))
    executor.release()
    assert not executor.uses_external_events
    executor.submit(_tasks(calls), descriptor)
    assert allocations.count("external-0") == 1
    executor.release()
    executor.submit(_tasks(calls), BatchDescriptor(num_tokens=8, num_reqs=4))
    assert allocations[-3:] == ["external-3", "external-4", "external-5"]


def test_external_frontiers_grow_with_prefill_added_producers(executor_env):
    """A first prefill after capture adds producers to a live descriptor.

    A capture-time step carries no prefill, so a captured descriptor can
    meet a later submission with an extra producer (the global C2 metadata
    when PCP decode sharding is disabled). No captured in-graph wait binds
    the addition, so it must run graph-externally and grow the descriptor's
    frontier set; the next capture-shaped step may drop it again.
    """
    executor, calls, allocations = executor_env
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)

    executor.submit(_tasks(calls), descriptor)
    executor.release()
    calls.clear()

    global_c2 = DeviceMetadataTask(
        DeviceMetadataStage.COMPRESSOR,
        lambda: calls.append(("task", "global-c2")),
        99,
    )
    executor.submit((*_tasks(calls), global_c2), descriptor)

    assert executor.submission_in_flight
    # The addition gets its own external event recorded on the executor
    # stream; the captured producers reuse theirs.
    assert allocations[-1:] == ["external-3"]
    assert ("task", "global-c2") in calls
    assert ("metadata", "record", "external-3") in calls
    assert executor._external_frontiers[descriptor] == {
        (DeviceMetadataStage.COMPRESSOR, 1),
        (DeviceMetadataStage.ATTENTION, 3),
        (DeviceMetadataStage.INDEXER, 2),
        (DeviceMetadataStage.COMPRESSOR, 99),
    }
    executor.release()

    # The next decode-shaped step drops the addition: its event completes on
    # the caller's stream while the captured producers keep the executor
    # stream protocol.
    calls.clear()
    executor.submit(_tasks(calls), descriptor)
    completions = {call for call in calls if call[:2] == ("model", "record") and call[2].startswith("external-")}
    assert completions == {("model", "record", "external-3")}
    assert ("metadata", "record", "external-2") in calls
    executor.release()


def test_join_fences_submission_without_touching_shared_events(executor_env):
    """finish() on the external path must fence producer completion.

    Producers the captured pieces do not consume can still be reading the
    step's inputs when the replay ends; join() orders the caller's stream
    behind the executor stream without waiting or resetting the shared
    external events a pending replay still holds.
    """
    executor, calls, _ = executor_env

    with pytest.raises(RuntimeError, match="No device metadata submission"):
        executor.join()

    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)
    executor.submit(_tasks(calls), descriptor)
    executor.join()
    assert calls[-1] == ("model", "wait_stream", "metadata")
    assert not any(call[1] in ("external_wait", "reset") for call in calls)
    executor.release()


def test_external_frontiers_allow_pcp_empty_rank_subset_replay(executor_env):
    """A PCP rank with zero local tokens may replay a captured descriptor.

    Capture registers the full frontier set; the runtime PCP builder then
    drops that rank's local producers, so the replay submission shrinks to
    the surviving tasks. The subset must neither raise nor leave the
    captured in-graph waits unsignaled: the dropped frontiers' events are
    recorded on the caller's stream before the graph launches, while the
    surviving producers keep the executor-stream protocol.
    """
    executor, calls, allocations = executor_env
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)

    executor.submit(_tasks(calls), descriptor)
    executor.release()
    calls.clear()
    allocations_before = list(allocations)

    surviving = (
        DeviceMetadataTask(
            DeviceMetadataStage.INDEXER,
            lambda: calls.append(("task", "indexer")),
            2,
        ),
    )
    executor.submit(surviving, descriptor)

    assert executor.submission_in_flight
    assert allocations == allocations_before  # captured events are reused, not recreated
    # The dropped COMPRESSOR(1)/ATTENTION(3) frontiers complete on the
    # caller's stream (order between the two is set-iteration dependent).
    completions = {call for call in calls if call[:2] == ("model", "record") and call[2].startswith("external-")}
    assert completions == {("model", "record", "external-0"), ("model", "record", "external-1")}
    # The surviving producer still runs and records on the executor stream.
    assert ("task", "indexer") in calls
    assert ("metadata", "record", "external-2") in calls
    # The descriptor keeps its captured frontier set for later replays.
    assert executor._external_frontiers[descriptor] == {
        (DeviceMetadataStage.COMPRESSOR, 1),
        (DeviceMetadataStage.ATTENTION, 3),
        (DeviceMetadataStage.INDEXER, 2),
    }
    executor.release()

    # A full-set submission after the empty one still matches the capture
    # and needs no host-side completion.
    calls.clear()
    executor.submit(_tasks(calls), descriptor)
    assert not any(call[0] == "model" and call[1] == "record" and call[2].startswith("external-") for call in calls)
    assert ("metadata", "record", "external-0") in calls
    executor.release()


@pytest.mark.parametrize("consumer_order", [(10, 20), (20, 10)])
@pytest.mark.parametrize("full_graph", [False, True])
def test_sas_order_follows_first_consumption(executor_env, consumer_order, full_graph):
    executor, calls, allocations = executor_env
    compressor = DeviceMetadataStage.COMPRESSOR
    attention = DeviceMetadataStage.ATTENTION
    indexer = DeviceMetadataStage.INDEXER
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4) if full_graph else None

    def task(stage, group_id):
        return DeviceMetadataTask(stage, lambda: calls.append(("task", stage, group_id)), group_id)

    tasks = (task(indexer, 1), task(attention, 10), task(compressor, 10), task(attention, 20), task(compressor, 20))
    executor.submit(tasks, descriptor)
    assert [call[1:] for call in calls if call[0] == "task"] == [
        (compressor, 10),
        (compressor, 20),
        (attention, 10),
        (attention, 20),
        (indexer, 1),
    ]
    for group_id in consumer_order:
        executor.wait(attention, group_id)
        executor.wait(attention, group_id)
    executor.release()
    allocations_before = list(allocations)
    calls.clear()

    executor.submit(tasks, descriptor)
    assert allocations == allocations_before
    assert [call[1:] for call in calls if call[0] == "task"] == [
        (compressor, 10),
        (compressor, 20),
        *((attention, group_id) for group_id in consumer_order),
        (indexer, 1),
    ]
    first_sas = calls.index(("task", attention, consumer_order[0]))
    ready_event = calls[first_sas + 1][2]
    assert calls[first_sas + 1][:2] == ("metadata", "record")
    assert first_sas < calls.index(("task", indexer, 1))
    executor.wait(attention, consumer_order[0])
    executor.wait(attention, consumer_order[0])
    wait_kind = "external_wait" if full_graph else "wait"
    assert calls.count(("model", wait_kind, ready_event)) == 1
    executor.release()
    calls.clear()

    # A new graph shape reuses the order and keeps unseen SAS groups at the tail.
    next_descriptor = BatchDescriptor(num_tokens=8, num_reqs=8) if full_graph else None
    executor.submit((task(attention, 30), *tasks), next_descriptor)
    assert [call[1:] for call in calls if call[0] == "task"] == [
        (compressor, 10),
        (compressor, 20),
        *((attention, group_id) for group_id in consumer_order),
        (attention, 30),
        (indexer, 1),
    ]
    executor.release()


def test_submit_failure_keeps_partial_submission_in_flight(executor_env):
    executor, calls, _ = executor_env

    def fail_task() -> None:
        raise RuntimeError("task failed")

    tasks = (
        DeviceMetadataTask(
            DeviceMetadataStage.COMPRESSOR,
            lambda: calls.append(("task", "started")),
            1,
        ),
        DeviceMetadataTask(DeviceMetadataStage.INDEXER, fail_task, 2),
    )

    with pytest.raises(RuntimeError, match="task failed"):
        executor.submit(tasks)

    assert executor.submission_in_flight
    with pytest.raises(RuntimeError, match="has not been released"):
        executor.submit(tasks)


def test_wait_uses_group_specific_frontier(executor_env):
    executor, calls, _ = executor_env
    tasks = (
        DeviceMetadataTask(DeviceMetadataStage.INDEXER, lambda: None, 2),
        DeviceMetadataTask(DeviceMetadataStage.INDEXER, lambda: None, 4),
    )

    executor.submit(tasks)
    executor.wait(DeviceMetadataStage.INDEXER, 2)
    executor.wait(DeviceMetadataStage.INDEXER, 4)

    waits = [call for call in calls if call[:2] == ("model", "wait")]
    assert len(waits) == 2
    assert waits[0][2] != waits[1][2]


def test_submit_rejects_empty_tasks(executor_env):
    executor, _, _ = executor_env

    with pytest.raises(ValueError, match="At least one"):
        executor.submit(())


def test_wait_helper_uses_active_forward_executor(monkeypatch):
    calls = []
    executor = SimpleNamespace(wait=lambda stage, group_id: calls.append((stage, group_id)))
    monkeypatch.setattr(device_metadata, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        device_metadata,
        "get_forward_context",
        lambda: SimpleNamespace(device_metadata_executor=executor),
    )

    wait_for_device_metadata(DeviceMetadataStage.ATTENTION, 7)

    assert calls == [(DeviceMetadataStage.ATTENTION, 7)]


def test_wait_helper_is_noop_without_forward_context(monkeypatch):
    monkeypatch.setattr(device_metadata, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(
        device_metadata,
        "get_forward_context",
        lambda: pytest.fail("forward context should not be read"),
    )

    wait_for_device_metadata(DeviceMetadataStage.ATTENTION, 7)


@contextmanager
def execution(state):
    try:
        yield
    finally:
        state.finish()


class Executor:
    submission_in_flight = False

    def __init__(self, **kwargs):
        self.calls = []
        self._batch_descriptor = None

    @property
    def uses_external_events(self) -> bool:
        # Mirrors DeviceMetadataExecutor: descriptor-keyed submissions
        # (non-breakable PIECEWISE) are the only external-event ones.
        return self._batch_descriptor is not None

    def submit(self, tasks, batch_descriptor=None):
        self.calls.append("submit")
        self.submission_in_flight = True
        self._batch_descriptor = batch_descriptor

    def wait(self, stage, group_id):
        self.calls.append("wait")

    def join(self):
        self.calls.append("join")

    def release(self):
        self.calls.append("release")
        self.submission_in_flight = False
        self._batch_descriptor = None

    def complete_frontiers(self, batch_descriptor):
        # Mirrors DeviceMetadataExecutor: signal a descriptor's captured
        # frontiers when the rank has no producers to submit.
        self.calls.append("complete_frontiers")


class Builder:
    enabled = False
    tasks: tuple[DeviceMetadataTask, ...] = ()

    @contextmanager
    def defer_device_metadata(self, *, in_graph=False):
        self.enabled = True
        self.in_graph = in_graph
        try:
            yield
        finally:
            self.enabled = False

    def take_device_metadata_tasks(self):
        tasks, self.tasks = self.tasks, ()
        return tasks


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setattr(device_metadata, "DeviceMetadataExecutor", Executor)
    return device_metadata.TargetDeviceMetadata()


def prepare(state, builder, full=False, fail=False):
    groups = [[SimpleNamespace(get_metadata_builder=lambda _: builder)]]
    with state.build(groups, full):
        assert builder.enabled and builder.in_graph == full
        builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, 1),)
        if fail:
            raise ValueError("build failure")
    assert not builder.enabled


def test_eager_lifecycle(state):
    with execution(state):
        prepare(state, Builder())
        assert state.executor.calls == ["submit"]
    assert state.executor.calls == ["submit", "wait", "release"]


def test_graph_producers_only_run_inside_forward_not_runtime_prepare(state):
    with execution(state):
        prepare(state, Builder(), full=True)
        assert state.executor.calls == []
        state.begin_forward()  # ModelWithContext, inside capture
        state.finish()
        assert state.executor.calls == ["submit", "wait", "release"]
        prepare(state, Builder(), full=True)
        state.finish_replay()  # all device work comes from captured nodes
    assert state.executor.calls == ["submit", "wait", "release"]


def test_build_failure_clears_provider(state):
    builder = Builder()
    with pytest.raises(ValueError), execution(state):
        prepare(state, builder, fail=True)
    assert not builder.enabled and builder.tasks == ()
    assert state.executor.calls == []


@pytest.mark.parametrize("full", [False, True])
def test_unretired_inputs_cannot_be_rebuilt(state, full):
    with execution(state):
        prepare(state, Builder(), full=full)
        with pytest.raises(RuntimeError, match="not retired"):
            prepare(state, Builder(), full=full)


def test_failure_joins_only_submitted_stream(state, monkeypatch):
    waits: list[object] = []
    state.executor.stream = object()
    monkeypatch.setattr(device_metadata.torch.npu, "current_stream", lambda: SimpleNamespace(wait_stream=waits.append))

    def fail(tasks):
        state.executor.submission_in_flight = True
        raise ValueError("producer failure")

    state.executor.submit = fail
    with pytest.raises(ValueError), execution(state):
        prepare(state, Builder(), full=True)
        state.begin_forward()
    assert waits == [state.executor.stream]
    assert state.executor.calls == ["release"]
    with pytest.raises(RuntimeError, match="recreate"):
        prepare(state, Builder(), full=True)


def test_executor_belongs_to_built_metadata(state):
    builder = Builder()
    resource = SimpleNamespace()
    result = state.run_build(
        lambda **kwargs: {"cache": resource},
        attn_groups=[[SimpleNamespace(get_metadata_builder=lambda _: builder)]],
        full_graph_mode=True,
    )
    assert result["cache"].device_metadata_executor is state.executor


def test_wait_uses_forward_metadata_without_leaking_into_draft(monkeypatch):
    import vllm_ascend.worker.device_metadata as common

    calls = []
    executor = SimpleNamespace(wait=lambda *args: calls.append(args))
    context = SimpleNamespace(attn_metadata={"cache": SimpleNamespace(device_metadata_executor=executor)})
    monkeypatch.setattr(common, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(common, "get_forward_context", lambda: context)
    common.wait_for_device_metadata(DeviceMetadataStage.INDEXER, 7)
    context.attn_metadata = {"draft": SimpleNamespace()}
    common.wait_for_device_metadata(DeviceMetadataStage.INDEXER, 8)
    assert calls == [(DeviceMetadataStage.INDEXER, 7)]


def test_capture_preparation_failure_retires_metadata(state, monkeypatch):
    from contextlib import nullcontext

    import torch

    from vllm_ascend.worker.v2 import aclgraph_utils

    prepare(state, Builder(), full=True)
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.model_runner = SimpleNamespace()
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)

    def fail(*args, **kwargs):
        raise ValueError("capture input preparation failed")

    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "capture", fail)
    with pytest.raises(ValueError, match="capture input preparation"):
        manager.capture(torch.nn.Identity(), SimpleNamespace(device_metadata=state), None, None, None, [], None)
    # A new preparation succeeds; stale work from the failed capture is gone.
    prepare(state, Builder(), full=True)
    state.finish()
    assert state.executor.calls == []


def test_run_build_consumes_piecewise_defer_flag(state):
    """The routed builder defers PIECEWISE producers (device_metadata set).

    run_build must consume the vllm-ascend kwarg itself (attention builders
    never see it) and keep the producers un-submitted until begin_forward,
    which run_pw_graph calls with the forward's batch descriptor.
    """
    from vllm_ascend.worker.v2.model_states.default import _route_metadata_builder

    builder = Builder()
    seen = {}

    def build_attn_metadata(**kwargs):
        seen.update(kwargs)
        builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, 1),)
        return {}

    routed = _route_metadata_builder(state, build_attn_metadata)
    routed(
        attn_groups=[[SimpleNamespace(get_metadata_builder=lambda _: builder)]],
        full_graph_mode=False,
        defer_metadata_submission=True,
    )
    assert "defer_metadata_submission" not in seen
    assert state.executor.calls == []  # deferred: nothing submitted at prepare time
    # The next build fails fast instead of silently rebuilding live inputs.
    with pytest.raises(RuntimeError, match="not retired"):
        routed(
            attn_groups=[[SimpleNamespace(get_metadata_builder=lambda _: builder)]],
            full_graph_mode=False,
            defer_metadata_submission=True,
        )
    # run_pw_graph retires the deferral; finish_execution releases it.
    state.begin_forward()
    state.finish()
    assert state.executor.calls == ["submit", "wait", "release"]

    # Without the flag the eager path keeps the prepare-time auto-submit.
    routed(
        attn_groups=[[SimpleNamespace(get_metadata_builder=lambda _: builder)]],
        full_graph_mode=False,
    )
    assert state.executor.calls == ["submit", "wait", "release", "submit"]
    state.finish()


def test_piecewise_finish_fences_unconsumed_producers(state, monkeypatch):
    """External submissions retire through a stream fence, not event waits.

    The in-graph external waits only join producers the captured pieces
    consume; producers left unconsumed (a prefill-added global C2, or one
    behind an indexer early return) still read this step's inputs, so
    finish() must fence the whole submission into the caller's stream
    before the next batch rebuilds those inputs.
    """
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)
    monkeypatch.setattr(device_metadata, "_forward_batch_descriptor", lambda: descriptor)

    builder = Builder()
    groups = [[SimpleNamespace(get_metadata_builder=lambda _: builder)]]
    with state.build(groups, False, defer_submission=True):
        builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, 1),)

    state.begin_forward()  # run_pw_graph entry: descriptor-keyed submission
    assert state.executor.calls == ["submit"]
    state.finish()
    assert state.executor.calls == ["submit", "join", "release"]


def test_begin_forward_completes_captured_frontiers_without_local_tasks(state, monkeypatch):
    """A PCP rank with zero local tokens replays a captured padded bucket.

    The runtime build drops every local task, so begin_forward has nothing
    to submit; the reused descriptor's captured in-graph waits must still
    be signalled through the executor instead of hanging the replay.
    """
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)
    monkeypatch.setattr(device_metadata, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        device_metadata,
        "get_forward_context",
        lambda: SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            batch_descriptor=descriptor,
        ),
    )

    builder = Builder()
    groups = [[SimpleNamespace(get_metadata_builder=lambda _: builder)]]
    # Capture: the padded bucket defers its producers and submits them keyed
    # on the forward context's descriptor.
    with state.build(groups, False, defer_submission=True):
        builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, 1),)
    state.begin_forward()
    state.finish()
    assert state.executor.calls == ["submit", "join", "release"]

    # Runtime replay on the empty local rank: the PCP builder drops all
    # local tasks, yet the replayed graph still waits on the captured
    # frontiers.
    empty_builder = Builder()
    empty_groups = [[SimpleNamespace(get_metadata_builder=lambda _: empty_builder)]]
    with state.build(empty_groups, False, defer_submission=True):
        pass  # zero local tokens: no task is registered
    state.begin_forward()
    assert state.executor.calls == ["submit", "join", "release", "complete_frontiers"]
    state.finish()


def test_generic_metadata_builder_swallows_the_defer_flag():
    """The generic builder swallows the flag (device_metadata=None).

    The flag stays absent for generic models, and a truthy flag fails loudly
    instead of silently degrading: only the device-metadata protocol may
    consume it.
    """
    from vllm_ascend.worker.v2.model_states.default import _route_metadata_builder

    seen = {}

    def build_attn_metadata(**kwargs):
        seen.update(kwargs)
        return {}

    generic = _route_metadata_builder(None, build_attn_metadata)
    generic(defer_metadata_submission=False, num_tokens=3)
    assert seen == {"num_tokens": 3}

    with pytest.raises(RuntimeError, match="device-metadata"):
        generic(defer_metadata_submission=True)
    assert seen == {"num_tokens": 3}
