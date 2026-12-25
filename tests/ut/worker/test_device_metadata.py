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
from weakref import ref

import pytest
import torch
from vllm.forward_context import BatchDescriptor

import vllm_ascend.worker.device_metadata as device_metadata
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataExecutor,
    DeviceMetadataStage,
    DeviceMetadataTask,
    MetadataPolicy,
    wait_for_device_metadata,
)


class _FakeStream:
    def __init__(self, name: str, calls: list[tuple]) -> None:
        self.name = name
        self.calls = calls

    def wait_event(self, event: "_FakeEvent") -> None:
        self.calls.append((self.name, "wait", event.name))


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


@pytest.mark.parametrize("changed_task", ["removed", "added", "replaced"])
def test_external_event_frontiers_must_remain_stable(executor_env, changed_task):
    executor, calls, allocations = executor_env
    descriptor = BatchDescriptor(num_tokens=4, num_reqs=4)

    executor.submit(_tasks(calls), descriptor)
    executor.release()
    calls.clear()
    allocations_before = list(allocations)

    tasks = _tasks(calls)[:-1]
    if changed_task == "added":
        tasks = _tasks(calls)
    if changed_task != "removed":
        tasks += (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, 99),)
    with pytest.raises(RuntimeError, match="frontiers changed"):
        executor.submit(tasks, descriptor)

    assert calls == []
    assert allocations == allocations_before
    assert not executor.submission_in_flight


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


def test_submit_failure_keeps_partial_submission_in_flight(executor_env, monkeypatch):
    executor, calls, _ = executor_env
    messages = []
    monkeypatch.setattr(device_metadata.logger, "error", lambda fmt, *args: messages.append(fmt % args))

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

    assert "fail_task" in messages[0]
    assert "stage=INDEXER, group=2, stream=auxiliary" in messages[0]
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
    stream = None

    def __init__(self, **kwargs):
        self.calls = []

    def ensure_stream(self):
        if self.stream is None:
            self.stream = object()
        return self.stream

    def prepare_capture(self, tasks):
        if any(task.policy.use_aux_stream for task in tasks):
            self.ensure_stream()

    def submit(self, tasks):
        self.calls.append("submit")
        self.submission_in_flight = True

    def wait(self, stage, group_id):
        self.calls.append("wait")

    def release(self):
        self.calls.append("release")
        self.submission_in_flight = False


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
    group = SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda _: builder)
    with state.build([[SimpleNamespace(metadata_builders=[]), group]], full):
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


@pytest.mark.parametrize("with_aux", [False, True])
def test_forward_current_stream_runs_once_before_auxiliary_and_never_on_replay(executor_env, with_aux):
    _, calls, _ = executor_env
    target = device_metadata.TargetDeviceMetadata()
    builder = Builder()
    group = SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda _: builder)
    auxiliary = DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: calls.append(("aux",)), 10)

    def run_current():
        assert device_metadata.get_device_metadata_submission() is not None
        calls.append(("current",))

    current = DeviceMetadataTask(
        DeviceMetadataStage.INDEXER,
        run_current,
        20,
        MetadataPolicy(in_graph=True, use_aux_stream=False),
    )
    for replay in (False, True):
        calls.clear()
        with target.build([[group]], full_graph=True):
            builder.tasks = (auxiliary, current) if with_aux else (current,)
        assert calls == []
        if replay:
            target.finish_replay()
            assert calls == []
        else:
            target.begin_forward()
            target.begin_forward()
            assert device_metadata.get_device_metadata_submission() is None
            target.finish()
            assert calls[0] == ("current",)
            assert calls.count(("current",)) == 1
            assert calls.count(("aux",)) == int(with_aux)
            assert not target.executor.submission_in_flight


@pytest.mark.parametrize("invalid", [dict(in_graph=1, use_aux_stream=True), dict(in_graph=False, use_aux_stream="no")])
def test_metadata_policy_requires_boolean_choices(invalid):
    with pytest.raises(TypeError, match="must be bool"):
        MetadataPolicy(**invalid)


@pytest.mark.parametrize("full_graph", [False, True])
@pytest.mark.parametrize("in_graph", [False, True])
@pytest.mark.parametrize("use_aux_stream", [False, True])
def test_task_capture_and_stream_are_independent(executor_env, full_graph, in_graph, use_aux_stream):
    _, events, allocations = executor_env
    allocations.clear()
    target = device_metadata.TargetDeviceMetadata()
    assert target.producer_stream is None
    assert not allocations
    builder = Builder()
    group = SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda _: builder)
    policy = MetadataPolicy(in_graph=in_graph, use_aux_stream=use_aux_stream)
    with target.build([[group]], full_graph=full_graph):
        builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: events.append(("run",)), 1, policy),)
    assert events.count(("run",)) == int(not (full_graph and in_graph))
    assert (target.producer_stream is not None) == use_aux_stream
    assert allocations.count("stream") == int(use_aux_stream)
    if not use_aux_stream:
        assert not allocations
    prepared = allocations.copy()
    if full_graph:
        target.begin_forward()
    target.finish()
    assert allocations == prepared
    assert events.count(("run",)) == 1
    assert sum(event[:2] == ("metadata", "record") for event in events) == int(use_aux_stream)
    assert sum(event[:2] == ("model", "wait") for event in events) == int(use_aux_stream)
    assert not target.executor.submission_in_flight


def test_target_reserves_only_new_auxiliary_groups_before_capture(executor_env):
    _, _, allocations = executor_env
    allocations.clear()
    target = device_metadata.TargetDeviceMetadata()
    builder = Builder()
    group = SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda _: builder)
    # A stream and input-ready event are shared. Each group adds one ready event.
    for groups, total in [((), 0), ((1,), 3), ((), 3), ((1,), 3), ((1, 2), 4)]:
        with target.build([[group]], full_graph=True):
            builder.tasks = tuple(DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, g) for g in groups)
        assert len(allocations) == total
        assert allocations.count("stream") == int(total > 0)
        target.begin_forward()
        target.finish()
        target.reset_after_recovery()
        assert len(allocations) == total


def test_auxiliary_outside_graph_joins_before_capture_and_each_replay(executor_env):
    _, calls, allocations = executor_env
    allocations.clear()
    target = device_metadata.TargetDeviceMetadata()
    builder = Builder()
    group = SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda _: builder)
    producers = []
    callbacks = []

    def build(**kwargs):
        def captured():
            producers.append("captured")

        callbacks.append(ref(captured))
        builder.tasks = (
            DeviceMetadataTask(DeviceMetadataStage.ATTENTION, captured, 10),
            DeviceMetadataTask(
                DeviceMetadataStage.INDEXER,
                lambda: producers.append("outside"),
                20,
                MetadataPolicy(in_graph=False, use_aux_stream=True),
            ),
        )
        return {}

    for capture in (True, False, False):
        calls.clear()
        producers.clear()
        target.run_build(build, attn_groups=[[group]], full_graph_mode=True, for_cudagraph_capture=capture)
        assert producers == ["outside"]
        assert (callbacks[-1]() is not None) is capture
        if capture:
            assert not target.executor.submission_in_flight
            target.begin_forward()
            assert producers == ["outside", "captured"]
            target.finish()
        else:
            assert target.executor.submission_in_flight
            target.before_replay()
            assert not target.executor.submission_in_flight
            assert [event[:2] for event in calls].count(("model", "wait")) == 1
            target.finish_replay()
            assert producers == ["outside"]
        assert callbacks[-1]() is None
    assert allocations.count("stream") == 1


def test_replay_refresh_keeps_external_tasks_and_legacy_providers(executor_env):
    target = device_metadata.TargetDeviceMetadata()
    calls = []

    class RefreshBuilder(Builder):
        @contextmanager
        def prepare_device_metadata_replay(self):
            calls.append("refresh")
            yield

    builder, legacy = RefreshBuilder(), Builder()
    groups = [SimpleNamespace(metadata_builders=[b], get_metadata_builder=lambda _, b=b: b) for b in (builder, legacy)]

    def build(**kwargs):
        if builder.enabled:
            calls.append("register")
            builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: calls.append("captured"), 1),)
        assert legacy.enabled
        legacy.tasks = (
            DeviceMetadataTask(
                DeviceMetadataStage.INDEXER,
                lambda: calls.append("external"),
                2,
                MetadataPolicy(in_graph=False, use_aux_stream=True),
            ),
        )
        return {}

    target.run_build(build, attn_groups=[groups], for_cudagraph_capture=True)
    target.begin_forward()
    target.finish()
    assert calls == ["register", "external", "captured"]
    # A legacy caller can enter capture after requesting FULL without a phase.
    calls.clear()
    target.run_build(build, attn_groups=[groups], full_graph_mode=True)
    assert not target.executor.submission_in_flight
    target.begin_forward()
    target.finish()
    assert calls == ["register", "external", "captured"]
    for _ in range(2):
        calls.clear()
        target.run_build(build, attn_groups=[groups], full_graph_mode=True, for_cudagraph_capture=False)
        target.before_replay()
        target.finish_replay()
        assert calls == ["refresh", "external"]
        assert not target.executor.submission_in_flight


def test_build_failure_clears_provider(state):
    builder = Builder()
    with pytest.raises(ValueError), execution(state):
        prepare(state, builder, fail=True)
    assert not builder.enabled and builder.tasks == ()
    assert state.executor.calls == []


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_failed_provider_scope_does_not_leak_graph_tasks(state, phase):
    class BrokenBuilder(Builder):
        @contextmanager
        def defer_device_metadata(self, *, in_graph=False):
            with super().defer_device_metadata(in_graph=in_graph):
                if phase == "enter":
                    self.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda: None, 1),)
                    raise LookupError(phase)
                yield
                raise LookupError(phase)

    builder = BrokenBuilder()
    with pytest.raises(LookupError, match=phase):
        prepare(state, builder, full=True)
    assert not builder.tasks
    with state.build([], full_graph=True):
        pass
    state.begin_forward()
    assert state.executor.calls == []


@pytest.mark.parametrize("fail_cleanup", [False, True])
def test_collection_failure_does_not_leak_tasks_into_next_batch(executor_env, fail_cleanup):
    class BrokenBuilder(Builder):
        failed = False

        def take_device_metadata_tasks(self):
            if not self.failed:
                self.failed = True
                raise LookupError("collection failed")
            if fail_cleanup:
                raise RuntimeError("cleanup failed")
            return super().take_device_metadata_tasks()

    state = device_metadata.TargetDeviceMetadata()
    calls = []
    builders = [Builder(), BrokenBuilder(), Builder()]
    groups = [SimpleNamespace(metadata_builders=[b], get_metadata_builder=lambda _, b=b: b) for b in builders]
    with pytest.raises(LookupError, match="collection failed"), state.build([groups], full_graph=True):
        for i, builder in enumerate(builders):
            builder.tasks = (DeviceMetadataTask(DeviceMetadataStage.ATTENTION, lambda i=i: calls.append(i), i),)
    assert not builders[-1].tasks
    if fail_cleanup:
        state.reset_after_recovery()
        with pytest.raises(RuntimeError, match="recreate the builders"):
            prepare(state, Builder())
    else:
        with state.build([groups], full_graph=True):
            pass
        state.begin_forward()
        state.finish()
        assert calls == []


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
        attn_groups=[[SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda _: builder)]],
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

    from vllm_ascend.utils import vllm_version_is
    from vllm_ascend.worker.v2 import aclgraph_utils

    prepare(state, Builder(), full=True)
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.model_runner = SimpleNamespace()
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)

    def fail(*args, **kwargs):
        if vllm_version_is("0.35.0"):
            assert "pp_handler" not in kwargs
        else:
            assert kwargs["pp_handler"] is None
        raise ValueError("capture input preparation failed")

    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "capture", fail)
    with pytest.raises(ValueError, match="capture input preparation"):
        manager.capture(torch.nn.Identity(), SimpleNamespace(device_metadata=state), None, None, None, [], None)
    # A new preparation succeeds; stale work from the failed capture is gone.
    prepare(state, Builder(), full=True)
    state.finish()
    assert state.executor.calls == []
