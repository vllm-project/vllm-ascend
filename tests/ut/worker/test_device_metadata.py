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
from unittest.mock import Mock

import pytest
import torch
from vllm.compilation.cudagraph_pool import capture_outside_cumem_pool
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
    tasks = ()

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
    manager.pool = (0, 0)
    manager.vllm_config = SimpleNamespace(model_config=None)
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


@pytest.mark.parametrize(
    "mode",
    [CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE],
    ids=lambda mode: mode.name,
)
@pytest.mark.parametrize(
    "offload,profile_only,use_camem",
    [(True, False, True), (True, True, False), (False, False, False)],
    ids=["opted-in", "profile-only", "opted-out"],
)
def test_capture_uses_camem_only_for_graph_offload(monkeypatch, mode, offload, profile_only, use_camem):
    from vllm_ascend.compilation.updatable_graph import UpdatableGraph
    from vllm_ascend.worker.v2 import aclgraph_utils

    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            enable_sleep_mode=True, sleep_mode_backend="camem", sleep_mode_offload_cudagraph=offload
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=None,
    )
    resident_pool, camem_pool, private_pool = (0, 0), (0, 1), (0, 2)
    manager.pool = resident_pool
    get_pool = Mock(return_value=nullcontext(camem_pool))
    get_allocator = Mock(return_value=SimpleNamespace(cudagraph_pool=get_pool))
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)
    monkeypatch.setattr(aclgraph_utils.CaMemAllocator, "get_instance", get_allocator)

    # The CPU suite can replace torch.npu after UpdatableGraph binds its base class.
    graph_base = UpdatableGraph.__base__
    begin = Mock()
    monkeypatch.setattr(graph_base, "capture_begin", begin, raising=False)
    monkeypatch.setattr(graph_base, "capture_end", Mock(), raising=False)

    def captured_pool(pool):
        graph = UpdatableGraph()
        graph.capture_begin(pool=pool)
        graph.capture_end()
        return begin.call_args.kwargs["pool"]

    def capture(self, *args, **kwargs):
        assert self.pool == (camem_pool if use_camem else resident_pool)
        # Piecewise wrappers cache the shared pool before the manager starts capture.
        assert captured_pool(resident_pool) == self.pool
        assert captured_pool(private_pool) == private_pool
        assert captured_pool(None) is None

    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "capture", capture)
    with capture_outside_cumem_pool() if profile_only else nullcontext():
        manager.capture(torch.nn.Identity(), SimpleNamespace(), None, None, None, [], None)

    assert manager.pool == resident_pool
    assert captured_pool(resident_pool) == resident_pool
    if use_camem:
        get_allocator.assert_called_once_with()
        get_pool.assert_called_once_with()
        with pytest.raises(RuntimeError, match="capture failed"), manager._camem_capture_pool():
            assert manager.pool == camem_pool
            assert captured_pool(resident_pool) == camem_pool
            raise RuntimeError("capture failed")
        assert manager.pool == resident_pool
        assert captured_pool(resident_pool) == resident_pool
    else:
        get_allocator.assert_not_called()
