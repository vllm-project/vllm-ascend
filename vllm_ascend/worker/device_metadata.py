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

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, runtime_checkable

import torch
from vllm.forward_context import BatchDescriptor, get_forward_context, is_forward_context_available
from vllm.logger import logger

_metadata_submission: ContextVar[object | None] = ContextVar("metadata_submission", default=None)


def get_device_metadata_submission() -> object | None:
    """Identify one producer submission; None means no sharing scope."""
    return _metadata_submission.get()


@contextmanager
def _device_metadata_submission_scope() -> Iterator[None]:
    token = _metadata_submission.set(object())
    try:
        yield
    finally:
        _metadata_submission.reset(token)


class DeviceMetadataStage(IntEnum):
    COMPRESSOR = 0
    ATTENTION = 1
    INDEXER = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class MetadataPolicy:
    """Choose capture and stream independently for one shared result.

    Eager builds only honor the stream choice. FULL builds join uncaptured
    auxiliary work before replay, so no graph node waits on a host-side event.
    """

    in_graph: bool
    use_aux_stream: bool

    def __post_init__(self) -> None:
        if not isinstance(self.in_graph, bool) or not isinstance(self.use_aux_stream, bool):
            raise TypeError("in_graph and use_aux_stream must be bool")

    def resolve(self, *, enabled: bool, full_graph: bool) -> "MetadataPolicy":
        """Choose where to run a producer. Its consumer determines the input shape."""
        if not enabled:
            return INLINE_POLICY
        if not full_graph:
            return EXTERNAL_AUX_POLICY if self.use_aux_stream else INLINE_POLICY
        return self

    def wait_at_consumer(self, *, full_graph: bool) -> bool:
        return self.use_aux_stream and (self.in_graph or not full_graph)

    @property
    def deferred(self) -> bool:
        return self.in_graph or self.use_aux_stream


INLINE_POLICY = MetadataPolicy(in_graph=False, use_aux_stream=False)
EXTERNAL_AUX_POLICY = MetadataPolicy(in_graph=False, use_aux_stream=True)
CAPTURED_AUX_POLICY = MetadataPolicy(in_graph=True, use_aux_stream=True)


@dataclass(frozen=True, slots=True)
class DeviceMetadataTask:
    stage: DeviceMetadataStage
    run: Callable[[], None]
    group_id: int
    policy: MetadataPolicy = CAPTURED_AUX_POLICY


def _run_task(task: DeviceMetadataTask, *, stream: str) -> None:
    """Log producer failures without reading device buffers or replacing the exception."""
    try:
        task.run()
    except Exception:
        logger.error(
            "Metadata producer failed (producer=%s, stage=%s, group=%s, stream=%s, requested_in_graph=%s)",
            getattr(task.run, "__qualname__", type(task.run).__qualname__),
            task.stage.name,
            task.group_id,
            stream,
            task.policy.in_graph,
        )
        raise


@runtime_checkable
class DeviceMetadataTaskProvider(Protocol):
    def enable_device_metadata(self) -> None: ...

    def take_device_metadata_tasks(self) -> tuple[DeviceMetadataTask, ...]: ...


class DeviceMetadataExecutor:
    """Submit device metadata tasks on a worker-owned NPU stream."""

    def __init__(self, *, capture_producers: bool = False) -> None:
        # MRV1 keeps its graph-external producer protocol. MRV2 joins each
        # submission entirely outside or entirely inside the graph.
        self.capture_producers = capture_producers
        self.stream: torch.npu.Stream | None = None
        self._inputs_ready: torch.npu.Event
        if not capture_producers:
            # Preserve the graph-external executor's initialization order.
            self.ensure_stream()
            self._buffer_reusable = torch.npu.Event()
        self._stage_ready: dict[tuple[DeviceMetadataStage, int], torch.npu.Event] = {}
        self._external_stage_ready: dict[tuple[BatchDescriptor, DeviceMetadataStage, int], torch.npu.ExternalEvent] = {}
        self._external_frontiers: dict[BatchDescriptor, set[tuple[DeviceMetadataStage, int]]] = {}
        self._has_reuse_fence = False
        self._submission_in_flight = False
        self._waited_stages: set[tuple[DeviceMetadataStage, int]] = set()
        self._batch_descriptor: BatchDescriptor | None = None
        # Reuse each SAS group's first-consumption order across batch shapes.
        self._attention_order: dict[int, int] = {}

    def ensure_stream(self) -> "torch.npu.Stream":
        """Reserve the producer stream once, outside graph capture."""
        if self.stream is None:
            stream = torch.npu.Stream()
            self._inputs_ready = torch.npu.Event()
            self.stream = stream
        return self.stream

    def prepare_capture(self, tasks: Iterable[DeviceMetadataTask]) -> None:
        """Allocate only the events needed by this graph's auxiliary producers."""
        for task in tasks:
            if task.policy.use_aux_stream:
                self.ensure_stream()
                frontier = (task.stage, task.group_id)
                if frontier not in self._stage_ready:
                    self._stage_ready[frontier] = torch.npu.Event()

    @property
    def submission_in_flight(self) -> bool:
        return self._submission_in_flight

    @property
    def uses_external_events(self) -> bool:
        return self._batch_descriptor is not None

    def submit(
        self,
        tasks: Iterable[DeviceMetadataTask],
        batch_descriptor: BatchDescriptor | None = None,
    ) -> None:
        if self.capture_producers and batch_descriptor is not None:
            raise ValueError("Graph-side producers must not use graph-external events")
        if self._submission_in_flight:
            raise RuntimeError("The previous device metadata submission has not been released")
        ordered_tasks = sorted(
            tasks,
            key=lambda task: (
                task.stage,
                self._attention_order.get(task.group_id, len(self._attention_order))
                if task.stage == DeviceMetadataStage.ATTENTION
                else 0,
            ),
        )
        if not ordered_tasks:
            raise ValueError("At least one device metadata task is required")
        # Graph waits bind to event keys, independently of producer order.
        submitted_frontiers = {(task.stage, task.group_id) for task in ordered_tasks}
        expected_frontiers = self._external_frontiers.get(batch_descriptor) if batch_descriptor is not None else None
        if expected_frontiers is not None and expected_frontiers != submitted_frontiers:
            raise RuntimeError("Device metadata frontiers changed for an existing full-graph batch descriptor")
        stream = self.ensure_stream()
        for task in ordered_tasks:
            frontier = (task.stage, task.group_id)
            external_frontier = (batch_descriptor, *frontier) if batch_descriptor is not None else None
            if external_frontier is not None and external_frontier not in self._external_stage_ready:
                self._external_stage_ready[external_frontier] = torch.npu.ExternalEvent()
            elif external_frontier is None and frontier not in self._stage_ready:
                self._stage_ready[frontier] = torch.npu.Event()
        if batch_descriptor is not None and expected_frontiers is None:
            self._external_frontiers[batch_descriptor] = submitted_frontiers

        self._submission_in_flight = True
        self._batch_descriptor = batch_descriptor
        self._waited_stages.clear()
        self._inputs_ready.record(torch.npu.current_stream())
        with torch.npu.stream(stream), _device_metadata_submission_scope():
            stream.wait_event(self._inputs_ready)
            if self._has_reuse_fence and not self.capture_producers:
                stream.wait_event(self._buffer_reusable)

            for task in ordered_tasks:
                _run_task(task, stream="auxiliary")
                frontier = (task.stage, task.group_id)
                if batch_descriptor is None:
                    self._stage_ready[frontier].record(stream)
                else:
                    self._external_stage_ready[(batch_descriptor, *frontier)].record(stream)

    def wait(self, stage: DeviceMetadataStage, group_id: int) -> None:
        if not self._submission_in_flight:
            raise RuntimeError("No device metadata submission is in flight")
        frontier = (stage, group_id)
        if frontier not in self._waited_stages:
            stream = torch.npu.current_stream()
            if self._batch_descriptor is None:
                stream.wait_event(self._stage_ready[frontier])
            else:
                event = self._external_stage_ready[(self._batch_descriptor, *frontier)]
                event.wait(stream)
                event.reset(stream)
            self._waited_stages.add(frontier)
            if stage == DeviceMetadataStage.ATTENTION:
                self._attention_order.setdefault(group_id, len(self._attention_order))

    def release(self) -> None:
        if not self._submission_in_flight:
            raise RuntimeError("No device metadata submission is in flight")
        if not self.capture_producers:
            self._buffer_reusable.record(torch.npu.current_stream())
            self._has_reuse_fence = True
        # Captured producers are joined before release. The next input-ready
        # event follows all consumers on the main stream and fences reuse.
        self._submission_in_flight = False
        self._batch_descriptor = None

    def reset_after_recovery(self) -> None:
        """Retire failed fences after coordinated device restart and sync."""
        self._submission_in_flight = False
        self._has_reuse_fence = False
        self._batch_descriptor = None
        self._waited_stages.clear()


def wait_for_device_metadata(stage: DeviceMetadataStage, group_id: int) -> None:
    if not is_forward_context_available():
        return
    context = get_forward_context()
    executor = getattr(context, "device_metadata_executor", None)
    if executor is None:
        # MRV2 carries the producer with the attention metadata for this
        # forward. Draft metadata cannot inherit a target execution scope.
        metadata = getattr(context, "attn_metadata", None)
        if isinstance(metadata, dict):
            resource = next(iter(metadata.values()), None)
            executor = getattr(resource, "device_metadata_executor", None)
    if executor is not None:
        executor.wait(stage, group_id)


class TargetDeviceMetadata:
    """Manage one target per KV initialization, isolated from draft builders.

    FULL builds submit uncaptured producers before replay. ModelWithContext
    captures the remaining producers and their waits. Eager execution submits
    after prepare. The builders own the persistent input and output buffers.
    Every producer is joined before the next async step may reuse its inputs.
    """

    def __init__(self):
        self.executor = DeviceMetadataExecutor(capture_producers=True)
        self.producer_stream_factory = self.executor.ensure_stream
        self._capture_tasks: list[DeviceMetadataTask] = []
        self._submitted: list[DeviceMetadataTask] = []
        self._replaying = False
        self._producer_failed = False
        self._discard_failed = False

    @property
    def producer_stream(self) -> "torch.npu.Stream | None":
        """Inspect the current stream without reserving resources."""
        return self.executor.stream

    def run_build(self, build_fn, **kwargs):
        for_capture = kwargs.get("for_cudagraph_capture")
        full_graph = kwargs.get("full_graph_mode", False) or bool(for_capture)
        # FULL without a phase may still enter capture. Join external work
        # before returning and keep graph callbacks until forward or cleanup.
        with self.build(kwargs["attn_groups"], full_graph, for_replay=for_capture is False):
            metadata = build_fn(**kwargs)
            for resource in metadata.values():
                resource.device_metadata_executor = self.executor
            return metadata

    @contextmanager
    def build(self, attn_groups, full_graph: bool, *, for_replay: bool = False):
        """Collect tasks from target builders.

        Builders may provide a prepare_device_metadata_replay() context to
        refresh persistent inputs without registering graph-side tasks again.
        It replaces defer_device_metadata only for FULL replay preparation.
        take_device_metadata_tasks() must drain its queue and tolerate an
        empty queue during cleanup after another builder fails.
        """
        from vllm.v1.worker.utils import groups_with_metadata_builders

        if self._discard_failed:
            raise RuntimeError("Metadata cleanup failed; recreate the builders and target model state")
        if self._producer_failed:
            raise RuntimeError("Metadata producer failed; recreate the target model state before retrying")
        if self.executor.submission_in_flight or self._capture_tasks or self._replaying:
            raise RuntimeError("Target metadata was not retired before rebuilding inputs")
        replay = full_graph and for_replay
        providers = {
            id(builder): builder
            for groups in attn_groups
            for group in groups_with_metadata_builders(groups)
            for builder in (group.get_metadata_builder(0),)
            if hasattr(builder, "defer_device_metadata")
        }
        ready = []
        try:
            with ExitStack() as stack:
                for provider in providers.values():
                    refresh = getattr(provider, "prepare_device_metadata_replay", None) if replay else None
                    scope = refresh() if refresh is not None else provider.defer_device_metadata(in_graph=full_graph)
                    stack.enter_context(scope)
                yield
                for provider in providers.values():
                    for task in provider.take_device_metadata_tasks():
                        if not full_graph or not task.policy.in_graph:
                            ready.append(task)
                        elif not replay:
                            self._capture_tasks.append(task)
            if self._capture_tasks:
                self.executor.prepare_capture(self._capture_tasks)
        except BaseException:
            # A failed scope or take can leave callbacks on either side.
            self._capture_tasks.clear()
            for provider in providers.values():
                try:
                    provider.take_device_metadata_tasks()
                except Exception:
                    self._discard_failed = True
                    logger.exception("Failed to discard metadata tasks from %s", type(provider).__name__)
            raise
        self._replaying = replay
        if ready:
            self._submit(ready)
            if full_graph and not replay and self._submitted:
                self._join()

    def before_replay(self) -> None:
        """Order the replay stream after this step's uncaptured auxiliary producers."""
        if self._replaying and self._submitted:
            self._join()

    def begin_forward(self):
        """Capture graph-side producers once. Replay only submits the uncaptured ones in Python."""
        if self._replaying and self._submitted:
            raise RuntimeError("Uncaptured metadata must be joined before graph capture")
        self._replaying = False
        if self._capture_tasks:
            self._submit(self._capture_tasks)
            self._capture_tasks.clear()

    def _submit(self, tasks: list[DeviceMetadataTask]) -> None:
        """Run current-stream work before the input-ready event. Keep only producers to join."""
        try:
            with _device_metadata_submission_scope():
                for task in tasks:
                    if task.policy.use_aux_stream:
                        self._submitted.append(task)
                    else:
                        _run_task(task, stream="current")
            if self._submitted:
                self.executor.submit(self._submitted)
        except BaseException:
            self._producer_failed = True
            if self.executor.submission_in_flight:
                assert self.executor.stream is not None
                torch.npu.current_stream().wait_stream(self.executor.stream)
                self.executor.release()
            self._submitted.clear()
            self._capture_tasks.clear()
            raise

    def _join(self) -> None:
        for task in self._submitted:
            self.executor.wait(task.stage, task.group_id)
        self.executor.release()
        self._submitted.clear()

    def finish(self):
        if self._submitted:
            self._join()
        self._capture_tasks.clear()
        self._replaying = False

    def finish_replay(self):
        if not self._replaying and self.executor.submission_in_flight:
            raise RuntimeError("Graph-side metadata was unexpectedly submitted outside capture")
        self.finish()

    def reset_after_recovery(self) -> None:
        """Retain persistent buffers/events while retiring failed submissions."""
        self.executor.reset_after_recovery()
        self._capture_tasks.clear()
        self._submitted.clear()
        self._replaying = False
        # Device recovery cannot clear a builder's Python task queue.
        self._producer_failed = False
