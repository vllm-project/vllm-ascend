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
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, get_forward_context, is_forward_context_available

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


@dataclass(frozen=True, slots=True)
class DeviceMetadataTask:
    stage: DeviceMetadataStage
    run: Callable[[], None]
    group_id: int


@runtime_checkable
class DeviceMetadataTaskProvider(Protocol):
    def enable_device_metadata(self) -> None: ...

    def take_device_metadata_tasks(self) -> tuple[DeviceMetadataTask, ...]: ...


class DeviceMetadataExecutor:
    """Submit device metadata tasks on a worker-owned NPU stream."""

    def __init__(self, *, capture_producers: bool = False) -> None:
        # MRV1 keeps its graph-external producer protocol unchanged. MRV2
        # captures both sides of the dependency and joins them in one graph.
        self.capture_producers = capture_producers
        self.stream = torch.npu.Stream()
        self._inputs_ready = torch.npu.Event()
        self._stage_ready: dict[tuple[DeviceMetadataStage, int], torch.npu.Event] = {}
        self._external_stage_ready: dict[tuple[BatchDescriptor, DeviceMetadataStage, int], torch.npu.ExternalEvent] = {}
        self._external_frontiers: dict[BatchDescriptor, set[tuple[DeviceMetadataStage, int]]] = {}
        self._buffer_reusable = torch.npu.Event()
        self._has_reuse_fence = False
        self._submission_in_flight = False
        self._waited_stages: set[tuple[DeviceMetadataStage, int]] = set()
        self._batch_descriptor: BatchDescriptor | None = None
        # Reuse each SAS group's first-consumption order across batch shapes.
        self._attention_order: dict[int, int] = {}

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
        # The submission protocol follows the caller's routing: a descriptor
        # submits graph-external producers whose in-graph consumers wait
        # through external events (non-breakable PIECEWISE); without one the
        # producers are either eager or captured in-graph (FULL).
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
        if expected_frontiers is not None:
            if not submitted_frontiers <= expected_frontiers:
                # A capture-time step runs no prefill, so the first prefill
                # after capture can legitimately add producers to a captured
                # descriptor (e.g. the global C2 metadata when PCP decode
                # sharding is disabled): no captured in-graph wait binds the
                # additions, so the captured wait set is unchanged. Grow the
                # descriptor's frontier set monotonically; later steps may
                # drop the additions again.
                self._external_frontiers[batch_descriptor] = expected_frontiers | submitted_frontiers
            # A PCP rank replaying a padded bucket can hold zero local tokens:
            # the runtime builder drops that rank's local producers while the
            # captured in-graph waits still bind to every captured frontier.
            # Their metadata is vacuously ready with no local work, so signal
            # the dropped frontiers instead of failing a valid replay.
            self._complete_external_frontiers(batch_descriptor, expected_frontiers - submitted_frontiers)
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
        with torch.npu.stream(self.stream), _device_metadata_submission_scope():
            self.stream.wait_event(self._inputs_ready)
            if self._has_reuse_fence and not self.capture_producers:
                self.stream.wait_event(self._buffer_reusable)

            task_index = 0
            for stage in DeviceMetadataStage:
                while task_index < len(ordered_tasks) and ordered_tasks[task_index].stage == stage:
                    task = ordered_tasks[task_index]
                    task.run()
                    frontier = (stage, task.group_id)
                    if batch_descriptor is None:
                        self._stage_ready[frontier].record(self.stream)
                    else:
                        self._external_stage_ready[(batch_descriptor, *frontier)].record(self.stream)
                    task_index += 1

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

    def join(self) -> None:
        """Order the caller's stream behind every producer of the submission.

        A completion fence for producers the captured pieces do not consume:
        one added by the first prefill after capture, or one whose consumer
        early-returns. Such a producer can still be reading this step's
        inputs when the replay finishes, so the next batch must not rebuild
        them first. Stream-ordered only: no host synchronization, and no
        external-event wait or reset that a pending replay still holds.
        """
        if not self._submission_in_flight:
            raise RuntimeError("No device metadata submission is in flight")
        torch.npu.current_stream().wait_stream(self.stream)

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

    def _complete_external_frontiers(
        self,
        batch_descriptor: BatchDescriptor,
        frontiers: Iterable[tuple[DeviceMetadataStage, int]],
    ) -> None:
        # Recording on the caller's stream signals the events before the
        # replayed graph launches, so its captured waits pass immediately.
        for frontier in frontiers:
            self._external_stage_ready[(batch_descriptor, *frontier)].record(torch.npu.current_stream())

    def complete_frontiers(self, batch_descriptor: BatchDescriptor) -> None:
        """Signal every captured frontier of a descriptor without producers.

        A PCP rank with no local tokens builds no tasks, yet its padded-bucket
        replay still waits on the descriptor's captured in-graph frontiers;
        with no local tokens their metadata is vacuously ready.
        """
        self._complete_external_frontiers(batch_descriptor, self._external_frontiers.get(batch_descriptor, ()))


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


def _forward_batch_descriptor() -> BatchDescriptor | None:
    """Batch descriptor of the active PIECEWISE forward, else None.

    The capture loop and the runtime runner put a batch descriptor on the
    forward context only for PIECEWISE steps. It keys the graph-external
    events of a piecewise submission: the compiled pieces capture their
    consumers while the producers run on the executor stream outside every
    captured model, so only ACL_EVENT_WAIT_EXTERNAL-style waits are legal
    inside those graphs.
    """
    if not is_forward_context_available():
        return None
    context = get_forward_context()
    if getattr(context, "cudagraph_runtime_mode", None) != CUDAGraphMode.PIECEWISE:
        return None
    descriptor = getattr(context, "batch_descriptor", None)
    if descriptor is None:
        raise RuntimeError(
            "PIECEWISE forward is missing its batch descriptor; device metadata cannot key graph-external events"
        )
    return descriptor


class TargetDeviceMetadata:
    """Target-owned producer stream, isolated from DSpark's metadata builders.

    FULL warmup/capture runs producers in ModelWithContext.forward; replay runs
    those captured nodes, not Python builders. Inputs/outputs remain in the
    builders' persistent padded buffers. Eager execution submits after prepare.
    Every producer is joined before the next async step may reuse its inputs.
    """

    def __init__(self):
        self.executor = DeviceMetadataExecutor(capture_producers=True)
        self._tasks: tuple[DeviceMetadataTask, ...] = ()
        self._deferred_pending = False
        self._failed = False

    def run_build(self, build_fn, **kwargs):
        full_graph = kwargs.get("full_graph_mode", False) or kwargs.get("for_cudagraph_capture", False)
        # Popped here so attention builders never see this vllm-ascend flag.
        defer_submission = kwargs.pop("defer_metadata_submission", False)
        with self.build(kwargs["attn_groups"], full_graph, defer_submission):
            metadata = build_fn(**kwargs)
            for resource in metadata.values():
                resource.device_metadata_executor = self.executor
            return metadata

    @contextmanager
    def build(self, attn_groups, full_graph: bool, defer_submission: bool = False):
        if self._failed:
            raise RuntimeError("Metadata producer failed; recreate the target model state before retrying")
        if self.executor.submission_in_flight or self._deferred_pending:
            raise RuntimeError("Target metadata was not retired before rebuilding inputs")
        providers = {
            id(builder): builder
            for groups in attn_groups
            for group in groups
            for builder in (group.get_metadata_builder(0),)
            if hasattr(builder, "defer_device_metadata")
        }
        with ExitStack() as stack:
            for provider in providers.values():
                stack.enter_context(provider.defer_device_metadata(in_graph=full_graph))
            try:
                yield
            except BaseException:
                for provider in providers.values():
                    provider.take_device_metadata_tasks()
                raise
            self._tasks = tuple(
                task for provider in providers.values() for task in provider.take_device_metadata_tasks()
            )
        if self._tasks and (full_graph or defer_submission):
            # Deferred: a warmup/capture forward, a piecewise graph run or a
            # graph replay retires them.
            self._deferred_pending = True
        if not full_graph and not defer_submission:
            self.begin_forward()

    def begin_forward(self):
        """Called inside target graph warmup/capture, or after eager prepare."""
        if self.executor.submission_in_flight:
            return
        batch_descriptor = _forward_batch_descriptor()
        if not self._tasks:
            # An empty PCP rank replays a padded bucket whose captured
            # in-graph waits still bind to the descriptor's frontiers even
            # though the runtime builder produced no local tasks.
            if batch_descriptor is not None:
                self.executor.complete_frontiers(batch_descriptor)
            return
        self._deferred_pending = False
        try:
            if batch_descriptor is None:
                self.executor.submit(self._tasks)
            else:
                # Non-breakable PIECEWISE: the pieces capture themselves
                # without the executor stream, so producers stay
                # graph-external and in-graph waits use external events.
                self.executor.submit(self._tasks, batch_descriptor)
        except BaseException:
            self._failed = True
            if self.executor.submission_in_flight:
                torch.npu.current_stream().wait_stream(self.executor.stream)
                self.executor.release()
            self._tasks = ()
            raise

    def finish(self):
        if self.executor.submission_in_flight:
            if not self.executor.uses_external_events:
                # Capture the join too, including any producer without a
                # consumer in a dummy path. Never globally synchronize the
                # device/host.
                for task in self._tasks:
                    self.executor.wait(task.stage, task.group_id)
            else:
                # In-graph external waits only join the producers the
                # captured pieces consume. A producer without one (added by
                # the first prefill after capture, or left unconsumed by an
                # indexer early return) may still be reading this step's
                # inputs, so fence the whole submission into the caller's
                # stream before the next batch rebuilds them.
                self.executor.join()
            self.executor.release()
            # One prepare_attn can feed multiple forwards: the non-breakable
            # PIECEWISE capture runs warmup and capture on a single
            # preparation. Keep the tasks so the next begin_forward() can
            # re-submit them; the next build() retires them.
        else:
            # Drain without a live submission: nothing to re-submit.
            self._tasks = ()
            self._deferred_pending = False

    def finish_replay(self):
        # Producers, waits and joins are all graph nodes. Runtime preparation
        # only refreshed their persistent inputs; do not re-submit on the host.
        if self.executor.submission_in_flight:
            raise RuntimeError("Graph-side metadata was unexpectedly submitted outside capture")
        self._tasks = ()
        self._deferred_pending = False
