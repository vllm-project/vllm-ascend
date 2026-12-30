# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend pipeline-parallel communication backend."""

from collections import deque
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import pp_transport
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.distributed.pp_transport import AsyncIntermediateTensors, NcclTransport
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

PP_SEND_MAX_INFLIGHT_BATCHES = 2
PP_RECV_MAX_INFLIGHT_BATCHES = 2


class PPSendRuntime:
    """Submit eager PP sends with at most two in-flight batches.

    Call wait_for_slot() before computing the next batch. Completion events
    bound queued sends; the coordinator retains the payload tensors.
    """

    def __init__(self, device: torch.device) -> None:
        self._stream = torch.npu.Stream(device=device)
        self._pending: deque[Any] = deque()

    def wait_for_slot(self) -> None:
        """Leave one slot for the batch about to compute."""
        while self._pending and self._pending[0].query():
            self._pending.popleft()
        if len(self._pending) == PP_SEND_MAX_INFLIGHT_BATCHES:
            self._pending[0].synchronize()
            self._pending.popleft()

    def send(self, tensors: Mapping[str, Any], submit: Callable[[Mapping[str, Any]], None]) -> None:
        """Submit a tensor dictionary after its producer.

        Args:
            tensors: Payload retained by the coordinator until transfer completion.
            submit: Backend send callable that orders completion on the current stream.
        """
        self._stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self._stream):
            submit(tensors)
            done = torch.npu.Event()
            done.record(self._stream)
        self._pending.append(done)

    def drain(self) -> None:
        """Wait for all work on the send stream."""
        self._stream.synchronize()
        self._pending.clear()


class _PendingReceive:
    """Delay backend synchronization until the runner accesses received inputs."""

    def __init__(self, device_module, received, stream):
        self.device_module = device_module
        self.stream = stream
        self.received = received
        self.consumed = False
        self.done = device_module.Event()

    def wait(self):
        if self.consumed:
            return
        # Keep reconstruction on the allocation stream; only the final inputs
        # cross to the consumer stream and need allocator lifetime tracking.
        with self.device_module.stream(self.stream):
            self.received.wait_for_comm()
        consumer = self.device_module.current_stream()
        consumer.wait_stream(self.stream)
        for tensor in self.received.tensors.values():
            if hasattr(tensor, "device") and tensor.device.type == "npu":
                tensor.record_stream(consumer)
        self.consumed = True


class PPRecvRuntime:
    """Submit PP receives on a dedicated stream with at most two live batches.

    Receive storage is allocated from transport metadata. The limit includes
    the active batch and earlier batches still used by device computation.
    Call mark_consumed() after submitting each batch's input reads.
    """

    def __init__(
        self,
        device_module: Any,
    ):
        self._device_module = device_module
        self._comm_stream = device_module.Stream()
        self._pending: deque[Any] = deque()
        self._active: _PendingReceive | None = None

    def receive(self, submit: Callable[[], IntermediateTensors]) -> IntermediateTensors:
        """Submit the backend receive independently of the compute stream."""
        if self._active is not None:
            raise RuntimeError("Mark the preceding PP input consumed before receiving again")
        while self._pending and self._pending[0].query():
            self._pending.popleft()
        if len(self._pending) == PP_RECV_MAX_INFLIGHT_BATCHES:
            self._pending[0].synchronize()
            self._pending.popleft()
        with self._device_module.stream(self._comm_stream):
            received = submit()
        pending = self._active = _PendingReceive(self._device_module, received, self._comm_stream)
        tensors: dict[str, Any] = {}
        return AsyncIntermediateTensors(
            tensors,
            comm_handles=[pending],
            comm_postprocess=[lambda: tensors.update(received.tensors)],
        )

    def mark_consumed(self):
        """Track input-read completion without retaining the consumed batch.

        The caller must have waited for the active receive before submitting
        computation. record_stream() protects input storage after references
        are released; completion events bound the number of live batches.
        """
        if self._active is None:
            return
        if not self._active.consumed:
            raise RuntimeError("Wait for the PP receive before marking it consumed")
        self._active.done.record(self._device_module.current_stream())
        self._pending.append(self._active.done)
        self._active = None

    def drain(self):
        """Finish active transport and device work before releasing inputs."""
        if self._active is not None:
            self._active.wait()
        self._device_module.synchronize()
        self._active = None
        self._pending.clear()


class HcclTransport(NcclTransport):
    """HCCL transport with bounded send and receive overlap."""

    def __init__(self, pp_group: GroupCoordinator, recv_specs: dict) -> None:
        super().__init__(pp_group, recv_specs)
        self._send_runtime: PPSendRuntime | None = None
        self._recv_runtime: PPRecvRuntime | None = None if pp_group.is_first_rank else PPRecvRuntime(torch.npu)

    def configure_send_overlap(self, graph_manager: "ModelCudaGraphManager", model: Any, device: torch.device) -> None:
        """Overlap eager sends only when the next batch cannot overwrite the payload."""
        if (
            not graph_manager.is_last_pp_rank
            and graph_manager.cudagraph_mode == CUDAGraphMode.NONE
            and graph_manager.ubatch_runner is None
            and not getattr(getattr(model, "model", model), "send_pp_topk_indices", False)
        ):
            self._send_runtime = PPSendRuntime(device)

    def before_forward(self) -> None:
        if self._send_runtime is not None:
            self._send_runtime.wait_for_slot()

    def send(self, tensors: dict, pp_group: GroupCoordinator) -> None:
        if self._send_runtime is None:
            super().send(tensors, pp_group)
        else:
            send = super().send
            wait_sends = super().wait_sends

            def submit(tensors):
                send(tensors, pp_group)
                wait_sends()

            self._send_runtime.send(tensors, submit)

    def recv(self, pp_group: GroupCoordinator) -> IntermediateTensors:
        if self._recv_runtime is None:
            return super().recv(pp_group)
        recv = super().recv
        return self._recv_runtime.receive(lambda: recv(pp_group))

    def mark_consumed(self) -> None:
        if self._recv_runtime is not None:
            self._recv_runtime.mark_consumed()

    def drain(self) -> None:
        if self._send_runtime is not None:
            self._send_runtime.drain()
        if self._recv_runtime is not None:
            self._recv_runtime.drain()


# Let the upstream factory select backends using the HCCL implementation.
pp_transport.NcclTransport = HcclTransport  # type: ignore[misc]
create_pp_transport = pp_transport.create_pp_transport
