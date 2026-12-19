# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""One-step pipeline overlap with private send storage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm.distributed.parallel_state import GroupCoordinator, Handle

_GATHER_SHAPES = "_ascend_pp_gather_shapes"


class PPOverlap:
    """Keep a single send slot. The worker waits before overwriting it."""

    def __init__(self) -> None:
        self._buffers: dict[str, torch.Tensor] = {}
        self._send_stream: torch.npu.Stream | None = None
        self._recv_stream: torch.npu.Stream | None = None

    def _stage(self, tensors: dict[str, Any], tp: GroupCoordinator | None) -> dict[str, Any]:
        if _GATHER_SHAPES in tensors:
            raise ValueError(f"Reserved PP metadata key: {_GATHER_SHAPES}")
        shapes: dict[str, torch.Size] = {}
        staged: dict[str, Any] = {_GATHER_SHAPES: shapes}
        for key, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                staged[key] = tensor
                continue
            # Match GroupCoordinator's default split, but copy only the local
            # wire slice. Graph outputs and relayed inputs can both be reused.
            if tp is not None and tp.world_size > 1 and tensor.numel() and tensor.numel() % tp.world_size == 0:
                shapes[key] = tensor.shape
                tensor = tensor.reshape(tp.world_size, -1)[tp.rank_in_group]
            buf = self._buffers.get(key)
            if buf is None or buf.dtype != tensor.dtype or buf.device != tensor.device or buf.numel() < tensor.numel():
                buf = tensor.new_empty((tensor.numel(),))
                self._buffers[key] = buf
            staged[key] = buf[: tensor.numel()].view(tensor.shape).copy_(tensor)
        return staged

    def send(self, pp: GroupCoordinator, tensors: dict[str, Any], tp: GroupCoordinator | None) -> list[Handle]:
        # Snapshot on the producer stream before the next replay can write.
        staged = self._stage(tensors, tp)
        if self._send_stream is None:
            self._send_stream = torch.npu.Stream()
        self._send_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self._send_stream):
            return pp.isend_tensor_dict(staged, all_gather_group=None)

    def recv(
        self, pp: GroupCoordinator, tp: GroupCoordinator | None
    ) -> tuple[dict[str, Any], list[Handle], list[Callable[[], None]]]:
        # Only post receives for a scheduled forward. Metadata still travels
        # through the PP group's CPU channel in the original order.
        if self._recv_stream is None:
            self._recv_stream = torch.npu.Stream()
        main = torch.npu.current_stream()
        with torch.npu.stream(self._recv_stream):
            tensors, handles, postprocess = pp.irecv_tensor_dict(all_gather_group=None)
        assert tensors is not None
        if _GATHER_SHAPES not in tensors:
            raise RuntimeError("pp_comm_overlap must be enabled on all pipeline stages")
        shapes = tensors.pop(_GATHER_SHAPES)
        for tensor in tensors.values():
            if isinstance(tensor, torch.Tensor) and not tensor.is_cpu:
                tensor.record_stream(main)

        # AsyncIntermediateTensors invokes this on first use, after waiting
        # for the HCCL handles. Keep TP collectives on the consumer stream.
        if shapes:
            assert tp is not None

            def gather() -> None:
                for key, shape in shapes.items():
                    tensors[key] = tp.all_gather(tensors[key], dim=0).reshape(shape)

            postprocess.append(gather)
        return tensors, handles, postprocess
