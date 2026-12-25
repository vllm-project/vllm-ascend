# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch same-direction HCCL activation transfers on the existing PP group."""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    Handle,
    TensorMetadata,
    _RetainedHandle,
    _split_tensor_dict,
)


class BatchedPPTransport:
    def __init__(self, pp: GroupCoordinator) -> None:
        self.pp = pp
        self.warmup()

    def warmup(self) -> None:
        # Only two neighbors participate in a batch. Initialize the communicator
        # on every PP rank before the first point-to-point operation.
        dist.barrier(group=self.pp.device_group)

    def _submit(self, tensors: list[torch.Tensor], peer: int, *, send: bool) -> list[Handle]:
        op = dist.isend if send else dist.irecv
        rank = self.pp.ranks[peer]
        handles: list[Handle] = []
        device_tensors = []
        for tensor in tensors:
            if tensor.is_cpu:
                handles.append(op(tensor, rank, group=self.pp.cpu_group))
            else:
                device_tensors.append(tensor)

        group = self.pp.device_group
        if len(device_tensors) > 1:
            ops = [dist.P2POp(op, tensor, rank, group=group) for tensor in device_tensors]
            handles.extend(dist.batch_isend_irecv(ops))
        elif device_tensors:
            handles.append(op(device_tensors[0], rank, group=group))
        return handles

    def _tp_slice(self, key: str, tensor: torch.Tensor, tp: GroupCoordinator | None) -> torch.Tensor:
        if tp is not None and self.pp._should_use_all_gather(key, tensor.numel(), tp, None):
            return tensor.reshape(tp.world_size, -1)[tp.rank_in_group]
        return tensor

    def isend_tensor_dict(
        self, tensor_dict: dict[str, Any], *, all_gather_group: GroupCoordinator | None
    ) -> list[Handle]:
        dst = self.pp.rank_in_group + 1
        metadata, _ = _split_tensor_dict(tensor_dict)
        handles = [self.pp.isend_object(metadata, dst=dst)]
        # HCCL transfers a flat buffer, and the metadata carries no strides.
        tensors = [
            self._tp_slice(key, value, all_gather_group).contiguous()
            for key, value in tensor_dict.items()
            if isinstance(value, torch.Tensor) and value.numel()
        ]
        handles.extend(self._submit(tensors, dst, send=True))
        # Retain the actual wire buffers, including copies of strided slices.
        return [_RetainedHandle(handles, tuple(tensors))]

    def irecv_tensor_dict(
        self, *, all_gather_group: GroupCoordinator | None
    ) -> tuple[dict[str, Any], list[Handle], list[Callable[[], None]]]:
        src = self.pp.rank_in_group - 1
        data: dict[str, Any] = {}
        tensors = []
        postprocess: list[Callable[[], None]] = []
        for key, value in self.pp.recv_object(src=src):
            if not isinstance(value, TensorMetadata):
                data[key] = value
                continue
            full = torch.empty(value.size, dtype=value.dtype, device=value.device)
            if not full.numel():
                data[key] = full
                continue
            tensor = self._tp_slice(key, full, all_gather_group)
            tensors.append(tensor)
            data[key] = tensor
            if tensor is full:
                continue

            def gather(key: str = key, shape: torch.Size = full.shape) -> None:
                assert all_gather_group is not None
                data[key] = all_gather_group.all_gather(data[key], dim=0).reshape(shape)

            postprocess.append(gather)

        return data, self._submit(tensors, src, send=False), postprocess
