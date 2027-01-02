#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#


from collections.abc import Sequence
from enum import IntEnum

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import logger

from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
    HCCLLibrary,
    HcclSendRecvItem,
    aclrtStream_t,
    buffer_type,
    hcclComm_t,
    hcclDataTypeEnum,
    hcclRedOpTypeEnum,
    hcclUniqueId,
)
from vllm_ascend.utils import current_stream

_FP8_BYTE_BROADCAST_DTYPES = frozenset(
    getattr(torch, name)
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if hasattr(torch, name)
)


class HcclSendRecvType(IntEnum):
    SEND = 0
    RECV = 1


class PyHcclCommunicator:
    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: int | str | torch.device,
        library_path: str | None = None,
        *,
        buffer_mib: int | None = None,
    ):
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyHcclCommunicator to. If None,
                it will be bind to f"npu:{local_rank}".
            library_path: the path to the HCCL library. If None, it will
                use the default library path.
            buffer_mib: optional per-communicator HCCL buffer size in MiB.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.
        """

        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.HCCL, (
                "PyHcclCommunicator should be attached to a non-HCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1:
            self.available = False
            self.disabled = True
            return

        try:
            self.hccl = HCCLLibrary(library_path)
        except Exception:
            # disable because of missing HCCL library
            # e.g. in a non-NPU environment
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False

        logger.info("vLLM is using pyhccl")

        if isinstance(device, int):
            device = torch.device(f"npu:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device

        if self.rank == 0:
            # get the unique id from HCCL
            with torch.npu.device(device):
                self.unique_id = self.hccl.hcclGetUniqueId()
        else:
            # construct an empty unique id
            self.unique_id = hcclUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)

        # hccl communicator and stream will use this device
        # `torch.npu.device` is a context manager that changes the
        # current npu device to the specified one
        with torch.npu.device(device):
            self.comm: hcclComm_t = self.hccl.hcclCommInitRank(self.world_size, self.unique_id, self.rank, buffer_mib)

            try:
                stream = torch.npu.current_stream()
                data = torch.zeros(1, device=device)
                self.all_reduce(data, stream=stream)
                stream.synchronize()
            except Exception:
                try:
                    self.close()
                except Exception:
                    logger.exception("Failed to close HCCL after warmup failure")
                raise

    def close(self) -> None:
        """Destroy the native communicator at most once."""
        if not self.available:
            return
        self.available = False
        with torch.npu.device(self.device):
            # Collectives may have been submitted on an explicit stream.
            torch.npu.synchronize(self.device)
            self.hccl.hcclCommDestroy(self.comm)

    def all_reduce(
        self, in_tensor: torch.Tensor, op: ReduceOp = ReduceOp.SUM, stream=None, *, inplace: bool = False
    ) -> torch.Tensor:
        # Callers passing a different stream must order access and keep both buffers alive.
        if self.disabled:
            return None
        if not self.available:
            raise RuntimeError("HCCL communicator is closed")
        # hccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert in_tensor.device == self.device, (
            f"this hccl communicator is created to work on {self.device}, but the input tensor is on {in_tensor.device}"
        )

        out_tensor = in_tensor if inplace else torch.empty_like(in_tensor)

        if stream is None:
            stream = current_stream()
        self.hccl.hcclAllReduce(
            buffer_type(in_tensor.data_ptr()),
            buffer_type(out_tensor.data_ptr()),
            in_tensor.numel(),
            hcclDataTypeEnum.from_torch(in_tensor.dtype),
            hcclRedOpTypeEnum.from_torch(op),
            self.comm,
            aclrtStream_t(stream.npu_stream),
        )
        return out_tensor

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        if not self.available:
            raise RuntimeError("HCCL communicator is closed")
        assert tensor.device == self.device, (
            f"this hccl communicator is created to work on {self.device}, but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        elif type(stream) is torch.Stream:
            # torch.accelerator returns a generic stream. Unpack the same
            # stream on its original device to obtain the ACL handle.
            stream = torch.npu.Stream(
                stream_id=stream.stream_id, device_index=stream.device_index, device_type=stream.device_type
            )
        buffer = buffer_type(tensor.data_ptr())
        # Broadcast copies bytes without arithmetic. Keep the FP8 tensor and
        # element count unchanged and use uint8 only for the HCCL call.
        hccl_dtype = (
            hcclDataTypeEnum.hcclUint8
            if tensor.dtype in _FP8_BYTE_BROADCAST_DTYPES
            else hcclDataTypeEnum.from_torch(tensor.dtype)
        )
        self.hccl.hcclBroadcast(
            buffer,
            tensor.numel(),
            hccl_dtype,
            src,
            self.comm,
            aclrtStream_t(stream.npu_stream),
        )

    def batch_send_recv(
        self,
        buffers: Sequence[tuple[int, torch.Tensor]],
        *,
        send: bool,
        stream: "torch.npu.Stream | None" = None,
    ) -> None:
        """Enqueue sends or receives, one ND buffer per peer. The caller owns buffer lifetime."""
        if not self.available or self.disabled:
            raise RuntimeError("HCCL communicator is unavailable")
        if not buffers:
            return
        if stream is None:
            stream = torch.npu.current_stream(self.device)
        if getattr(stream, "npu_stream", None) is None:
            raise TypeError("HCCL batch transfer requires a stream with an npu_stream handle")
        if stream.device != self.device:
            raise ValueError("HCCL batch transfer stream must be on the communicator device")
        op = HcclSendRecvType.SEND if send else HcclSendRecvType.RECV
        items = []
        peers = set()
        for peer, tensor in buffers:
            if not 0 <= peer < self.world_size or peer == self.rank or peer in peers:
                raise ValueError(f"Invalid or duplicate HCCL peer rank: {peer}")
            if tensor.device != self.device or not tensor.is_contiguous() or tensor.numel() == 0:
                raise ValueError("HCCL P2P buffers must be nonempty contiguous tensors on the communicator device")
            peers.add(peer)
            items.append(
                HcclSendRecvItem(op, tensor.data_ptr(), tensor.numel(), hcclDataTypeEnum.from_torch(tensor.dtype), peer)
            )
        self.hccl.hcclBatchSendRecv(items, self.comm, aclrtStream_t(stream.npu_stream))
