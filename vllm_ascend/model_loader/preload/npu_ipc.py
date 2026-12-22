# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU IPC weight-sharing backend for ``vllm.preload``."""

import itertools
from dataclasses import dataclass

import torch
import torch_npu
from vllm.preload.ipc_backends.base import IPCBackendBase, StorageEntry, StorageRecord, storage_bytes
from vllm.preload.protocol import WeightCacheUnavailableError

NPU_IPC_BACKEND = "npu_ipc"
# torch_ipc is the upstream CLI default; on NPU it selects the NPU backend.
NPU_BACKEND_ALIASES = frozenset({"torch_ipc", NPU_IPC_BACKEND})
ND_FORMAT = 2
IPC_DEVICE_INDEX = 6


def resolve_npu_backend(name: str) -> str:
    if name not in NPU_BACKEND_ALIASES:
        raise ValueError(
            f"weight cache backend {name!r} is unsupported on Ascend; use {NPU_IPC_BACKEND} (or the torch_ipc default)"
        )
    return NPU_IPC_BACKEND


def check_nd_tensors(model: torch.nn.Module) -> None:
    """Storage handles do not carry the NPU format; only ND layouts are safe to share."""
    for name, tensor in itertools.chain(
        model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False)
    ):
        if tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) != ND_FORMAT:
            raise ValueError(f"Ascend preload only shares ND tensors; {name} uses an NZ or other private format")


@dataclass(slots=True)
class NPUStorageEntry:
    """One storage exported through NPU IPC, or a CPU storage shipped by value."""

    ipc_args: tuple | None = None
    cpu_tensor: torch.Tensor | None = None

    @classmethod
    def from_storage(cls, storage: torch.UntypedStorage) -> "NPUStorageEntry":
        buffer = storage_bytes(storage)
        if buffer.device.type != "npu":
            return cls(cpu_tensor=buffer.cpu())
        # torch_npu installs its reducer on this PyTorch module. Resolve the
        # patched function at export time instead of binding the CUDA reducer.
        _, ipc_args = torch.multiprocessing.reductions.reduce_tensor(buffer)
        return cls(ipc_args=ipc_args)

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        if self.ipc_args is None:
            if self.cpu_tensor is None:
                raise ValueError("NPU IPC entry has neither a storage handle nor CPU data")
            buffer = self.cpu_tensor
        else:
            from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

            args = list(self.ipc_args)
            # The daemon and engine can map different visible devices.
            args[IPC_DEVICE_INDEX] = device_index
            try:
                buffer = rebuild_npu_tensor(*args)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                # A producer exit can invalidate either the event or the memory
                # key. Match the failing call too, since 507899 is a generic
                # driver error and later CANN diagnostics may list other calls.
                call, _, code = str(exc).partition("\n")[0].rpartition(", error code is ")
                if ("AclIpcOpenEventHandle(" in call and code == "107017") or (
                    "AclrtIpcMemImportByKey(" in call and code == "507899"
                ):
                    raise WeightCacheUnavailableError(str(exc)) from exc
                raise
            if buffer.device.type != "npu":
                raise ValueError("Rebuilt preload storage is not on an NPU")
        return StorageRecord(owner=buffer, storage=buffer.untyped_storage())


class NPUIPCBackend(IPCBackendBase):
    def materialize(self, storages: list[torch.UntypedStorage]) -> list[StorageRecord]:
        # Pinned CPU weights come only from CPU offload, which preload rejects.
        return [StorageRecord(owner=storage, storage=storage) for storage in storages]

    def export_storage(self, record: StorageRecord) -> StorageEntry:
        return NPUStorageEntry.from_storage(record.storage)
