# SPDX-License-Identifier: Apache-2.0
"""Single-host torch_npu storage IPC for a trusted, ordered process group."""

import gc
import json
import socket
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def _encode(fields):
    return json.dumps([{"hex": x.hex()} if isinstance(x, bytes) else x for x in fields]).encode()


def _decode(blob):
    return tuple(bytes.fromhex(x["hex"]) if isinstance(x, dict) else x for x in json.loads(blob))


class TorchArena:
    """Own one local buffer and all imported peer mappings for one trial.

    Each rank must use a different physical device context on the same host,
    a fresh epoch, and a single stream. All ranks close in the same order.
    Use a private process group store. Its opaque handles grant memory access.
    """

    def __init__(self, group, size, epoch):
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.store = dist.distributed_c10d._get_process_group_store(group)
        self.tag = f"pcp_ipc/{socket.gethostname()}/{epoch}"
        self.stream = torch.npu.current_stream()
        device = torch.npu.current_device()
        self.buf = torch.zeros(size, dtype=torch.uint8, device="npu")
        self.stream.synchronize()
        self.imports = []
        self.peers = []

        for dst in range(self.world):
            if dst != self.rank:
                # Each receiver needs a distinct refcounter, even for the same storage.
                fields = self.buf.untyped_storage()._share_npu_()
                self.store.set(f"{self.tag}/handle/{self.rank}/{dst}", _encode(fields))
        self._fence("exported")

        for src in range(self.world):
            if src == self.rank:
                self.peers.append(self.buf.data_ptr())
                continue
            key = f"{self.tag}/handle/{src}/{self.rank}"
            origin, *args = _decode(self.store.get(key))
            if origin == device or args[1] != size:
                raise RuntimeError("Unexpected IPC source device or storage size")
            storage = torch.UntypedStorage._new_shared_npu(device, *args)
            if storage.nbytes() != size or storage.device.index != device:
                raise RuntimeError("Invalid IPC mapping on receiver")
            self.imports.append(storage)
            self.peers.append(storage.data_ptr())
            self.store.delete_key(key)
        if len(set(self.peers)) != self.world:
            raise RuntimeError("Duplicate IPC peer addresses")
        self._fence("mapped")

    def _fence(self, phase):
        keys = [f"{self.tag}/{phase}/{i}" for i in range(self.world)]
        self.store.set(keys[self.rank], b"1")
        self.store.wait(keys, timedelta(seconds=60))

    def close(self):
        self.stream.synchronize()
        self._fence("drain")
        self.imports.clear()
        self.peers.clear()
        gc.collect()
        self._fence("unmapped")
        self.buf = None
        gc.collect()
        torch.npu.ipc_collect()
        self._fence("closed")
