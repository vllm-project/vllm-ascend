# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import os
import time
from collections.abc import Collection, Sequence
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from . import (
    BackendClient,
    ObjectBatch,
    Segments,
    _shard_suffix,
    bind_session,
    buffer_addresses_and_sizes,
    session_results,
    validate_qos,
)

if TYPE_CHECKING:
    from memcache_hybrid import DistributedObjectStore

_DEVICE_TO_POOL = 0
_POOL_TO_DEVICE = 1
_POOL_TO_HOST = 2
_HOST_TO_POOL = 3
_SSD = 2
_SSD_HIT = (1 << 64) - 1
_LEASE_MS = 5 * 60 * 1000
_GET_BATCH_BYTES = 256 * 1024 * 1024


def _protocols():
    path = os.environ.get("MMC_LOCAL_CONFIG_PATH")
    if not path:
        raise ValueError("Set MMC_LOCAL_CONFIG_PATH to the Memcache local configuration file")
    protocol = "ock.mmc.local_service.protocol"
    with Path(path).open(encoding="utf-8") as config:
        values = []
        for line in config:
            key, equals, value = line.partition("=")
            if equals and key.strip() == protocol:
                values.append(value.strip())
    return values


def validate_host_tcp():
    if _protocols() != ["host_tcp"]:
        raise ValueError("HiSparse requires exactly one ock.mmc.local_service.protocol=host_tcp entry")


def open_memcache(device_id: int, metadata_only: bool, defer: bool, qos: int | None):
    from memcache_hybrid import DistributedObjectStore

    if qos is not None:
        os.environ["MF_DEVICE_UB_QOS"] = str(qos)
    elif setting := os.getenv("MF_DEVICE_UB_QOS", "").strip():
        validate_qos(int(setting))
    defer = defer and next(iter(_protocols()), None) == "device_sdma"
    client = DistributedObjectStore()
    backend = MemcacheBackend(client, device_id=device_id, owns_client=True)

    def setup():
        if not metadata_only:
            backend.set_device()
        code = client.init(device_id, init_bm=not metadata_only)
        if code != 0:
            raise RuntimeError(f"Memcache initialization failed with code {code}")
        time.sleep(0.1)  # The SDK starts its service threads asynchronously.
        for address, size in tuple(backend._pending_buffers.items()):
            backend._register(address, size)
            del backend._pending_buffers[address]

    backend.configure(setup, defer=defer)
    return backend


def memcache_layer_key_template(
    group_id: int,
    rank: int,
    *,
    model: str,
    num_groups: int,
    pp_rank: int | None = None,
    namespace: str = "",
    pcp_shard: tuple[int, int] | None = None,
    dcp_shard: tuple[int, int] | None = None,
):
    group = f"@{group_id}" if num_groups > 1 else ""
    stage = "" if pp_rank is None else f"@pp{pp_rank}"
    layout = f"@layout:{namespace}" if namespace else ""
    return f"{model}{group}{stage}@", f"@{rank}{layout}" + _shard_suffix(pcp_shard, dcp_shard)


class MemcacheBackend(BackendClient["DistributedObjectStore"]):
    def __init__(
        self,
        client: DistributedObjectStore,
        *,
        host_buffers: bool = False,
        owns_client: bool = False,
        device_id: int = 0,
    ):
        super().__init__(client, owns_client, device_id)
        self._host_buffers = host_buffers
        self._pending_buffers: dict[int, int] = {}
        self._writes: set[str] = set()
        self._leases: set[str] = set()
        self._scratch: dict[int, torch.Tensor] = {}

    def register_buffer(self, address: int, size: int, *, host: bool):
        if self._setup is not None:
            self._pending_buffers[address] = size
            return
        self._register(address, size)

    def _register(self, address: int, size: int):
        if self._client.register_buffer(address, size) != 0:
            raise RuntimeError(f"Memcache failed to register buffer {address:#x}")

    def unregister_buffer(self, address: int, size: int):
        if address in self._pending_buffers:
            del self._pending_buffers[address]
            return
        if self._client.unregister_buffer(address, size) != 0:
            raise RuntimeError(f"Memcache failed to unregister buffer {address:#x}")

    def lookup(self, keys: Sequence[str]):
        if self._setup is not None:
            return (False,) * len(keys)
        unique = list(dict.fromkeys(key for key in keys if key not in self._writes))
        readable = {key for key, info in self._infos(unique) if _address(info)}
        return tuple(key in readable for key in keys)

    def existing_keys(self, keys: Sequence[str]):
        if self._setup is not None or not keys:
            return set()
        states = self._client.batch_is_exist(list(keys))
        return {key for key, state in zip(keys, states, strict=True) if state == 1}

    def load(self, objects: ObjectBatch, *, host: bool | None = None):
        if host is None:
            host = self._host_buffers
        direction = _POOL_TO_HOST if host else _POOL_TO_DEVICE
        result = [False] * len(objects)
        batch: list[tuple[int, str, Segments]] = []
        size = 0
        for index, (key, length, segments) in enumerate(objects):
            if key in self._writes:
                continue
            if batch and size + length > _GET_BATCH_BYTES:
                self._read_objects(batch, result, direction)
                batch = []
                size = 0
            batch.append((index, key, segments))
            size += length
        if batch:
            self._read_objects(batch, result, direction)
        return tuple(result)

    def store(self, objects: ObjectBatch, *, host: bool | None = None):
        if host is None:
            host = self._host_buffers
        direction = _HOST_TO_POOL if host else _DEVICE_TO_POOL
        rows: dict[str, Segments] = {}
        for key, _, segments in objects:
            if key not in self._writes:
                rows.setdefault(key, segments)
        stored = {}
        if rows:
            addresses, sizes = buffer_addresses_and_sizes(rows.values())
            codes = self._client.batch_put_from_layers(list(rows), addresses, sizes, direction)
            stored = {key: code == 0 for key, code in zip(rows, codes, strict=True)}
        return tuple(stored.get(key, False) for key, _, _ in objects)

    def open_load(self, objects: tuple[tuple[str, int], ...]):
        sizes = dict(objects)
        candidates = [key for key in sizes if key not in self._writes and key not in self._leases]
        readable = []
        for key, info in self._infos(candidates):
            if info is None or info.size() != sizes[key]:
                continue
            if _address(info) or (_SSD in info.type_list() and self._rewarm(key, sizes[key])):
                readable.append(key)
        opened = {}
        if readable:
            self._leases.update(readable)
            codes = self._client.batch_add_lease(readable, _LEASE_MS)
            leased = []
            for key, code in session_results(readable, codes):
                if code == 0:
                    leased.append(key)
                else:
                    self._leases.discard(key)
            with ExitStack() as cleanup:
                cleanup.callback(self._release, leased)
                for key, info in self._infos(leased):
                    if (address := _address(info)) and info.size() == sizes[key]:
                        opened[key] = address
                cleanup.pop_all()
            self._release([key for key in leased if key not in opened])
        keys = tuple(key for key, _ in objects)
        direction = _POOL_TO_HOST if self._host_buffers else _POOL_TO_DEVICE
        return bind_session(keys, opened, set(), partial(self._copy, direction), self._release)

    def open_store(self, objects: tuple[tuple[str, int], ...]):
        sizes = dict(objects)
        candidates = [key for key in sizes if key not in self._writes]
        existing = self.existing_keys(candidates)
        missing = [key for key in candidates if key not in existing]
        opened = {}
        if missing:
            self._writes.update(missing)
            addresses = self._client.batch_alloc(missing, [sizes[key] for key in missing], 1, _LEASE_MS)
            for key, address in session_results(missing, addresses):
                if 0 < address < _SSD_HIT:
                    opened[key] = address
                else:
                    self._writes.discard(key)
                    if address == _SSD_HIT:
                        existing.add(key)
        keys = tuple(key for key, _ in objects)
        copy = partial(self._copy, _HOST_TO_POOL if self._host_buffers else _DEVICE_TO_POOL)
        return bind_session(keys, opened, existing, copy, self._finish_store, write=True)

    def release_resources(self):
        """The resource owner calls this after both transfer queues drain, before closing the SDK client."""
        self._release(self._leases)
        for address, scratch in tuple(self._scratch.items()):
            self._release_scratch(address, scratch.numel())
        if self._writes or self._leases or self._scratch:
            raise RuntimeError(
                f"Memcache cleanup is unconfirmed for {len(self._writes)} writes, "
                f"{len(self._leases)} leases and {len(self._scratch)} buffers"
            )

    def _read_objects(self, batch: list[tuple[int, str, Segments]], result: list[bool], direction: int):
        indices, keys, rows = zip(*batch)
        addresses, sizes = buffer_addresses_and_sizes(rows)
        codes = self._client.batch_get_into_layers(list(keys), addresses, sizes, direction)
        for index, code in zip(indices, codes, strict=True):
            result[index] = code == 0

    def _infos(self, keys: list[str]):
        infos = self._client.batch_get_key_info(keys) if keys else ()
        return zip(keys, infos) if infos is not None and len(infos) == len(keys) else ()

    def _copy(self, direction: int, rows: list[tuple[int, Segments]]):
        remote, local, sizes = [], [], []
        for base, segments in rows:
            for address, length, offset in segments:
                remote.append(base + offset)
                local.append(address)
                sizes.append(length)
        ok = not sizes or self._client.batch_copy(remote, local, sizes, direction) == 0
        return (ok,) * len(rows)

    def _release(self, keys: Collection[str]) -> Collection[str]:
        if keys and self._client.batch_remove_lease(list(keys)) != 0:
            return ()
        self._leases.difference_update(keys)
        return keys

    def _finish_store(self, complete: dict[str, bool]):
        keys = [key for key, ok in complete.items() if ok]
        codes = self._client.batch_write_finish(keys, [0] * len(keys)) if keys else ()
        # WRITE_FAIL deletes by key and cannot safely undo a shared allocation.
        published = {key for key, code in zip(keys, codes, strict=True) if code == 0}
        self._writes.difference_update(published)
        return published

    def _rewarm(self, key: str, size: int):
        scratch = torch.empty(size, dtype=torch.uint8, device="npu")
        address = scratch.data_ptr()
        if self._client.register_buffer(address, size) != 0:
            return False
        self._scratch[address] = scratch
        try:
            return self._client.batch_get_into([key], [address], [size], _POOL_TO_DEVICE) == [0]
        finally:
            self._release_scratch(address, size)

    def _release_scratch(self, address: int, size: int):
        if self._client.unregister_buffer(address, size) == 0:
            del self._scratch[address]


def _address(info: Any):
    if info is None or info.size() <= 0:
        return 0
    addresses = info.gva_list()
    return addresses[0] if addresses and 0 < addresses[0] < _SSD_HIT else 0
