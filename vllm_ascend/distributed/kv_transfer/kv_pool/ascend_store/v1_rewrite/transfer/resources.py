# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from itertools import chain
from typing import TYPE_CHECKING

from torch import Tensor, device

from .executor import TransferExecutor

if TYPE_CHECKING:
    from ..backend.memcache import MemcacheBackend
    from ..backend.mooncake import MooncakeBackend

_DEVICE_ALIGNMENT = 2 * 1024 * 1024


class TransferResources:
    """The worker starts and closes this owner on its model thread."""

    def __init__(
        self,
        backend: MemcacheBackend | MooncakeBackend,
        caches: Iterable[Tensor | Sequence[Tensor]],
        *,
        align_device: bool = False,
        auxiliary_caches: Mapping[str, Tensor | Sequence[Tensor]] | None = None,
    ):
        self._storages, self._regions = _registration_regions(
            chain(caches, (auxiliary_caches or {}).values()), align_device
        )
        self._backend: MemcacheBackend | MooncakeBackend | None = backend
        self._registered: list[tuple[int, int]] = []
        self._executor: TransferExecutor | None = None
        self._closing = False

    def start(self, set_device: Callable[[], None], prefetch_layers: int = 1):
        if self._closing:
            raise RuntimeError("Cannot start transfer resources after shutdown has begun")
        if self._executor is not None:
            return self._executor

        with ExitStack() as rollback:
            self.register_buffers()
            rollback.callback(self.unregister_buffers)
            self._executor = TransferExecutor(set_device, prefetch_layers)
            rollback.pop_all()
        return self._executor

    def close(self):
        if self._backend is None:
            return
        self._closing = True
        if self._executor is not None:
            self._executor.close()
            self._executor = None
        self._backend.release_resources()
        self.unregister_buffers()
        self._backend.close_client()
        self._backend = None
        self._storages.clear()

    def register_buffers(self):
        if self._closing or self._backend is None:
            raise RuntimeError("Cannot register KV buffers during shutdown")
        # A failed unregister leaves a registered prefix. Resume at the first missing region.
        try:
            for address, size, host in self._regions[len(self._registered) :]:
                self._backend.register_buffer(address, size, host=host)
                self._registered.append((address, size))
        except BaseException:
            self.unregister_buffers()
            raise

    def unregister_buffers(self):
        if self._backend is None:
            return
        while self._registered:
            address, size = self._registered[-1]
            self._backend.unregister_buffer(address, size)
            self._registered.pop()


def _registration_regions(caches: Iterable[Tensor | Sequence[Tensor]], align_device: bool):
    storages = set()
    spans: dict[tuple[device, int], tuple[int, int]] = {}
    for cache in caches:
        views = (cache,) if isinstance(cache, Tensor) else cache
        for view in views:
            if not view.numel():
                continue
            start = view.data_ptr()
            last = sum((n - 1) * stride for n, stride in zip(view.shape, view.stride()))
            end = start + (last + 1) * view.element_size()
            storage = view.untyped_storage()
            storages.add(storage)
            key = storage.device, storage.data_ptr()
            lo, hi = spans.get(key, (start, end))
            spans[key] = min(lo, start), max(hi, end)

    regions = []
    for (storage_device, base), (start, end) in spans.items():
        host = storage_device.type == "cpu"
        if align_device and not host:
            start -= start % _DEVICE_ALIGNMENT
            if start < base:
                raise ValueError("Aligned device buffer would start before its storage")
        regions.append((start, end - start, host))
    return storages, regions
