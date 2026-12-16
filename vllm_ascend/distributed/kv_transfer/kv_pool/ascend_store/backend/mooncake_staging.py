# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded DDR staging for HiSparse Host Source pages in Mooncake Store."""

from __future__ import annotations

import ctypes
import mmap
import os
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterator
from itertools import accumulate
from operator import itemgetter
from typing import Any

from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import require_aligned_batch_results
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation

# Each direction owns a bounded buffer; network waits never serialize PUT and GET.
_HOST_STAGING_BYTES = 64 * 1024 * 1024
# Mooncake's Store API reports TRANSFER_FAIL for both a completed failure and
# an expired batch wait. Older bindings may return a generic error (-1).
_UNCONFIRMED_TRANSFER_CODES = frozenset({-800, -1})
_SPAN_START = itemgetter(0)


class _HostStaging:
    def __init__(self) -> None:
        self.buffer = mmap.mmap(-1, _HOST_STAGING_BYTES)
        self.base = ctypes.addressof(ctypes.c_ubyte.from_buffer(self.buffer))
        self.lock = threading.Lock()


class MooncakeHostStaging:
    """Stage Host transfers in DDR and pass device buffers directly to the Store SDK."""

    def __init__(self, store: Any, close_store: Callable[[], None]) -> None:
        self.store = store
        self._close_store = close_store
        self.ready = False
        self._host_spans: list[tuple[int, int]] = []
        self._registered: list[int] = []
        self._send = _HostStaging()
        try:
            self._recv = _HostStaging()
        except Exception:
            self._send.buffer.close()
            raise

    def register(self, buffers: list[BufferDescriptor]) -> None:
        if len({buffer.address for buffer in buffers}) != len(buffers):
            raise ValueError("Mooncake bulk buffer addresses must be distinct")
        self._host_spans = sorted(
            (buffer.address, buffer.address + buffer.size_bytes)
            for buffer in buffers
            if buffer.memory_location is MemoryLocation.HOST
        )
        if not self._host_spans:
            raise ValueError("Mooncake bulk transfer requires explicit Host Source buffer ranges")
        # HIXL cannot register HiSparse's already mapped/pinned pages (Resource_Busy).
        # Use ordinary DDR for Store and keep the Indexer slab on the direct device path.
        for staging in (self._send, self._recv):
            # Fault in the pages before HIXL registration. Do not double-register with ACL.
            ctypes.memset(staging.base, 0, _HOST_STAGING_BYTES)
            self._register(staging.base, _HOST_STAGING_BYTES)
        for buffer in buffers:
            if buffer.memory_location is MemoryLocation.DEVICE:
                self._register(buffer.address, buffer.size_bytes)
        self.ready = True

    def _register(self, ptr: int, size: int) -> None:
        rc = self.store.register_buffer(ptr, size)
        if rc != 0:
            raise RuntimeError(f"Mooncake bulk buffer registration failed: {size} bytes, status={rc}")
        self._registered.append(ptr)

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        config: Any,
        *,
        memory_location: MemoryLocation | None,
    ) -> list[bool]:
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("Mooncake bulk PUT requires one buffer list per key")
        with self._send.lock:
            if not self.ready:
                raise RuntimeError("Mooncake staging is not registered")
            if memory_location is MemoryLocation.DEVICE:
                return self._put(keys, addrs, sizes, config)
            if memory_location is not MemoryLocation.HOST:
                raise ValueError(f"Unsupported Mooncake PUT memory location: {memory_location!r}")
            result = []
            for batch, staged in self._iter_host_staging_batches(addrs, sizes, self._send):
                lengths = sizes[batch]
                for dst, src, parts in zip(staged, addrs[batch], lengths, strict=True):
                    self._copy_key(dst, src, parts)
                result.extend(self._put(keys[batch], staged, lengths, config))
        return result

    def _put(self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], config: Any) -> list[bool]:
        codes = self._transfer_batch(
            "Mooncake bulk PUT", keys, self.store.batch_put_from_multi_buffers, addrs, sizes, config
        )
        return [rc == 0 for rc in codes]

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None,
    ) -> list[int]:
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("Mooncake bulk GET requires one buffer list per key")
        with self._recv.lock:
            if not self.ready:
                raise RuntimeError("Mooncake staging is not registered")
            if memory_location is MemoryLocation.DEVICE:
                return self._get(keys, addrs, sizes)
            if memory_location is not MemoryLocation.HOST:
                raise ValueError(f"Unsupported Mooncake GET memory location: {memory_location!r}")
            results = []
            for batch, staged in self._iter_host_staging_batches(addrs, sizes, self._recv):
                lengths = sizes[batch]
                codes = self._get(keys[batch], staged, lengths)
                for dst, src, parts, code in zip(addrs[batch], staged, lengths, codes, strict=True):
                    if code == 0:
                        self._copy_key(dst, src, parts)
                results.extend(codes)
        return results

    def _get(self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]) -> list[int]:
        codes = self._transfer_batch(
            "Mooncake bulk GET", keys, self.store.batch_get_into_multi_buffers, addrs, sizes
        )
        # Unlike MemCache, Mooncake returns a byte count on GET. A short read
        # must fail the import; otherwise the coordinator could publish partial KV.
        return [rc if rc < 0 else (0 if rc == sum(parts) else -1) for rc, parts in zip(codes, sizes, strict=True)]

    def _iter_host_staging_batches(
        self, addrs: list[list[int]], sizes: list[list[int]], staging: _HostStaging
    ) -> Iterator[tuple[slice, list[list[int]]]]:
        """Yield batch slices and their staging addresses."""
        # Validate all pointers before copying. Each key fits into an empty buffer,
        # so crossing the limit always flushes a nonempty batch.
        totals = [self._validate_host_key(a, s) for a, s in zip(addrs, sizes, strict=True)]
        begin = 0
        cursor = staging.base
        staged: list[list[int]] = []
        for index, (parts, total) in enumerate(zip(sizes, totals, strict=True)):
            if cursor + total > staging.base + _HOST_STAGING_BYTES:
                yield slice(begin, index), staged
                begin, cursor, staged = index, staging.base, []
            spans = list(accumulate(parts, initial=cursor))
            cursor = spans.pop()
            staged.append(spans)
        if staged:
            yield slice(begin, len(sizes)), staged

    def _validate_host_key(self, addrs: list[int], sizes: list[int]) -> int:
        if not addrs or len(addrs) != len(sizes):
            raise ValueError("invalid Mooncake Host Source key geometry")
        key_bytes = 0
        for addr, size in zip(addrs, sizes, strict=True):
            index = bisect_right(self._host_spans, addr, key=_SPAN_START) - 1
            if index < 0 or size <= 0 or addr + size > self._host_spans[index][1]:
                raise ValueError("Mooncake Host Source address is outside its transfer buffer")
            key_bytes += size
        if key_bytes > _HOST_STAGING_BYTES:
            raise ValueError(f"Mooncake Host Source key exceeds {_HOST_STAGING_BYTES} byte staging capacity")
        return key_bytes

    @staticmethod
    def _copy_key(dst: list[int], src: list[int], sizes: list[int]) -> None:
        for target, source, size in zip(dst, src, sizes, strict=True):
            ctypes.memmove(target, source, size)

    @staticmethod
    def _transfer_batch(operation: str, keys: list[str], submit: Callable[..., list[int]], *args: Any) -> list[int]:
        try:
            codes = require_aligned_batch_results(operation, keys, submit(keys, *args))
            if _UNCONFIRMED_TRANSFER_CODES.intersection(codes):
                raise RuntimeError(f"{operation} completion unconfirmed")
            return codes
        except Exception:
            # A timed-out DMA may still access these buffers (Mooncake#4491).
            # Returning to the transfer thread would allow their immediate reuse.
            logger.exception("Cannot confirm %s completion, terminating worker", operation)
            os._exit(1)

    def shutdown(self) -> None:
        # The pool normally joins both threads first. Also exclude concurrent
        # copies during registration rollback and in-place recovery.
        with self._recv.lock, self._send.lock:
            if self._send.buffer.closed:
                return
            self.ready = False
            try:
                self._unregister_buffers()
            finally:
                # Keep the mappings alive if closing the Store fails.
                self._close_store()
                self._registered.clear()
                self._recv.buffer.close()
                self._send.buffer.close()

    def _unregister_buffers(self) -> None:
        failures = []
        for ptr in reversed(self._registered):
            try:
                rc = self.store.unregister_buffer(ptr)
                if rc != 0:
                    logger.error("Mooncake bulk buffer unregister failed: status=%s", rc)
                    failures.append(ptr)
            except Exception:
                logger.exception("Mooncake bulk buffer unregister raised")
                failures.append(ptr)
        self._registered = failures[::-1]
        if failures:
            # Keep the buffers alive until their owner has closed the Store.
            raise RuntimeError(f"Mooncake could not unregister {len(failures)} bulk buffers")
