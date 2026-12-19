# SPDX-License-Identifier: Apache-2.0
"""Experimental colocated, single-engine 3FS layerwise reader."""

import ctypes as c
import threading
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from weakref import WeakValueDictionary

_OBJECT_BYTES = 16 << 20


@dataclass
class _Block:
    size: int
    # Logical offset -> (3FS object name, object size, offset in object, length).
    parts: dict[int, tuple[str, int, int, int]] = field(default_factory=dict)

    def complete(self):
        end = 0
        for offset, (_, _, _, length) in sorted(self.parts.items()):
            if offset != end:
                return False
            end += length
        return end == self.size


class ThreeFSSchedulerClient:
    # Scheduler construction receives no connector configuration. Its lookup
    # keys include the namespace. Only the colocated writer owns strong refs.
    published: WeakValueDictionary[str, _Block] = WeakValueDictionary()
    lock = threading.Lock()

    def batch_is_readable(self, keys):
        with self.lock:
            return [key in self.published for key in keys]

    def close(self):
        pass


class LayerwiseState:
    """Worker-local metadata and readers sharing the backend's session lock."""

    def __init__(self, depth, lock, lib):
        self._lock = lock
        lib.three_transfer.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t, c.c_size_t, c.c_int]
        self._pending: dict[str, _Block] = {}
        self._ready: dict[str, _Block] = {}
        self._depth = depth
        self._pool = ThreadPoolExecutor(depth, thread_name_prefix="threefs")

    def batch_is_readable(self, keys):
        with self._lock:
            return [key in self._ready for key in keys]

    def batch_put_start(self, keys, sizes):
        results = []
        with self._lock:
            for key, size in zip(keys, sizes, strict=True):
                if size <= 0 or key in self._ready or key in self._pending:
                    results.append(-1)
                else:
                    self._pending[key] = _Block(size)
                    results.append(0)
        return results

    def batch_copy_put(self, backend, keys, all_buffers, all_sizes, all_dst_offsets):
        with self._lock:
            pending = []
            size = 0
            for key, buffers, lengths, offsets in zip(keys, all_buffers, all_sizes, all_dst_offsets, strict=True):
                block = self._pending[key]
                for addr, n, off in zip(buffers, lengths, offsets, strict=True):
                    if not 0 < n <= _OBJECT_BYTES or not 0 <= off <= block.size - n:
                        raise ValueError("Invalid 3FS layer range")
                    if size + n > _OBJECT_BYTES:
                        self._write(backend, pending, size)
                        pending = []
                        size = 0
                    pending.append((block, addr, n, off, size))
                    size += n
            if pending:
                self._write(backend, pending, size)
        return [0] * len(keys)

    def _write(self, backend, parts, size):
        # A retry after a failed commit must not overwrite a live object.
        name = uuid.uuid4().hex
        if backend.put([name], [[p[1] for p in parts]], [[p[2] for p in parts]]) != [True]:
            raise RuntimeError("3FS layer write failed")
        for block, _, n, off, base in parts:
            block.parts[off] = (name, size, base, n)

    def batch_commit(self, keys):
        results = []
        with self._lock, ThreeFSSchedulerClient.lock:
            for key in keys:
                block = self._pending.pop(key, None)
                if block is None or not block.complete() or key in ThreeFSSchedulerClient.published:
                    results.append(-1)
                    continue
                self._ready[key] = block
                ThreeFSSchedulerClient.published[key] = block
                results.append(0)
        return results

    def batch_revoke(self, keys):
        with self._lock:
            for key in keys:
                self._pending.pop(key, None)
        return [0] * len(keys)

    def batch_copy_get(self, backend, keys, all_buffers, all_sizes, all_src_offsets):
        with self._lock:
            backend.ensure_initialized()
            backend.set_device()
            groups = defaultdict(list)
            for key, buffers, lengths, offsets in zip(keys, all_buffers, all_sizes, all_src_offsets, strict=True):
                for addr, n, off in zip(buffers, lengths, offsets, strict=True):
                    name, total, base, length = self._ready[key].parts[off]
                    if n != length or not any(lo <= addr and addr + n <= hi for lo, hi in backend._ranges):
                        raise ValueError("Invalid 3FS destination or range length")
                    groups[name, total].append((base, addr, n))
            items = list(groups.items())
            for i in range(0, len(items), self._depth):
                self._read_wave(backend, items[i : i + self._depth])
        return [0] * len(keys)

    def _read_wave(self, backend, items):
        import acl

        host = c.c_void_p()
        if backend._lib.three_buffer(backend._session, len(items) * _OBJECT_BYTES, c.byref(host)):
            raise RuntimeError("3FS host registration failed")
        futures = []
        try:
            for slot, ((name, size), _) in enumerate(items):
                futures.append(
                    self._pool.submit(
                        backend._lib.three_transfer, backend._session, backend._key(name), slot * _OBJECT_BYTES, size, 0
                    )
                )
        finally:
            # Drain even when submission fails. The next wave reuses the slots.
            wait(futures)
        if any(f.result() for f in futures):
            raise RuntimeError("3FS layer read failed")
        for slot, (_, parts) in enumerate(items):
            for base, addr, n in parts:
                if acl.rt.memcpy(addr, n, host.value + slot * _OBJECT_BYTES + base, n, 1):
                    raise RuntimeError("3FS H2D failed")

    def close(self):
        with self._lock:
            self._pool.shutdown(wait=True)
            with ThreeFSSchedulerClient.lock:
                self._ready.clear()
            self._pending.clear()
