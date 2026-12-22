# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""openEuler tools/lib/nds Python API v2. One registration per process."""

import errno
import importlib
import os
from contextlib import ExitStack
from threading import Lock, local

# nds.init/exit are process-wide and non-reentrant. A second worker must
# never tear down a running connector's HBM registrations.
_DRIVER_OWNER = Lock()


def _check(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"NDS {operation} failed with status {status}")


class NDSDriver:
    """One registered KV group and one outstanding I/O per pool thread."""

    def __init__(self) -> None:
        try:
            self.lib = importlib.import_module("nds")
        except ImportError as exc:
            raise RuntimeError("Install the openEuler NDS v2 Python extension and its matching driver") from exc
        if getattr(self.lib, "NDS_API_VERSION", None) != 2:
            raise RuntimeError("Expected the openEuler nds Python extension with NDS_API_VERSION=2")
        self._resources = ExitStack()
        self._thread = local()
        self._lock = Lock()
        self._contexts: list[object] = []

    def open(self, root_dir: str, ranges: list[tuple[int, int]]) -> None:
        lib = self.lib
        if not 0 < len(ranges) <= lib.NDS_MEM_MAX_RANGES:
            raise ValueError(f"Unsupported NDS memory range count: {len(ranges)}")
        with ExitStack() as rollback:
            if not _DRIVER_OWNER.acquire(blocking=False):
                raise RuntimeError("Only one NDS worker can own the driver in this process")
            rollback.callback(_DRIVER_OWNER.release)
            _check("init", lib.init())
            rollback.callback(self._cleanup, "exit")
            os.makedirs(root_dir, exist_ok=True)
            fd = os.open(root_dir, os.O_RDONLY | os.O_DIRECTORY)
            rollback.callback(os.close, fd)
            _check("register filesystem", lib.register_fs([fd]))
            rollback.callback(self._cleanup, "unregister_fs", [fd])
            _check("register memory", lib.register_mem(ranges))
            rollback.callback(self._cleanup, "unregister_mem", ranges)
            self._resources = rollback.pop_all()

    def _cleanup(self, operation: str, *args) -> None:
        _check(operation, getattr(self.lib, operation)(*args))

    def _context(self):
        ctx = getattr(self._thread, "ctx", None)
        if ctx is None:
            ctx = self.lib.io_new_ctx(1)
            if isinstance(ctx, int):
                raise RuntimeError(f"NDS context creation failed with status {ctx}")
            self._thread.ctx = ctx
            with self._lock:
                self._contexts.append(ctx)
        return ctx

    def transfer(self, fd: int, vectors: list[tuple[int, int]], offset: int, store: bool) -> None:
        """Submit one scatter/gather request. Only the I/O thread waits for it."""
        lib = self.lib
        ctx = self._context()
        opcode = lib.NDS_IO_OP_PWRITE if store else lib.NDS_IO_OP_PREAD
        request = (opcode, fd, offset, vectors, lib.NDS_IO_F_REGISTERED_MEM)
        try:
            accepted = lib.io_submit(ctx, [request])
            if accepted != 1:
                raise RuntimeError(f"NDS expected one accepted request, got {accepted}")
            while True:
                events = lib.io_getevents(ctx, 1, 1)
                if events != -errno.EINTR:
                    break
            if isinstance(events, int) or len(events) != 1:
                raise RuntimeError(f"NDS expected one completion, got {events}")
        except BaseException:
            # Destroy waits out outstanding DMA before the file can close or
            # upstream can recycle the blocks. Never reuse a poisoned queue.
            self._thread.ctx = None
            with self._lock:
                self._contexts.remove(ctx)
            _check("drain context", lib.io_destroy_ctx(ctx))
            raise
        _, status = events[0]
        _check("write" if store else "read", status)

    def close(self) -> None:
        # DirectIOFSWorker has already joined the pool.
        with self._resources as cleanup:
            for ctx in self._contexts:
                cleanup.callback(self._cleanup, "io_destroy_ctx", ctx)
            self._contexts.clear()
            self._thread = local()
