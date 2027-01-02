# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""openEuler tools/lib/nds Python API v2. One registration per process."""

from __future__ import annotations

import errno
import importlib
import os
from threading import Lock, local
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    import torch

# nds.init/exit are process-wide and non-reentrant. A second worker must
# never tear down a running connector's HBM registrations.
_OWNER_LOCK = Lock()


def _check(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"NDS {operation} failed with status {status}")


class NDSDriver:
    """One registered KV group and one outstanding I/O per pool thread."""

    # Retain the native registration and its HBM owners even if construction
    # rolls back unsuccessfully. Release only after a successful driver exit.
    _owner: ClassVar[NDSDriver | None] = None

    def __init__(self) -> None:
        try:
            self.lib = importlib.import_module("nds")
        except ImportError as exc:
            raise RuntimeError("Install the openEuler NDS v2 Python extension and its matching driver") from exc
        if getattr(self.lib, "NDS_API_VERSION", None) != 2:
            raise RuntimeError("Expected the openEuler nds Python extension with NDS_API_VERSION=2")
        self._fatal: BaseException | None = None
        self._initialized = False
        self._fd: int | None = None
        self._fs_registered = False
        self._ranges: list[tuple[int, int]] = []
        self._storages: dict[int, torch.UntypedStorage] = {}
        self._thread = local()
        self._lock = Lock()
        self._contexts: list[object] = []

    def open(self, root_dir: str, storages: dict[int, torch.UntypedStorage]) -> None:
        lib = self.lib
        ranges = [(ptr, storage.nbytes()) for ptr, storage in storages.items()]
        if not 0 < len(ranges) <= lib.NDS_MEM_MAX_RANGES:
            raise ValueError(f"Unsupported NDS memory range count: {len(ranges)}")
        with _OWNER_LOCK:
            if NDSDriver._owner is not None:
                raise RuntimeError("Only one NDS worker can own the driver in this process")
            NDSDriver._owner = self
        try:
            _check("init", lib.init())
            self._initialized = True
            os.makedirs(root_dir, exist_ok=True)
            self._fd = os.open(root_dir, os.O_RDONLY | os.O_DIRECTORY)
            _check("register filesystem", lib.register_fs([self._fd]))
            self._fs_registered = True
            self._storages = storages.copy()
            _check("register memory", lib.register_mem(ranges))
            self._ranges = ranges
        except BaseException:
            self.close()
            raise

    def check_health(self) -> None:
        if self._fatal is not None:
            raise RuntimeError("NDS could not confirm DMA completion. Restart the worker.") from self._fatal

    def _destroy(self, ctx: object) -> None:
        # The extension consumes the capsule even on error. Never retry its
        # destruction or release registered memory after an uncertain drain.
        try:
            _check("drain context", self.lib.io_destroy_ctx(ctx))
        except BaseException as exc:
            self._fatal = exc
            raise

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
        self.check_health()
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
            self._destroy(ctx)
            raise
        _, status = events[0]
        _check("write" if store else "read", status)

    def close(self) -> None:
        # The pool is joined. Stop at the first failed cleanup, so a retry
        # starts with the still-live registration and cannot double-free it.
        self.check_health()
        while self._contexts:
            self._destroy(self._contexts.pop())
        self._thread = local()
        if self._ranges:
            _check("unregister memory", self.lib.unregister_mem(self._ranges))
            self._ranges = []
        self._storages.clear()
        if self._fd is not None:
            if self._fs_registered:
                _check("unregister filesystem", self.lib.unregister_fs([self._fd]))
                self._fs_registered = False
            fd, self._fd = self._fd, None
            os.close(fd)
        if self._initialized:
            _check("exit", self.lib.exit())
            self._initialized = False
        with _OWNER_LOCK:
            if NDSDriver._owner is self:
                NDSDriver._owner = None
