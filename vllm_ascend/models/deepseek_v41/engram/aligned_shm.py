# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Aligned Linux mappings for local DP-shared Engram tables."""

import ctypes
import mmap
import os
from collections.abc import Iterable
from functools import cache
from multiprocessing import shared_memory

from vllm.logger import logger

ALIGNMENT = 2 * 1024 * 1024
_MAP_FIXED = 0x10  # Linux MAP_FIXED is not exported by Python's mmap.
_MAP_FAILED = ctypes.c_void_p(-1).value


def align_up(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@cache
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mmap.restype = ctypes.c_void_p
    lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    lib.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return lib


class AlignedSharedMapping:
    """Map offset zero at an aligned address in this rank's own reservation."""

    def __init__(self, shm: shared_memory.SharedMemory, size: int):
        if size <= 0 or size % ALIGNMENT or shm.size < size:
            raise ValueError("Invalid aligned Engram mapping size")
        # Use the attached CPython POSIX segment's descriptor, not a second
        # lookup by name. mmap keeps the file alive after the descriptor closes.
        fd = getattr(shm, "_fd", -1)
        if fd < 0:
            raise RuntimeError("Aligned Engram requires a POSIX SharedMemory file descriptor")
        self.size = size
        self._length = size + ALIGNMENT
        lib = _libc()
        base = lib.mmap(None, self._length, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        if base is None or base == _MAP_FAILED:
            raise OSError(ctypes.get_errno(), "Cannot reserve aligned Engram address range")
        self._base = base
        self.address = align_up(base)
        try:
            # MAP_FIXED only replaces pages inside our own PROT_NONE range.
            # Keep both guard regions reserved until a single munmap in close().
            prot = mmap.PROT_READ | mmap.PROT_WRITE
            if lib.mmap(self.address, size, prot, mmap.MAP_SHARED | _MAP_FIXED, fd, 0) != self.address:
                raise OSError(ctypes.get_errno(), "Cannot map aligned Engram shared memory")
            if lib.madvise(self.address, size, mmap.MADV_HUGEPAGE):
                logger.warning("Aligned Engram MADV_HUGEPAGE failed: %s", os.strerror(ctypes.get_errno()))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._base is not None:
            if _libc().munmap(self._base, self._length):
                raise OSError(ctypes.get_errno(), "Cannot release aligned Engram mapping")
            self._base = None

    def log_coverage(self, phase: str, registration: str) -> None:
        """Observe only this registered range, including after a failed registration."""
        try:
            with open("/proc/self/smaps", encoding="utf-8", errors="replace") as smaps:
                mapped_kb = _pmd_kb(smaps, self.address, self.size)
        except (OSError, ValueError):
            mapped_kb = None
        coverage = "unknown" if mapped_kb is None else f"{100 * mapped_kb * 1024 / self.size:.3f}"
        logger.info(
            "Shared Engram THP %s %s address_mod_2m=%d registered_bytes=%d ShmemPmdMapped_kB=%s coverage_pct=%s",
            phase,
            registration,
            self.address % ALIGNMENT,
            self.size,
            mapped_kb if mapped_kb is not None else "unknown",
            coverage,
        )


def _pmd_kb(lines: Iterable[str], address: int, size: int) -> int | None:
    """Sum complete, contiguous VMAs. Missing counters or partial overlaps are unknown."""
    cursor = address
    end = address + size
    total = 0
    pending = False
    for line in lines:
        if line.startswith("ShmemPmdMapped:") and pending:
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB":
                return None
            total += int(fields[1])
            pending = False
            if cursor == end:
                return total
        elif line and line[0] in "0123456789abcdef":
            bounds = line.partition(" ")[0]
            if "-" not in bounds:
                continue
            start_hex, stop_hex = bounds.split("-", 1)
            start, stop = int(start_hex, 16), int(stop_hex, 16)
            if stop <= address:
                continue
            if pending or start != cursor or stop > end:
                return None
            cursor = stop
            pending = True
    return None
