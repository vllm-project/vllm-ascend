# SPDX-License-Identifier: Apache-2.0
"""Shared flat row directory and node-local wait-all SSD reader."""

from __future__ import annotations

import ctypes
import errno
import math
import mmap
import operator
import os
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache

import numpy as np

from vllm_ascend.distributed.shared_backing import shared_backing

from .engine import load_native

_LAYERS = 2
_MAX_INT = (1 << 31) - 1
_STATS = ("unique_misses", "joined", "evictions", "spill_rows", "physical_reads")


@cache
def _native():
    lib = load_native()
    ptr, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
    i64, u64, size = ctypes.c_int64, ctypes.c_uint64, ctypes.c_size_t
    for name, result, args in (
        ("sd_bytes", size, [i32] * 4),
        ("sd_attach", i32, [ptr, size] + [i32] * 6 + [ctypes.POINTER(ptr)]),
        ("sd_detach", None, [ptr]),
        ("sd_fail", None, [ptr, i32]),
        ("sd_stop", None, [ptr]),
        ("sd_reserve", i32, [ptr, u32, u32, ptr, i32, ptr, i32, i64, i64, ptr]),
        ("sd_publish", i32, [ptr, u32, u32, u32, u64, u32, ptr, u32]),
        ("sd_retire", i32, [ptr, u32, u32]),
        ("sd_serve", None, [ptr, ptr, ptr, ptr, i64, ptr]),
        ("sd_reader_counts", None, [ptr, ptr]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, args
    return lib


@dataclass(frozen=True, eq=False)
class SharedLease:
    bank: int
    layer: int
    step: int
    window: int
    channel: int
    slots: np.ndarray
    stats: dict[str, int]


class _BankLayer:
    def __init__(self):
        self.lock = threading.Lock()
        self.lease = None
        self.published = False
        self.stats = (ctypes.c_int32 * len(_STATS))()
        self.plan = (ctypes.c_int32 * 2)()


class SharedDirectory:
    """Two 32-shard layers, process-private lease work and a shared miss mailbox.

    Rank zero creates the metadata mapping in local tmpfs. All ranks attach by
    name while the group is being constructed, then rank zero unlinks it.
    No distributed collective is used on the query path.
    """

    def __init__(self, layout, intervals, *, group=None, timeout_s=120.0):
        self.rank = 0 if group is None else group.rank_in_group
        self.group = group
        self._mapping = None
        self._handle = ctypes.c_void_p()
        self._thread = None
        self._reader_backing = None
        self._reader_detail = ctypes.create_string_buffer(256)
        self._closed = False
        self._timeout_ms = math.ceil(timeout_s * 1000)
        if not 0 < self._timeout_ms <= _MAX_INT:
            raise ValueError("invalid Engram shared reader timeout")
        self.regular_slots, self.max_rows, self.banks, self.peers = self._shape = tuple(
            operator.index(x) for x in (layout.regular_slots, layout.window_rows, layout.banks, layout.participants)
        )
        self.capacity = operator.index(layout.capacity)
        self._bounds = tuple((operator.index(lo), operator.index(hi)) for lo, hi in intervals)
        if (
            self.peers != (1 if group is None else group.world_size)
            or not 0 <= self.rank < self.peers
            or any(not 0 < x <= _MAX_INT for x in self._shape)
            or len(self._bounds) != _LAYERS
            or any(not 0 <= lo < hi <= _MAX_INT + 1 for lo, hi in self._bounds)
            or self.capacity != self.regular_slots + _LAYERS * self.banks * self.peers * self.max_rows
        ):
            raise ValueError("invalid Engram shared directory shape or manifest")
        self._lib = _native()
        self.mapping_bytes = self._lib.sd_bytes(*self._shape)
        if not self.mapping_bytes:
            raise ValueError(f"unsupported Engram shared directory shape {self._shape}")
        self._work = [[_BankLayer() for _ in range(_LAYERS)] for _ in range(self.banks)]
        self._initialize()

    def _attach(self, fd, initialize):
        if os.fstat(fd).st_size != self.mapping_bytes:
            raise ValueError("ranks computed different Engram shared metadata sizes")
        # Install this rank's page-table entries before the first random probe.
        # The owner has already reserved all shared tmpfs pages with posix_fallocate.
        self._mapping = mmap.mmap(
            fd, self.mapping_bytes, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE, prot=mmap.PROT_READ | mmap.PROT_WRITE
        )
        addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
        rc = self._lib.sd_attach(
            addr, self.mapping_bytes, *self._shape, self.rank, initialize, ctypes.byref(self._handle)
        )
        if rc:
            raise OSError(rc, "Engram directory attach failed")

    def _initialize(self):
        @contextmanager
        def create():
            with tempfile.NamedTemporaryFile(prefix="engram-directory-", dir="/dev/shm") as backing:
                # Reserve and initialize metadata before peers can open the name.
                os.posix_fallocate(backing.fileno(), 0, self.mapping_bytes)
                self._attach(backing.fileno(), True)
                yield backing.name

        try:
            with shared_backing(self.group, create) as path:
                if self.rank:
                    with open(path, "r+b") as backing:
                        self._attach(backing.fileno(), False)
        except BaseException:
            self._detach()
            raise

    def _detach(self):
        if self._handle.value is not None:
            self._lib.sd_detach(self._handle)
            self._handle = ctypes.c_void_p()
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None

    def start_reader(self, engine, codes, scales):
        """Start the owner's sole blocking SSD dispatch thread after engine setup."""
        if self.rank or self._thread is not None or self._closed:
            raise RuntimeError("shared Engram reader can only start once on its owner")
        target = engine.reader_target(codes, scales)
        if target[-1] != self.capacity:
            raise ValueError("Engram reader plane capacity differs from its directory")
        # ctypes releases the GIL for the entire serve loop. Keep every raw
        # pointer's backing alive until the native thread has actually drained.
        self._reader_backing = engine, codes, scales

        def serve():
            self._lib.sd_serve(self._handle, *target, self._reader_detail)

        thread = threading.Thread(target=serve, name="engram-shared-reader", daemon=True)
        thread.start()
        self._thread = thread

    def reader_counts(self):
        """Owner's cumulative (completed windows, physical rows) for each layer."""
        with self._work[0][0].lock:
            if self.rank or self._closed:
                raise RuntimeError("Engram reader counts require the open owner")
            counts = (ctypes.c_uint64 * (2 * _LAYERS))()
            self._lib.sd_reader_counts(self._handle, counts)
            return tuple(zip(counts[::2], counts[1::2]))

    def reserve(self, bank, layer, generation, rows, slots, *, force_full_reads=False, window=0, channel=None):
        """Deduplicate, pin and reserve rows; output slots follow original order."""
        bank, layer, generation, window = map(operator.index, (bank, layer, generation, window))
        channel = bank if channel is None else operator.index(channel)
        if not (
            0 <= bank < self.banks
            and 0 <= channel < self.banks
            and 0 <= layer < _LAYERS
            and 0 < generation < (1 << 64)
            and 0 <= window <= _MAX_INT
        ):
            raise ValueError("invalid Engram tag, channel, or bank")
        for a in (rows, slots):
            if not (
                isinstance(a, np.ndarray)
                and a.dtype == np.int32
                and a.ndim == 1
                and a.flags.aligned
                and a.flags.c_contiguous
            ):
                raise ValueError("shared Engram rows/slots must be aligned contiguous 1-D int32")
        if (
            len(rows) != len(slots)
            or len(rows) > self.max_rows
            or not slots.flags.writeable
            or np.shares_memory(rows, slots)
        ):
            raise ValueError("invalid Engram row count or slot output")
        state = self._work[bank][layer]
        with state.lock:
            if self._closed or state.lease is not None:
                raise RuntimeError("closed shared directory or active Engram lease")
            rc = self._lib.sd_reserve(
                self._handle,
                bank,
                layer,
                rows.ctypes.data,
                len(rows),
                slots.ctypes.data,
                bool(force_full_reads),
                *self._bounds[layer],
                state.stats,
            )
            if rc:
                raise RuntimeError(f"shared Engram reserve rank={self.rank} layer={layer}: {os.strerror(rc)}")
            try:
                state.lease = SharedLease(
                    bank, layer, generation, window, channel, slots, dict(zip(_STATS, state.stats))
                )
            except BaseException:
                self.fail()
                raise
            state.published = False
            return state.lease

    def publish(self, lease, *, total_count=0, wants_prefetch=False):
        """Post even an empty lane and await all peers, physical reads and joined insertions.

        Return the largest local query count and the group's prefetch decision.
        Both are carried in the ordinary miss mailbox.
        """
        total_count = operator.index(total_count)
        if not 0 <= total_count <= _MAX_INT:
            raise ValueError("invalid Engram window planning count")
        state = self._state(lease)
        with state.lock:
            if state.lease is not lease or state.published:
                raise RuntimeError("expired or already published Engram lease")
            state.plan[:] = (total_count, bool(wants_prefetch))
            rc = self._lib.sd_publish(
                self._handle,
                lease.bank,
                lease.layer,
                lease.channel,
                lease.step,
                lease.window,
                state.plan,
                self._timeout_ms,
            )
            if rc:
                detail = self._reader_detail.value if rc == errno.EIO else b""
                cause = OSError(rc, detail.decode(errors="replace")) if detail else None
                raise RuntimeError(
                    f"shared Engram publish rank={self.rank} channel={lease.channel} "
                    f"layer={lease.layer} generation={lease.step} window={lease.window}: "
                    f"{os.strerror(rc)}"
                ) from cause
            state.published = True
            return state.plan[0], bool(state.plan[1])

    def _state(self, lease):
        if not (isinstance(lease, SharedLease) and 0 <= lease.bank < self.banks and 0 <= lease.layer < _LAYERS):
            raise RuntimeError("foreign Engram lease")
        return self._work[lease.bank][lease.layer]

    def retire(self, lease):
        """Release pins only after the caller synchronizes the last UVA read."""
        state = self._state(lease)
        with state.lock:
            if state.lease is not lease or not state.published:
                raise RuntimeError("expired or unpublished Engram lease")
            rc = self._lib.sd_retire(self._handle, lease.bank, lease.layer)
            if rc:
                raise RuntimeError(f"shared Engram retirement failed: {os.strerror(rc)}")
            state.lease = None

    def fail(self):
        """Cancel the entire session and wake blocked readers and publishers."""
        if self._handle.value is not None:
            self._lib.sd_fail(self._handle, errno.ECANCELED)

    def abort(self, lease):
        state = self._state(lease)
        with state.lock:
            if state.lease is not lease or state.published:
                raise RuntimeError("expired or published Engram lease")
            # Other workers can already hold references to this insertion.
            self.fail()
            state.lease = None

    def close(self):
        with ExitStack() as locks:
            for bank in self._work:
                for state in bank:
                    locks.enter_context(state.lock)
            if self._closed:
                return
            if any(state.lease is not None for bank in self._work for state in bank):
                raise RuntimeError("cannot close shared Engram directory with active consumers")
            if self._thread is not None:
                self._lib.sd_stop(self._handle)
                self._thread.join(timeout=self._timeout_ms / 1000)
                if self._thread.is_alive():
                    # A physical SSD read can still write the plane even after
                    # every wait-all sender has observed the session failure.
                    raise RuntimeError("shared Engram reader has not drained; retaining engine and mapped planes")
            self._detach()
            self._reader_backing = None
            self._closed = True
