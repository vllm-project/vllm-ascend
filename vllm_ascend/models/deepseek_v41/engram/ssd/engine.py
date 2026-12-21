# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023-2025 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Engram SSD offload: persistent O_DIRECT row reader.

Python wrapper of ``native/ssd_fill.c``. Contract (phase-3 docs/04 §8):
``fill`` returns only after every requested row's 256B codes + native scales
have been copied into the payload planes; any short read / IO error fails
the whole batch without writing the failed rows, and in-flight requests
are drained before returning. Completions are validated by batch
generation so stale events from a previous batch can never be applied.

The native library ships in the wheel via the ``engram_ssd_c`` CMake
target; no runtime compilation is performed.
"""

from __future__ import annotations

import ctypes
import operator
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_NATIVE_DIR = _HERE / "native"
_LIB_NAME = "libengram_ssd.so"

_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


class SSDError(Exception):
    """Base error for the SSD engine (code + native detail string)."""

    def __init__(self, code: int, detail: str):
        super().__init__(f"[code={code}] {detail}")
        self.code = code
        self.detail = detail


class SSDEngineError(SSDError):
    """open/close/lifecycle error."""


class SSDReadError(SSDError):
    """fill-time IO/short-read/range error."""


class SSDInputError(SSDError):
    """Caller-side input validation error (never enters native code)."""


class _CError(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int32), ("detail", ctypes.c_char * 256)]


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    integer = ctypes.c_int
    pointer = ctypes.c_void_p
    count = ctypes.c_int64
    error = ctypes.POINTER(_CError)
    ids = np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")
    slots = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.ssdf_open_files.restype = pointer
    lib.ssdf_open_files.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        integer,
        ids,
        integer,
        integer,
        integer,
        integer,
        slots,
        integer,
        error,
    ]
    fill_args = [ids, slots, count, pointer, pointer, count, ctypes.POINTER(ctypes.c_double), error]
    lib.ssdf_fill.argtypes = [pointer, *fill_args]
    lib.ssdf_fill_layer.argtypes = [pointer, integer, *fill_args]
    lib.ssdf_bind_workers.argtypes = [pointer, slots, integer]
    lib.ssdf_close.argtypes = [pointer]
    lib.ssdf_close.restype = None
    lib.ssdf_stats.argtypes = [pointer, np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS"), count]
    lib.ssdf_stats.restype = None
    lib.ssdf_stats_ms.argtypes = [pointer, np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"), count]
    lib.ssdf_stats_ms.restype = None
    return lib


def load_native() -> ctypes.CDLL:
    """Locate and bind ``libengram_ssd.so``.

    Search order: vllm_ascend package root (wheel/develop convention shared
    with vllm_ascend_C), then the in-tree native/ directory beside this file
    (checkout convenience). No runtime compilation ever happens.
    """
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        # engine.py lives at vllm_ascend/models/deepseek_v41/engram/ssd/.
        package_root = _HERE.parents[3]
        candidates = [
            package_root / _LIB_NAME,  # wheel/develop install convention
            _NATIVE_DIR / _LIB_NAME,  # source-tree fallback
        ]
        for path in candidates:
            if path.exists():
                _LIB = _bind(ctypes.CDLL(str(path)))
                return _LIB
        raise SSDEngineError(
            6,
            f"{_LIB_NAME} not found (looked in {package_root} and {_NATIVE_DIR}); "
            f"build vllm_ascend with COMPILE_CUSTOM_KERNELS=1 so the "
            f"engram_ssd_c target is packaged",
        )


class SSDFillEngine:
    """Persistent libaio engine reading native rows (INT8/FP32: 288B; FP8/E8M0: 264B).

    Args:
        table_paths: one full packed file, or two files where the second is
            an exact layer-14 slice.
        layer_rows: logical row count per layer.
        layer_bases: packed global row base per layer.
        threads_per_disk: persistent worker threads per disk (16 calibrated).
        qd: queue depth per worker. Calibrated value 1024; do not change it
            together with io_nr in one experiment.
        io_nr: io_setup request events per worker (default 2*qd). Verified
            independently from qd in phase-3 runs (1280 sufficient at
            qd=1024 under saturation, saving aio-nr quota vs 2048).
        cpu_base: first pinned CPU for workers (cpu_base+i); negative = no
            pinning.
    """

    def __init__(
        self,
        table_paths: list[str],
        *,
        layer_rows: list[int],
        layer_bases: list[int],
        threads_per_disk: int = 16,
        qd: int = 1024,
        io_nr: int | None = None,
        cpu_base: int = -1,
        cpu_base_second: int | None = None,
        row_bytes: int = 288,
    ):
        self._lock = threading.RLock()
        if len(layer_rows) != len(layer_bases) or not layer_rows:
            raise SSDInputError(1, f"layer_rows/bases mismatch: {layer_rows} vs {layer_bases}")
        self.dual = len(table_paths) == 2
        if len(table_paths) not in (1, 2) or (self.dual and len(layer_rows) != 2):
            raise SSDInputError(1, "expected a packed file, or one file per layer for two layers")
        if row_bytes not in (264, 288):
            raise SSDInputError(1, f"Unsupported row size: {row_bytes}")
        self.row_bytes = row_bytes
        self.scale_bytes = row_bytes - 256
        self.layer_rows = [operator.index(n) for n in layer_rows]
        self.layer_bases = [operator.index(b) for b in layer_bases]
        bounds = []
        for base, size in zip(self.layer_bases, self.layer_rows):
            if base < 0 or size < 0 or (bounds and base < bounds[-1]) or base + size > (2**63 - 1) // row_bytes:
                raise SSDInputError(1, f"invalid or overlapping interval with base {base} and size {size}")
            bounds.extend((base, base + size))
        self.total_rows = bounds[-1]
        paths = (ctypes.c_char_p * len(table_paths))(*(str(path).encode() for path in table_paths))
        cpu = np.array([cpu_base, cpu_base if cpu_base_second is None else cpu_base_second], dtype=np.int32)
        io_nr = 2 * qd if io_nr is None else io_nr
        self._owner_pid = os.getpid()
        self._lib = load_native()
        err = _CError()
        self._h = self._lib.ssdf_open_files(
            paths,
            len(paths),
            np.asarray(bounds, np.uint64),
            len(layer_rows),
            threads_per_disk,
            qd,
            io_nr,
            cpu,
            row_bytes,
            ctypes.byref(err),
        )
        if not self._h:
            raise SSDEngineError(err.code, err.detail.decode(errors="replace"))

    def bind_workers(self, cpus: list[int]) -> None:
        """Pin this rank's persistent I/O workers in table-file order."""
        cores = np.ascontiguousarray(cpus, dtype=np.int32)
        with self._lock:
            rc = self._lib.ssdf_bind_workers(self._h, cores, len(cores))
        if rc:
            raise OSError(rc, f"Cannot bind Engram SSD workers to CPUs {cpus}")

    def fill(
        self, ids: np.ndarray, slots: np.ndarray, codes: np.ndarray, scales: np.ndarray, *, layer: int | None = None
    ) -> dict[str, Any]:
        """Read miss rows and scatter into payload planes.

        ``ids`` are packed global row ids (uint64); ``slots`` the target DDR
        slot per id (int32, same length); ``codes``/``scales`` writable
        C-contiguous uint8 planes of shape [capacity, 256] / [capacity, scale_bytes].
        A known zero-based layer index dispatches directly to its file.
        """
        if not self._h:
            raise SSDEngineError(5, "engine is closed")
        ids = np.asarray(ids)
        slots = np.asarray(slots)
        if ids.ndim != 1 or slots.ndim != 1:
            raise SSDInputError(1, "ids/slots must be 1-D")
        if ids.dtype != np.uint64 or slots.dtype != np.int32:
            raise SSDInputError(1, f"dtype must be uint64/int32, got {ids.dtype}/{slots.dtype}")
        if not ids.flags["C_CONTIGUOUS"] or not slots.flags["C_CONTIGUOUS"]:
            raise SSDInputError(1, "ids/slots must be C-contiguous")
        if len(ids) != len(slots):
            raise SSDInputError(1, f"ids/slots length mismatch: {len(ids)} vs {len(slots)}")
        with self._lock:
            handle, code_ptr, scale_ptr, capacity = self.reader_target(codes, scales)
            err = _CError()
            wall = ctypes.c_double()
            args = (ids, slots, len(ids), code_ptr, scale_ptr, capacity, ctypes.byref(wall), ctypes.byref(err))
            if layer is None:
                rc = self._lib.ssdf_fill(handle, *args)
            else:
                rc = self._lib.ssdf_fill_layer(handle, operator.index(layer), *args)
        if rc:
            raise SSDReadError(rc, err.detail.decode(errors="replace"))
        return {"rows": len(ids), "wall_ms": wall.value}

    def reader_target(self, codes, scales) -> tuple[int, int, int, int]:
        """Borrow the reader and destination addresses until the owner's reader thread joins."""
        with self._lock:
            if not self._h:
                raise SSDEngineError(5, "engine is closed")
            self._validate_planes(codes, scales)
            return self._h, codes.ctypes.data, scales.ctypes.data, codes.shape[0]

    def _validate_planes(self, codes, scales):
        if (
            codes.ndim != 2
            or codes.dtype != np.uint8
            or codes.shape[1] != 256
            or not codes.flags["C_CONTIGUOUS"]
            or not codes.flags["WRITEABLE"]
        ):
            raise SSDInputError(1, f"codes must be writable uint8[cap,256], got {codes.shape} {codes.dtype}")
        if (
            scales.ndim != 2
            or scales.dtype != np.uint8
            or scales.shape[1] != self.scale_bytes
            or not scales.flags["C_CONTIGUOUS"]
            or not scales.flags["WRITEABLE"]
        ):
            raise SSDInputError(
                1, f"scales must be writable uint8[cap,{self.scale_bytes}], got {scales.shape} {scales.dtype}"
            )
        if codes.shape[0] != scales.shape[0]:
            raise SSDInputError(1, f"plane capacity mismatch: {codes.shape[0]} vs {scales.shape[0]}")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if not self._h:
                return {}
            out = np.zeros(10, np.int64)
            ms = np.zeros(2, np.float64)
            self._lib.ssdf_stats(self._h, out, 10)
            self._lib.ssdf_stats_ms(self._h, ms, 2)
        names = (
            "rows",
            "ge_calls",
            "ge_events",
            "fails",
            "stale_events",
            "partial_submits",
            "eagain",
            "eintr",
            "poisoned",
            "rsv",
        )
        d: dict[str, Any] = dict(zip(names, (int(v) for v in out)))
        d["extract_ms"] = float(ms[0])
        d["submit_ms"] = float(ms[1])
        return d

    def close(self) -> None:
        with self._lock:
            h = getattr(self, "_h", None)
            if h:
                self._lib.ssdf_close(h)
                self._h = None

    def __del__(self) -> None:
        # Only the process that opened the reader owns its native worker threads.
        if getattr(self, "_h", None) and self._owner_pid == os.getpid():
            self.close()

    def __enter__(self) -> SSDFillEngine:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
