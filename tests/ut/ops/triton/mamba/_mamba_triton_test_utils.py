# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight CPU `tl` shim for Mamba Triton kernel unit tests."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[5]
_DTYPE_TO_NP = {"uint8": np.uint8, "int32": np.int32, "int64": np.int64, "uint64": np.uint64}


class _Ptr:
    def __init__(self, addr: int, dtype: str):
        self.addr = int(addr)
        self.dtype = dtype
        self.itemsize = np.dtype(_DTYPE_TO_NP[dtype]).itemsize

    def __add__(self, offset):
        if isinstance(offset, np.ndarray):
            return _PtrVec(self.addr + offset.astype(np.int64) * self.itemsize, self.dtype)
        return _Ptr(self.addr + int(offset) * self.itemsize, self.dtype)


class _PtrVec:
    def __init__(self, addrs: np.ndarray, dtype: str):
        self.addrs = addrs
        self.dtype = dtype


class _Scalar(int):
    def to(self, target):
        if isinstance(target, tuple) and target[0] == "ptr":
            return _Ptr(int(self), target[1])
        return _Scalar(int(self))

    def _bin(self, other: Any, fn: Any) -> Any:
        return NotImplemented if isinstance(other, np.ndarray) else _Scalar(fn(int(self), int(other)))

    def _rbin(self, other: Any, fn: Any) -> Any:
        return NotImplemented if isinstance(other, np.ndarray) else _Scalar(fn(int(other), int(self)))

    def __add__(self, o: Any) -> Any:
        return self._bin(o, lambda a, b: a + b)

    def __radd__(self, o: Any) -> Any:
        return self._rbin(o, lambda a, b: a + b)

    def __sub__(self, o: Any) -> Any:
        return self._bin(o, lambda a, b: a - b)

    def __rsub__(self, o: Any) -> Any:
        return self._rbin(o, lambda a, b: a - b)

    def __mul__(self, o: Any) -> Any:
        return self._bin(o, lambda a, b: a * b)

    def __rmul__(self, o: Any) -> Any:
        return self._rbin(o, lambda a, b: a * b)

    def __floordiv__(self, o: Any) -> Any:
        return self._bin(o, lambda a, b: a // b)

    def __rfloordiv__(self, o: Any) -> Any:
        return self._rbin(o, lambda a, b: a // b)

    def __or__(self, o: Any) -> Any:
        return self._bin(o, lambda a, b: a | b)

    def __ror__(self, o: Any) -> Any:
        return self._rbin(o, lambda a, b: a | b)

    def __and__(self, o: Any) -> Any:
        return self._bin(o, lambda a, b: a & b)

    def __rand__(self, o: Any) -> Any:
        return self._rbin(o, lambda a, b: a & b)


class _FakeTritonLang:
    constexpr = object
    uint8, int32, int64, uint64 = "uint8", "int32", "int64", "uint64"

    def __init__(self):
        self.pids = (0, 0, 0)

    def program_id(self, axis: int) -> _Scalar:
        return _Scalar(self.pids[axis])

    @staticmethod
    def pointer_type(dtype: str):
        return ("ptr", dtype)

    @staticmethod
    def arange(start: int, end: int) -> np.ndarray:
        return np.arange(start, end, dtype=np.int64)

    @staticmethod
    def cdiv(a: int, b: int) -> _Scalar:
        return _Scalar(math.ceil(int(a) / int(b)))

    @staticmethod
    def minimum(a: int, b: int) -> _Scalar:
        return _Scalar(min(int(a), int(b)))

    @staticmethod
    def where(cond, x, y):
        return _Scalar(int(x) if bool(cond) else int(y))

    @staticmethod
    def load(ptr, mask=None):
        if isinstance(ptr, _PtrVec):
            np_dtype = _DTYPE_TO_NP[ptr.dtype]
            ctype = np.ctypeslib.as_ctypes_type(np_dtype)
            out: np.ndarray[Any, Any] = np.zeros(len(ptr.addrs), dtype=np_dtype)
            for idx, addr in enumerate(ptr.addrs):
                if mask is None or bool(mask[idx]):
                    out[idx] = ctypes.cast(int(addr), ctypes.POINTER(ctype)).contents.value
            return out
        if isinstance(ptr, _Ptr):
            ctype = np.ctypeslib.as_ctypes_type(_DTYPE_TO_NP[ptr.dtype])
            return _Scalar(ctypes.cast(ptr.addr, ctypes.POINTER(ctype)).contents.value)
        raise TypeError(f"Unsupported load target: {type(ptr)}")

    @staticmethod
    def store(ptr, value, mask=None):
        if isinstance(ptr, _PtrVec):
            ctype = np.ctypeslib.as_ctypes_type(_DTYPE_TO_NP[ptr.dtype])
            for idx, addr in enumerate(ptr.addrs):
                if mask is None or bool(mask[idx]):
                    cell: Any = ctypes.cast(int(addr), ctypes.POINTER(ctype)).contents
                    cell.value = int(value[idx])
            return
        if isinstance(ptr, _Ptr):
            ctype = np.ctypeslib.as_ctypes_type(_DTYPE_TO_NP[ptr.dtype])
            cell_s: Any = ctypes.cast(ptr.addr, ctypes.POINTER(ctype)).contents
            cell_s.value = int(value)
            return
        raise TypeError(f"Unsupported store target: {type(ptr)}")


def as_ptr(tensor: torch.Tensor | None) -> _Ptr | None:
    if tensor is None:
        return None
    dtype_map = {torch.uint8: "uint8", torch.int32: "int32", torch.int64: "int64"}
    return _Ptr(tensor.data_ptr(), dtype_map[tensor.dtype])


def load_kernel_module(rel_path: str) -> dict[str, Any]:
    tl = _FakeTritonLang()

    class _KernelLauncher:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                g0, g1, g2 = (grid + (1, 1, 1))[:3]
                for b in range(g0):
                    for s in range(g1):
                        for t in range(g2):
                            tl.pids = (b, s, t)
                            self.fn(*args, **kwargs)

            return _run

    triton = SimpleNamespace(jit=lambda fn: _KernelLauncher(fn))
    source = (_ROOT / rel_path).read_text(encoding="utf-8").replace("from vllm.triton_utils import tl, triton", "")
    ns: dict[str, Any] = {"tl": tl, "triton": triton}
    exec(compile(source, rel_path, "exec"), ns)
    return ns
