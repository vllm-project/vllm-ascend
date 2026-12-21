# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `fused_eh_norm` int64 offset widening, 65535 grid cap, and N == 0."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[5]
_SRC_PATH = _ROOT / "vllm_ascend/ops/triton/linearnorm/fused_eh_norm.py"


class _I32Scalar:
    """Strict 32-bit signed scalar mirroring Triton int32 arithmetic wraparound."""

    def __init__(self, value: int, *, wide: bool = False):
        self.wide = wide
        self.value = int(value) if wide else int(np.int32(value))

    def to(self, dtype: str) -> _I32Scalar:
        return _I32Scalar(self.value, wide=(dtype == "int64"))

    def __index__(self) -> int:
        return self.value

    def __mul__(self, other: int | _I32Scalar) -> _I32Scalar:
        if isinstance(other, _I32Scalar):
            wide = self.wide or other.wide
            return _I32Scalar(self.value * other.value, wide=wide)
        return _I32Scalar(self.value * int(other), wide=self.wide)

    def __add__(self, other: int | _I32Scalar | np.ndarray):
        if isinstance(other, np.ndarray):
            return self.value + other
        if isinstance(other, _I32Scalar):
            return _I32Scalar(self.value + other.value, wide=(self.wide or other.wide))
        return _I32Scalar(self.value + int(other), wide=self.wide)


class _Buf:
    def __init__(self, arr: np.ndarray, *, record_offsets: list[int] | None = None):
        self.arr = arr.reshape(-1)
        self.record_offsets = record_offsets

    def __add__(self, offset):
        if isinstance(offset, _I32Scalar):
            if self.record_offsets is not None:
                self.record_offsets.append(offset.value)
            return _BufRef(self.arr, np.array(offset.value, dtype=np.int64))
        if isinstance(offset, np.ndarray):
            if self.record_offsets is not None:
                self.record_offsets.append(int(offset[0]))
            return _BufRef(self.arr, offset.astype(np.int64))
        return _BufRef(self.arr, np.array(int(offset), dtype=np.int64))


class _BufRef:
    def __init__(self, flat: np.ndarray, indices: np.ndarray):
        self.flat = flat
        self.indices = indices

    def __add__(self, delta):
        val = delta.value if isinstance(delta, _I32Scalar) else delta
        return _BufRef(self.flat, self.indices + val)


class _FakeTL:
    constexpr = object
    int64 = "int64"
    float32 = "float32"

    def __init__(self):
        self.pid = 0
        self.nprogs = 1

    def program_id(self, axis: int) -> _I32Scalar:
        assert axis == 0
        return _I32Scalar(self.pid, wide=False)

    def num_programs(self, axis: int) -> _I32Scalar:
        assert axis == 0
        return _I32Scalar(self.nprogs, wide=False)

    @staticmethod
    def arange(start: int, end: int) -> np.ndarray:
        return np.arange(start, end, dtype=np.int64)

    @staticmethod
    def load(ref: _BufRef, mask=None, other=0.0):
        idx = ref.indices
        if idx.ndim == 0:
            return float(ref.flat[int(idx)])
        out = np.full(idx.shape, other, dtype=np.float32)
        valid = np.ones(idx.shape, dtype=bool) if mask is None else mask
        out[valid] = ref.flat[idx[valid]].astype(np.float32)
        return _Arr(out)

    @staticmethod
    def store(ref: _BufRef, val, mask=None):
        arr = val.arr if isinstance(val, _Arr) else np.asarray(val, dtype=np.float32)
        valid = np.ones(ref.indices.shape, dtype=bool) if mask is None else mask
        ref.flat[ref.indices[valid]] = arr[valid].astype(ref.flat.dtype)

    @staticmethod
    def where(cond, x, y):
        y_arr = y.arr if isinstance(y, _Arr) else np.asarray(y, dtype=np.float32)
        return _Arr(np.where(cond, x, y_arr).astype(np.float32))

    @staticmethod
    def sum(x, axis=0):
        arr = x.arr if isinstance(x, _Arr) else np.asarray(x, dtype=np.float32)
        return float(np.sum(arr, axis=axis))

    @staticmethod
    def rsqrt(x):
        return float(1.0 / np.sqrt(x))


class _Arr:
    def __init__(self, arr: np.ndarray):
        self.arr: np.ndarray[Any, Any] = arr.astype(np.float32)

    def to(self, _dtype: str) -> _Arr:
        return self

    def __mul__(self, other):
        o = other.arr if isinstance(other, _Arr) else other
        return _Arr(self.arr * o)

    def __rmul__(self, other):
        return self.__mul__(other)


def _load_fused_eh_norm(tl_obj: _FakeTL | None = None, kernel_mock: Any = None):
    tl = tl_obj if tl_obj is not None else _FakeTL()

    captured_jit_kwargs: dict[str, dict[str, Any]] = {}

    def _jit(*jit_args, **jit_kwargs):
        def _wrap(fn):
            captured_jit_kwargs[fn.__name__] = dict(jit_kwargs)
            if kernel_mock is not None and fn.__name__ == "_fused_eh_norm_kernel":
                return kernel_mock

            class _Launcher:
                def __call__(self, *args, **kwargs):
                    return fn(*args, **kwargs)

                def __getitem__(self, grid):
                    def _run(*args, **kwargs):
                        kwargs.pop("enable_fp_fusion", None)
                        tl.nprogs = int(grid[0])
                        for p in range(tl.nprogs):
                            tl.pid = p
                            fn(*args, **kwargs)

                    return _run

            return _Launcher()

        if len(jit_args) == 1 and callable(jit_args[0]) and not jit_kwargs:
            return _wrap(jit_args[0])
        return _wrap

    triton = SimpleNamespace(
        jit=_jit,
        next_power_of_2=lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length(),
    )
    orig_range = range

    def _triton_range(start, stop, step=1):
        return [_I32Scalar(v, wide=False) for v in orig_range(int(start), int(stop), int(step))]

    src = _SRC_PATH.read_text(encoding="utf-8").replace("from vllm.triton_utils import tl, triton", "")
    ns: dict[str, Any] = {"torch": torch, "tl": tl, "triton": triton, "range": _triton_range}
    exec(compile(src, str(_SRC_PATH), "exec"), ns)
    ns["_captured_jit_kwargs"] = captured_jit_kwargs
    return ns, tl


def test_fused_eh_norm_empty_batch_skips_kernel_launch():
    kernel = MagicMock()
    ns, _ = _load_fused_eh_norm(kernel_mock=kernel)
    e = torch.empty((0, 64), dtype=torch.bfloat16)
    h = torch.empty((0, 64), dtype=torch.bfloat16)
    w = torch.ones(64, dtype=torch.bfloat16)

    out = ns["fused_eh_norm"](None, e, h, w, w, 1e-5)
    assert out.shape == (0, 128)
    kernel.__getitem__.assert_not_called()


def test_fused_eh_norm_caps_grid_at_65535():
    kernel = MagicMock()
    ns, _ = _load_fused_eh_norm(kernel_mock=kernel)
    e = torch.empty((70000, 16), dtype=torch.float32)
    h = torch.empty((70000, 16), dtype=torch.float32)
    w = torch.ones(16, dtype=torch.float32)

    ns["fused_eh_norm"](None, e, h, w, w, 1e-5)
    kernel.__getitem__.assert_called_once_with((65535,))


def test_fused_eh_norm_kernel_uses_int64_token_offsets_and_grid_stride():
    """Verify both multi-step grid-stride accuracy and no int32 wrap at tok*stride >= 2^31."""
    ns, tl = _load_fused_eh_norm()
    kernel = ns["_fused_eh_norm_kernel"]

    # 1) Multi-iteration grid-stride numerical equivalence (11 tokens across 4 programs).
    torch.manual_seed(7)
    n, h = 11, 13
    pos = torch.tensor([0, 1, 2, 0, 5, 6, 7, 8, 0, 10, 11], dtype=torch.int64)
    embeds = torch.randn(n, h, dtype=torch.float32)
    prev = torch.randn(n, h, dtype=torch.float32)
    ew = torch.randn(h, dtype=torch.float32)
    hw = torch.randn(h, dtype=torch.float32)
    out: np.ndarray[Any, Any] = np.zeros((n, 2 * h), dtype=np.float32)

    kernel[(4,)](
        _Buf(pos.numpy()),
        _Buf(embeds.numpy()),
        h,
        _Buf(prev.numpy()),
        h,
        _Buf(ew.numpy()),
        _Buf(hw.numpy()),
        1e-5,
        _Buf(out),
        2 * h,
        n,
        h,
        16,
        1,
        1,
        True,
        1e-4,
    )
    masked = torch.where(pos[:, None] == 0, 0.0, embeds)
    ref = torch.cat(
        (F.rms_norm(masked, (h,), ew, 1e-5), F.rms_norm(prev, (h,), hw, 1e-4)),
        dim=-1,
    ).numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    # 2) Int32 overflow regression: tok_idx = 131072, out_stride = 16384 -> 2^31 (wraps in int32!).
    # Inject a strict int32 range wrapper so tok_idx starts at _I32Scalar(131072).
    offsets_seen: list[int] = []

    class _OffsetProbeBuf:
        def __add__(self, offset):
            val = offset.value if isinstance(offset, _I32Scalar) else int(offset[0])
            offsets_seen.append(val)
            return _BufRef(np.zeros(32, dtype=np.float32), np.zeros(16, dtype=np.int64))

    class _ProbeTL(_FakeTL):
        def program_id(self, axis: int) -> _I32Scalar:
            return _I32Scalar(131072, wide=False)

        def num_programs(self, axis: int) -> _I32Scalar:
            return _I32Scalar(1, wide=False)

    ns_probe, _ = _load_fused_eh_norm(tl_obj=_ProbeTL())
    ns_probe["_fused_eh_norm_kernel"].__call__(
        None,
        _OffsetProbeBuf(),
        8192,
        _OffsetProbeBuf(),
        8192,
        _Buf(np.ones(16, dtype=np.float32)),
        _Buf(np.ones(16, dtype=np.float32)),
        1e-5,
        _OffsetProbeBuf(),
        16384,
        131073,
        16,
        16,
        1,
        1,
        False,
        1e-5,
    )
    # Out offset at tok=131072 with out_stride=16384 must be +2**31, never -2**31.
    assert 131072 * 16384 in offsets_seen, f"int32 overflow detected: {offsets_seen}"
    assert all(off >= 0 for off in offsets_seen), f"negative wrapped offset: {offsets_seen}"


def test_fused_eh_norm_do_not_specialize_covers_runtime_strides_and_len():
    ns, _ = _load_fused_eh_norm()
    dns = set(ns["_captured_jit_kwargs"]["_fused_eh_norm_kernel"].get("do_not_specialize") or ())
    assert {"embeds_stride", "prev_stride", "out_stride", "num_tokens"}.issubset(dns)
