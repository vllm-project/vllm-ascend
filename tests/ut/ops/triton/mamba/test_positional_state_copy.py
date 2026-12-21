# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU interpreter unit tests for positional Mamba state copying (`conv_width < 0`).

Executes the production Triton kernel bodies in `precopy.py` and `postprocess.py`
directly against CPU `torch.Tensor` buffers via a lightweight `tl` shim so CI
validates positional vs temporal block-table indexing without requiring an NPU.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[5]
_DTYPE_TO_NP = {
    "uint8": np.uint8,
    "int32": np.int32,
    "int64": np.int64,
    "uint64": np.uint64,
}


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

    def _binop(self, other, op):
        if isinstance(other, np.ndarray):
            return NotImplemented
        return _Scalar(op(int(self), int(other)))

    def _rbinop(self, other, op):
        if isinstance(other, np.ndarray):
            return NotImplemented
        return _Scalar(op(int(other), int(self)))

    def __add__(self, other):
        return self._binop(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self._rbinop(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._binop(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._rbinop(other, lambda a, b: a - b)

    def __mul__(self, other):
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._rbinop(other, lambda a, b: a * b)

    def __floordiv__(self, other):
        return self._binop(other, lambda a, b: a // b)

    def __rfloordiv__(self, other):
        return self._rbinop(other, lambda a, b: a // b)

    def __or__(self, other):
        return self._binop(other, lambda a, b: a | b)

    def __ror__(self, other):
        return self._rbinop(other, lambda a, b: a | b)

    def __and__(self, other):
        return self._binop(other, lambda a, b: a & b)

    def __rand__(self, other):
        return self._rbinop(other, lambda a, b: a & b)


class _FakeTritonLang:
    constexpr = object
    uint8 = "uint8"
    int32 = "int32"
    int64 = "int64"
    uint64 = "uint64"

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
            np_dtype = _DTYPE_TO_NP[ptr.dtype]
            ctype = np.ctypeslib.as_ctypes_type(np_dtype)
            return _Scalar(ctypes.cast(ptr.addr, ctypes.POINTER(ctype)).contents.value)
        raise TypeError(f"Unsupported load target: {type(ptr)}")

    @staticmethod
    def store(ptr, value, mask=None):
        if isinstance(ptr, _PtrVec):
            np_dtype = _DTYPE_TO_NP[ptr.dtype]
            ctype = np.ctypeslib.as_ctypes_type(np_dtype)
            for idx, addr in enumerate(ptr.addrs):
                if mask is None or bool(mask[idx]):
                    cell: Any = ctypes.cast(int(addr), ctypes.POINTER(ctype)).contents
                    cell.value = int(value[idx])
            return
        if isinstance(ptr, _Ptr):
            np_dtype = _DTYPE_TO_NP[ptr.dtype]
            ctype = np.ctypeslib.as_ctypes_type(np_dtype)
            cell_scalar: Any = ctypes.cast(ptr.addr, ctypes.POINTER(ctype)).contents
            cell_scalar.value = int(value)
            return
        raise TypeError(f"Unsupported store target: {type(ptr)}")


def _as_ptr(tensor: torch.Tensor | None) -> _Ptr | None:
    if tensor is None:
        return None
    dtype_map = {
        torch.uint8: "uint8",
        torch.int32: "int32",
        torch.int64: "int64",
    }
    return _Ptr(tensor.data_ptr(), dtype_map[tensor.dtype])


def _load_kernel_module(rel_path: str):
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
    source = (_ROOT / rel_path).read_text(encoding="utf-8")
    source = source.replace("from vllm.triton_utils import tl, triton", "")
    ns: dict[str, Any] = {"tl": tl, "triton": triton}
    exec(compile(source, rel_path, "exec"), ns)
    return ns


@pytest.mark.parametrize("zero_temporal_bias", [False, True])
@pytest.mark.parametrize("temporal_tiles", [1, 2])
def test_precopy_positional_state_ignores_token_bias_cpu(zero_temporal_bias, temporal_tiles):
    """Positional states (conv_width == -1) must read block_table[req, src_col]."""
    mod = _load_kernel_module("vllm_ascend/ops/triton/mamba/precopy.py")
    kernel = mod["precopy_mamba_align_fused_kernel"]

    torch.manual_seed(101)
    num_reqs = 4
    max_cols = 6
    state_bytes = 259  # exercises both uint64 body and uint8 tail
    guard_bytes = 13
    num_blocks = num_reqs * max_cols + 1

    block_table = torch.arange(1, num_blocks, dtype=torch.int32).reshape(num_reqs, max_cols)
    src_col = torch.tensor([-1, 1, 1, 2], dtype=torch.int32)
    dst_col = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    bias = torch.tensor([0, 2, 2, 3], dtype=torch.int32)

    pos_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    tmp_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    pos_ref = pos_state.clone()
    tmp_ref = tmp_state.clone()
    for r in range(num_reqs):
        sc, dc, tb = int(src_col[r]), int(dst_col[r]), int(bias[r])
        if sc < 0 or sc == dc:
            continue
        pos_ref[int(block_table[r, dc]), :state_bytes] = pos_ref[int(block_table[r, sc]), :state_bytes].clone()
        tmp_src_col = sc if zero_temporal_bias else sc + tb
        tmp_ref[int(block_table[r, dc]), :state_bytes] = tmp_ref[int(block_table[r, tmp_src_col]), :state_bytes].clone()

    block_table_ptrs = torch.tensor([block_table.data_ptr()], dtype=torch.int64)
    base = torch.tensor([pos_state.data_ptr(), tmp_state.data_ptr()], dtype=torch.int64)
    stride = torch.tensor([pos_state.stride(0), tmp_state.stride(0)], dtype=torch.int64)
    elem_size = torch.tensor([1, 1], dtype=torch.int32)
    inner_size = torch.tensor([state_bytes, state_bytes], dtype=torch.int64)
    conv_width = torch.tensor([-1, 0], dtype=torch.int32)
    group = torch.zeros(2, dtype=torch.int32)
    zeros_i32 = torch.zeros(2, dtype=torch.int32)
    zeros_i64 = torch.zeros(2, dtype=torch.int64)

    kernel[(num_reqs, 2, temporal_tiles)](
        _as_ptr(dst_col),
        _as_ptr(src_col),
        _as_ptr(bias),
        _as_ptr(block_table_ptrs),
        block_table.stride(0),
        _as_ptr(base),
        _as_ptr(stride),
        _as_ptr(elem_size),
        _as_ptr(inner_size),
        _as_ptr(conv_width),
        _as_ptr(group),
        _as_ptr(zeros_i32),
        _as_ptr(zeros_i64),
        None,
        num_reqs,
        COPY_BLOCK_SIZE=16,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=False,
        ZERO_TEMPORAL_TOKEN_BIAS=zero_temporal_bias,
        TEMPORAL_TILES=temporal_tiles,
    )
    assert torch.equal(pos_state, pos_ref)
    assert torch.equal(tmp_state, tmp_ref)


@pytest.mark.parametrize("skip_temporal", [False, True])
@pytest.mark.parametrize("temporal_tiles", [1, 2])
def test_postprocess_positional_state_ignores_accept_token_bias_cpu(skip_temporal, temporal_tiles):
    """Positional states (conv_width == -1) ignore accept_token_bias and survive ReplaySSM."""
    mod = _load_kernel_module("vllm_ascend/ops/triton/mamba/postprocess.py")
    kernel = mod["postprocess_mamba_fused_kernel"]

    torch.manual_seed(202)
    state_bytes = 261
    guard_bytes = 11
    num_blocks = 12
    pos_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    tmp_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    pos_ref = pos_state.clone()
    tmp_ref = tmp_state.clone()

    # req 0: src=1 -> dst=0, accept_token_bias=2 (running=126, new_computed=129, accepted=4)
    # req 1: src=0 == dst=0, accept_token_bias=2 -> positional self-copy no-op, accepted_out=1
    block_table = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]], dtype=torch.int32)
    pos_ref[0, :state_bytes] = pos_ref[1, :state_bytes].clone()
    if not skip_temporal:
        tmp_ref[0, :state_bytes] = tmp_ref[3, :state_bytes].clone()
        tmp_ref[6, :state_bytes] = tmp_ref[8, :state_bytes].clone()

    accepted = torch.tensor([4, 4], dtype=torch.int32)
    state_idx = torch.tensor([1, 0], dtype=torch.int32)
    new_computed = torch.tensor([129, 129], dtype=torch.int32)
    bt_ptrs = torch.tensor([block_table.data_ptr()], dtype=torch.int64)
    base = torch.tensor([pos_state.data_ptr(), tmp_state.data_ptr()], dtype=torch.int64)
    stride = torch.tensor([pos_state.stride(0), tmp_state.stride(0)], dtype=torch.int64)
    elem_size = torch.tensor([1, 1], dtype=torch.int32)
    inner_size = torch.tensor([state_bytes, state_bytes], dtype=torch.int64)
    conv_width = torch.tensor([-1, 0], dtype=torch.int32)
    group = torch.zeros(2, dtype=torch.int32)
    zeros_i32 = torch.zeros(2, dtype=torch.int32)
    zeros_i64 = torch.zeros(2, dtype=torch.int64)
    accepted_out = torch.tensor([99, 99], dtype=torch.int32)

    kernel[(2, 2, temporal_tiles)](
        _as_ptr(accepted),
        _as_ptr(state_idx),
        None,
        _as_ptr(new_computed),
        None,
        _as_ptr(bt_ptrs),
        block_table.stride(0),
        _as_ptr(base),
        _as_ptr(stride),
        _as_ptr(elem_size),
        _as_ptr(inner_size),
        _as_ptr(conv_width),
        _as_ptr(group),
        _as_ptr(zeros_i32),
        _as_ptr(zeros_i64),
        _as_ptr(accepted_out),
        None,
        2,
        block_size=128,
        COPY_BLOCK_SIZE=16,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=False,
        PRECOMPUTED_NEW_COMPUTED=True,
        SKIP_TEMPORAL_STATE_COPY=skip_temporal,
        TEMPORAL_TILES=temporal_tiles,
    )
    assert torch.equal(pos_state, pos_ref)
    assert torch.equal(tmp_state, tmp_ref)
    assert torch.equal(accepted_out, torch.tensor([99, 1], dtype=torch.int32))
