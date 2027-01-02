# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import ast
import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vllm_ascend.ops.triton.mamba import gdn_prepare
from vllm_ascend.ops.triton.mamba.causal_conv1d import extract_last_width

_SRC = Path(gdn_prepare.__file__)
_NODE = next(
    n
    for n in ast.parse(_SRC.read_text(encoding="utf-8")).body
    if isinstance(n, ast.FunctionDef) and n.name == "_prepare_gdn_kernel"
)
_ARG_NAMES = [arg.arg for arg in _NODE.args.args]
_PTR_NAMES = _ARG_NAMES[: _ARG_NAMES.index("NUM_REQS")]


def _unwrap(val: Any) -> Any:
    return val[()] if isinstance(val, np.ndarray) and val.ndim == 0 else val


class _BoundedPtr:
    def __init__(self, name: str, data: np.ndarray, loads: list[int], offset: Any = 0) -> None:
        self.name, self.data, self.loads = name, data, loads
        self.offset = np.int64(offset) if isinstance(offset, int) else offset

    def __add__(self, delta: Any) -> "_BoundedPtr":
        return _BoundedPtr(self.name, self.data, self.loads, self.offset + delta)


class _BoundedTl:
    constexpr = Any

    @staticmethod
    def arange(start: int, end: int) -> np.ndarray:
        return np.arange(start, end, dtype=np.int64)

    @staticmethod
    def minimum(a: Any, b: Any) -> Any:
        return _unwrap(np.minimum(a, b))

    @staticmethod
    def maximum(a: Any, b: Any) -> Any:
        return _unwrap(np.maximum(a, b))

    @staticmethod
    def where(cond: Any, a: Any, b: Any) -> Any:
        return _unwrap(np.where(cond, a, b))

    def __init__(self) -> None:
        self.pid = np.int64(0)

    def program_id(self, axis: int) -> np.int64:
        assert axis == 0
        return self.pid

    @staticmethod
    def _checked(ptr: _BoundedPtr | None, mask: Any, op: str) -> tuple[np.ndarray, np.ndarray]:
        assert ptr is not None, f"Null pointer {op}"
        offs = np.asarray(ptr.offset, dtype=np.int64)
        act = np.ones(offs.shape, bool) if mask is None else np.broadcast_to(np.asarray(mask, bool), offs.shape)
        for pos in np.flatnonzero(act):
            idx = int(offs.flat[pos])
            if not 0 <= idx < ptr.data.size:
                raise IndexError(f"OOB {op} on {ptr.name}: index {idx} outside [0, {ptr.data.size})")
        return offs, act

    @classmethod
    def load(cls, ptr: _BoundedPtr | None, mask: Any = None, other: Any = 0) -> Any:
        offs, act = cls._checked(ptr, mask, "load")
        assert ptr is not None
        out = np.full(offs.shape, other, dtype=ptr.data.dtype)
        for pos in np.flatnonzero(act):
            idx = int(offs.flat[pos])
            ptr.loads.append(idx)
            out.flat[pos] = ptr.data[idx]
        return ptr.data.dtype.type(out[()]) if offs.ndim == 0 else out

    @classmethod
    def store(cls, ptr: _BoundedPtr | None, value: Any, mask: Any = None) -> None:
        offs, act = cls._checked(ptr, mask, "store")
        assert ptr is not None
        vals = np.broadcast_to(np.asarray(value), offs.shape)
        for pos in np.flatnonzero(act):
            ptr.data[int(offs.flat[pos])] = vals.flat[pos]


_TL = _BoundedTl()
_NS: dict[str, Any] = {"tl": _TL}
_STRIPPED = copy.deepcopy(_NODE)
_STRIPPED.decorator_list = []
exec(compile(ast.Module(body=[_STRIPPED], type_ignores=[]), str(_SRC), "exec"), _NS)
_KERNEL_FN = _NS["_prepare_gdn_kernel"]


class _BoundedLauncher:
    """Drop-in replacement for `gdn_prepare._prepare_gdn_kernel` invoked via `prepare_gdn()`."""

    def __init__(self) -> None:
        self.loads: dict[str, list[int]] = {}
        self.grid: tuple[int, ...] = ()

    def __getitem__(self, grid: tuple[int, ...]):
        self.grid = grid

        def run(*args: Any, **kwargs: Any) -> None:
            self.loads = {n: [] for n in _PTR_NAMES}
            ptrs = [
                None if t is None else _BoundedPtr(n, t.reshape(-1).numpy(), self.loads[n])
                for n, t in zip(_PTR_NAMES, args)
            ]
            for pid in range(grid[0]):
                _TL.pid = np.int64(pid)
                _KERNEL_FN(*ptrs, **kwargs)

        return run


def _eq(actual: torch.Tensor, expected: Any) -> None:
    exp = expected if isinstance(expected, torch.Tensor) else torch.tensor(expected, dtype=actual.dtype)
    torch.testing.assert_close(actual, exp, rtol=0, atol=0)


def _i32(vals: Any) -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int32)


def _alloc_outs(rows: int, s_rows: int, ns_rows: int, width: int, s_tok: int, ns_tok: int, tok_dtype):
    def buf(*shape, dtype=torch.int32):
        return torch.full(shape, -77, dtype=dtype)

    return {
        "spec_states": buf(s_rows, width),
        "non_spec_states": buf(ns_rows),
        "conv_indices": buf(s_rows),
        "masks": torch.ones((rows,), dtype=torch.bool),
        "spec_query": buf(s_rows + 1),
        "non_spec_query": buf(ns_rows + 1),
        "spec_lengths": buf(s_rows + 1),
        "non_spec_lengths": buf(ns_rows + 1),
        "accepted_out": buf(s_rows),
        "spec_tokens": buf(s_tok, dtype=tok_dtype),
        "non_spec_tokens": buf(ns_tok, dtype=tok_dtype),
    }


def test_prepare_gdn_kernel_is_structured_scf_and_does_not_specialize_counts():
    """Verify zero early-return nodes (pure SCF) and full dynamic count non-specialization."""
    assert not [n for n in ast.walk(_NODE) if isinstance(n, ast.Return)]
    jit_call = _NODE.decorator_list[0]
    assert isinstance(jit_call, ast.Call)
    dns = set(ast.literal_eval(next(kw.value for kw in jit_call.keywords if kw.arg == "do_not_specialize")))
    needed = {
        "NUM_REQS",
        "NUM_ROWS",
        "NUM_DECODES",
        "NUM_DECODE_TOKENS",
        "NUM_SPEC_DECODES",
        "SPEC_ROWS",
        "NUM_SPEC_TOKENS",
    }
    assert needed <= dns


@pytest.mark.parametrize(
    "layout_kind,spec_rows,spec_width,pad_block_id",
    [
        ("exact", 8, 4, 0),
        ("poisoned", 8, 4, 0),
        ("exact", 2, 4, 0),
        ("exact", 8, 3, 7),
    ],
)
def test_prepare_gdn_mixed_spec_guards_padding_and_fills_spec_tail(
    monkeypatch, layout_kind, spec_rows, spec_width, pad_block_id
):
    """MIXED_SPEC=True must skip OOB layout reads and fill spec tail [num_spec_decodes, spec_rows)."""
    launcher = _BoundedLauncher()
    monkeypatch.setattr(gdn_prepare, "_prepare_gdn_kernel", launcher)

    layout = [[0, 0], [-1, 0], [1, 3]]
    if layout_kind == "poisoned":
        layout += [[0, 999], [-1, 888], [1, 777], [0, 666], [-1, 555]]
    num_reqs, num_spec, num_spec_tok = 3, 2, 5
    rows = max(num_reqs, spec_rows, 1)
    outs = _alloc_outs(rows, spec_rows, 1, spec_width, num_spec_tok, 2, torch.int64)
    conv_out = torch.full((16,), 9.0, dtype=torch.float32)
    bt = _i32([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25], [30, 31, 32, 33, 34, 35]])
    cfg = dict(
        num_reqs=num_reqs,
        num_spec_decodes=num_spec,
        num_decodes=0,
        num_decode_tokens=0,
        has_prefill=False,
        spec_width=spec_width,
        mixed_spec=True,
        block_size=16,
        pad_block_id=pad_block_id,
    )
    gdn_prepare.prepare_gdn(
        bt,
        _i32([20, 32, 16]),
        _i32([0, 3, 5, 7]),
        _i32([2, 1, 3]),
        _i32(layout),
        *outs.values(),
        None,
        None,
        conv_out,
        **cfg,
    )

    assert launcher.grid == (rows + 1,) and all(i < 2 * num_reqs for i in launcher.loads["layout"])
    pad = spec_rows - num_spec
    _eq(outs["masks"], [True, False, True] + [False] * (rows - num_reqs))
    _eq(
        outs["spec_states"],
        [[11, 12, 13, 14][:spec_width], [30, 31, 32, 33][:spec_width]] + [[pad_block_id] * spec_width] * pad,
    )
    _eq(outs["conv_indices"], [11, 30] + [pad_block_id] * pad)
    _eq(outs["accepted_out"], [2, 3] + [1] * pad)
    _eq(outs["spec_query"], [0, 3, 5] + [num_spec_tok] * pad)
    _eq(outs["spec_lengths"], [0, 3, 2] + [0] * pad)
    _eq(outs["non_spec_states"], [21])
    _eq(outs["non_spec_query"], [0, 2])
    _eq(outs["non_spec_lengths"], [0, 2])
    _eq(outs["spec_tokens"], [0, 1, 2, 5, 6])
    _eq(outs["non_spec_tokens"], [3, 4])
    _eq(conv_out, [0.0] * 16)


def test_prepare_gdn_mixed_spec_zero_len_suffix_two_poisoned_replays(monkeypatch):
    """Builder-reachable zero-length non-spec suffix with capacity=8 across two poisoned replays."""
    launcher = _BoundedLauncher()
    monkeypatch.setattr(gdn_prepare, "_prepare_gdn_kernel", launcher)

    spec_rows, spec_width, pad_block_id = 8, 3, 9
    outs = _alloc_outs(spec_rows, spec_rows, 1, spec_width, 5, 0, torch.int32)
    bt = _i32([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])
    for _ in range(2):
        for k, buf in outs.items():
            buf.fill_(True if k == "masks" else -77)
        gdn_prepare.prepare_gdn(
            bt,
            _i32([16, 32, 16]),
            _i32([0, 3, 5, 5]),
            _i32([2, 1, 1]),
            _i32([[0, 0], [1, 3], [-1, 0]]),
            *outs.values(),
            None,
            None,
            None,
            num_reqs=3,
            num_spec_decodes=2,
            num_decodes=1,
            num_decode_tokens=0,
            has_prefill=False,
            spec_width=spec_width,
            mixed_spec=True,
            block_size=16,
            pad_block_id=pad_block_id,
        )
        _eq(outs["masks"], [True, True, False, False, False, False, False, False])
        _eq(outs["spec_states"], [[10, 11, 12], [21, 22, 23]] + [[pad_block_id] * spec_width] * 6)
        _eq(outs["conv_indices"], [10, 21] + [pad_block_id] * 6)
        _eq(outs["accepted_out"], [2, 1] + [1] * 6)
        _eq(outs["spec_query"], [0, 3, 5, 5, 5, 5, 5, 5, 5])
        _eq(outs["spec_lengths"], [0, 3, 2, 0, 0, 0, 0, 0, 0])
        _eq(outs["spec_tokens"], [0, 1, 2, 3, 4])
        _eq(outs["non_spec_states"], [30])
        _eq(outs["non_spec_query"], [0, 0])
        _eq(outs["non_spec_lengths"], [0, 0])


@pytest.mark.parametrize("has_spec,num_reqs", [(True, 2), (False, 2), (False, 0)])
def test_prepare_gdn_homogeneous_padding_preserves_aclgraph_contract(monkeypatch, has_spec, num_reqs):
    """MIXED_SPEC=False must keep populating all graph-padding rows for static ACLGraph replay."""
    monkeypatch.setattr(gdn_prepare, "_prepare_gdn_kernel", _BoundedLauncher())
    outs = _alloc_outs(5, 5 if has_spec else 0, 0 if has_spec else 5, 2, 4 if has_spec else 0, 0, torch.int32)
    q = [0] if not num_reqs else ([0, 2, 4] if has_spec else [0, 1, 2])
    cfg = dict(
        num_reqs=num_reqs,
        num_spec_decodes=num_reqs if has_spec else 0,
        num_decodes=0 if has_spec else num_reqs,
        num_decode_tokens=0 if has_spec else num_reqs,
        has_prefill=False,
        spec_width=2,
        mixed_spec=False,
        block_size=16,
        pad_block_id=0,
    )
    gdn_prepare.prepare_gdn(
        _i32([[10, 11, 12], [20, 21, 22]])[:num_reqs],
        _i32([16, 32])[:num_reqs],
        _i32(q),
        _i32([2, 1])[:num_reqs] if has_spec else None,
        None,
        *outs.values(),
        None,
        None,
        None,
        **cfg,
    )
    if has_spec:
        _eq(outs["masks"], [True, True, False, False, False])
        _eq(outs["spec_states"], [[10, 11], [21, 22], [0, 0], [0, 0], [0, 0]])
        _eq(outs["conv_indices"], [10, 21, 0, 0, 0])
        _eq(outs["accepted_out"], [2, 1, 1, 1, 1])
        _eq(outs["spec_query"], [0, 2, 4, 4, 4, 4])
        _eq(outs["spec_lengths"], [0, 2, 2, 0, 0, 0])
        _eq(outs["spec_tokens"], [0, 1, 2, 3])
    else:
        _eq(outs["non_spec_states"], [10, 21, 0, 0, 0] if num_reqs else [0] * 5)
        _eq(outs["non_spec_query"], [0, 1, 2, 2, 2, 2] if num_reqs else [0] * 6)
        _eq(outs["non_spec_lengths"], [0, 1, 1, 0, 0, 0] if num_reqs else [0] * 6)


def test_extract_last_width_short_chunks_and_cross_request_isolation():
    """Short chunks (seq_len < width) must zero-pad left without wrap-around or neighbor leakage."""
    tok = torch.arange(1, 16, dtype=torch.float32)
    actual = extract_last_width(torch.stack([tok, tok * 100.0], dim=0), _i32([0, 2, 7, 8, 11, 15]), 4)
    ch0 = torch.tensor(
        [
            [0.0, 0.0, 1.0, 2.0],
            [4.0, 5.0, 6.0, 7.0],
            [0.0, 0.0, 0.0, 8.0],
            [0.0, 9.0, 10.0, 11.0],
            [12.0, 13.0, 14.0, 15.0],
        ],
        dtype=torch.float32,
    )
    _eq(actual, torch.stack([ch0, ch0 * 100.0], dim=1))


def test_extract_last_width_offsets_empty_chunks_and_nan_isolation():
    """Cover leading [0,0) empty chunk, non-zero offset, empty x, single token, and NaN neighbors."""
    lead_x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
    _eq(
        extract_last_width(lead_x, _i32([0, 0, 2, 5]), 4), [[[0.0] * 4], [[0.0, 0.0, 1.0, 2.0]], [[0.0, 3.0, 4.0, 5.0]]]
    )
    x = torch.tensor([[91.0, 92.0, 93.0, 5.0, 6.0]], dtype=torch.float32)
    _eq(extract_last_width(x, _i32([3, 3, 5, 5]), 4), [[[0.0] * 4], [[0.0, 0.0, 5.0, 6.0]], [[0.0] * 4]])
    _eq(extract_last_width(torch.empty((3, 0), dtype=torch.float32), _i32([0, 0, 0]), 4), torch.zeros((2, 3, 4)))
    assert extract_last_width(x, _i32([0]), 4).shape == (0, 1, 4)
    assert extract_last_width(x, _i32([0, 5]), 0).shape == (1, 1, 0)
    _eq(extract_last_width(torch.tensor([[42.0]], dtype=torch.float32), _i32([0, 1]), 4), [[[0.0, 0.0, 0.0, 42.0]]])
    nan_x = torch.tensor([[float("nan"), float("inf"), 7.0]], dtype=torch.float32)
    nan_out = extract_last_width(nan_x, _i32([0, 2, 3]), 4)
    assert torch.isnan(nan_out[0, 0, 2]) and torch.isinf(nan_out[0, 0, 3])
    _eq(nan_out[0, 0, :2], [0.0, 0.0])
    _eq(nan_out[1], [[0.0, 0.0, 0.0, 7.0]])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_extract_last_width_transposed_low_precision_does_not_mutate_input(dtype):
    """Mirror gdn.py:777 transposed view (mixed_qkv_non_spec.transpose(0, 1)) in fp16/bf16."""
    packed = torch.arange(1, 13, dtype=dtype).reshape(6, 2)
    orig = packed.clone()
    x_t = packed.transpose(0, 1)
    assert not x_t.is_contiguous()
    actual = extract_last_width(x_t, _i32([0, 2, 6]), 4)
    assert actual.dtype == x_t.dtype and actual.device == x_t.device
    _eq(
        actual,
        [[[0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 2.0, 4.0]], [[5.0, 7.0, 9.0, 11.0], [6.0, 8.0, 10.0, 12.0]]],
    )
    _eq(packed, orig)
