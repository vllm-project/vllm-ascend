# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU dispatch and specialization checks for persistent QSA Triton kernels."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_ascend.ops.triton.linearnorm import qsa_rmsnorm_mrope as legacy_qsa_rmsnorm_mrope
from vllm_ascend.ops.triton.qwen4_exp import qsa, qsa_rmsnorm_mrope

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _RecordedKernel:
    def __init__(self) -> None:
        self.launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []
        self._grid: tuple[int, ...] = ()

    def __getitem__(self, grid: tuple[int, ...]) -> _RecordedKernel:
        self._grid = grid
        return self

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.launches.append((self._grid, args, kwargs))


class _NpuTensorView:
    """Thin tensor metadata proxy exposing device.type == 'npu' on CPU."""

    def __init__(self, tensor: torch.Tensor, device: object) -> None:
        self._tensor = tensor
        self.device = device
        self.shape = tensor.shape
        self.ndim = tensor.ndim
        self.dtype = tensor.dtype

    def stride(self, dim: int | None = None):
        return self._tensor.stride() if dim is None else self._tensor.stride(dim)

    def is_contiguous(self) -> bool:
        return self._tensor.is_contiguous()

    def storage_offset(self) -> int:
        return self._tensor.storage_offset()

    def as_strided(self, size, stride, storage_offset=None):
        if storage_offset is None:
            return _NpuTensorView(self._tensor.as_strided(size, stride), self.device)
        return _NpuTensorView(self._tensor.as_strided(size, stride, storage_offset), self.device)

    def view(self, *args, **kwargs):
        return _NpuTensorView(self._tensor.view(*args, **kwargs), self.device)

    def __getitem__(self, item):
        return _NpuTensorView(self._tensor[item], self.device)


def _ensure_triton_math_helpers(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    if not hasattr(module.triton, "next_power_of_2"):
        monkeypatch.setattr(module, "triton", SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))


def _extract_do_not_specialize(kernel: object, rel_path: str, kernel_name: str) -> set[str]:
    direct = getattr(kernel, "do_not_specialize", None)
    if direct is not None:
        return set(direct)
    tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == kernel_name)
    decorator = func.decorator_list[0]
    assert isinstance(decorator, ast.Call)
    controls = next(kw.value for kw in decorator.keywords if kw.arg == "do_not_specialize")
    return set(ast.literal_eval(controls))


def test_qsa_rmsnorm_mrope_persistent_dispatch_and_compile_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _RecordedKernel()
    _ensure_triton_math_helpers(monkeypatch, qsa_rmsnorm_mrope)
    monkeypatch.setattr(qsa_rmsnorm_mrope, "_qsa_rmsnorm_mrope_kernel", recorder)
    monkeypatch.setattr(qsa_rmsnorm_mrope, "get_vectorcore_num", lambda: 40)

    weight = torch.empty(128, dtype=torch.bfloat16)
    cache = torch.empty(257, 64, dtype=torch.bfloat16)
    constexpr_keys = ("NUM_HEADS", "HEAD_DIM", "ROPE_DIM", "HAS_MROPE", "BLOCK_DIM", "FLAT_HEADS", "GATHER_CACHE")

    # Empty input exits without launching.
    qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(
        torch.empty(0, 4, 128, dtype=torch.bfloat16),
        weight,
        cache,
        1e-6,
        [11, 11, 10],
        64,
        torch.zeros(3, 0, dtype=torch.int64),
    )
    assert recorder.launches == []

    # FLAT_HEADS=True shares one compile signature across token counts AND strided qk.split views.
    flat_cases = [
        (torch.empty(8, 4, 128, dtype=torch.bfloat16), (8,)),
        (torch.empty(1024, 5, 128, dtype=torch.bfloat16)[:, :4, :], (40,)),
    ]
    for tensor, expected_grid in flat_cases:
        out = qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(
            tensor, weight, cache, 1e-6, [11, 11, 10], 64, torch.zeros(3, tensor.shape[0], dtype=torch.int64)
        )
        assert out.shape == tensor.shape and out.is_contiguous()
        assert recorder.launches[-1][0] == expected_grid
        assert recorder.launches[-1][2]["FLAT_HEADS"] is True
    sigs = [{k: launch[2][k] for k in constexpr_keys} for launch in recorder.launches]
    assert sigs[0] == sigs[1]

    # Non-flat H=3 uses a fixed 1-head tile across the core_num boundary (no recompile at T == core_num).
    recorder.launches.clear()
    for num_tokens, expected_grid in ((8, (24,)), (40, (40,)), (64, (40,))):
        qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(
            torch.empty(num_tokens, 3, 128, dtype=torch.bfloat16),
            weight,
            cache,
            1e-6,
            [11, 11, 10],
            64,
            torch.zeros(3, num_tokens, dtype=torch.int64),
        )
        assert recorder.launches[-1][0] == expected_grid
        assert recorder.launches[-1][2]["FLAT_HEADS"] is False
    tile_sigs = [{k: launch[2][k] for k in constexpr_keys} for launch in recorder.launches]
    assert all(sig == tile_sigs[0] for sig in tile_sigs)


def test_compress_qsa_groups_persistent_dispatch_and_compile_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _RecordedKernel()
    _ensure_triton_math_helpers(monkeypatch, qsa)
    monkeypatch.setattr(qsa, "HAS_TRITON", True)
    monkeypatch.setattr(qsa, "_compress_qsa_groups_kernel", recorder)
    monkeypatch.setattr(qsa, "_get_vectorcore_num", lambda: 40)

    dev = SimpleNamespace(type="npu")
    state_cache = _NpuTensorView(torch.empty(2, 4, 1, 128, dtype=torch.bfloat16), dev)
    block_table = torch.zeros(2, 1, dtype=torch.int32)
    norm_weight = _NpuTensorView(torch.empty(128, dtype=torch.bfloat16), dev)
    rotary_cache = _NpuTensorView(torch.empty(257, 64, dtype=torch.bfloat16), dev)
    compressed_cache = _NpuTensorView(torch.empty(16, 128, 1, 128, dtype=torch.bfloat16), dev)
    constexpr_keys = (
        "COMPRESSOR_STATE_SIZE",
        "COMPRESS_RATIO",
        "HEAD_DIM",
        "BLOCK_D",
        "USE_SOURCE_ROW_MAP",
        "FUSE_NORM_STORE",
    )

    for rows, strided_raw, expected_grid in ((0, False, None), (8, False, (8,)), (1024, True, (40,))):
        raw_backing = (
            torch.empty(rows, 1, 160, dtype=torch.bfloat16)[:, :, :128]
            if strided_raw
            else torch.empty(rows, 1, 128, dtype=torch.bfloat16)
        )
        result = qsa.qsa_compress_groups_with_ratio(
            _NpuTensorView(raw_backing, dev),
            _NpuTensorView(torch.empty(rows, 1, 3, dtype=torch.int64), dev),
            state_cache,
            block_table,
            torch.zeros(rows, dtype=torch.int32),
            torch.tensor([0, rows, rows], dtype=torch.int32),
            torch.arange(rows, dtype=torch.int64),
            torch.full((rows,), -1, dtype=torch.int64),
            4,
            None,
            norm_weight=norm_weight,
            rotary_cache=rotary_cache,
            compressed_cache=compressed_cache,
        )
        assert result is None
        if expected_grid is None:
            assert recorder.launches == []
        else:
            assert recorder.launches[-1][0] == expected_grid
            assert "RAW_ROWS_CONTIGUOUS" not in recorder.launches[-1][2]

    sigs = [{k: launch[2][k] for k in constexpr_keys} for launch in recorder.launches]
    assert len(sigs) == 2 and sigs[0] == sigs[1]
    assert sigs[0]["USE_SOURCE_ROW_MAP"] is False

    # Optional source_row_map dispatch preserves persistent grid and passes source_rows dynamically.
    recorder.launches.clear()
    source_map = _NpuTensorView(torch.arange(8, dtype=torch.int64), dev)
    qsa.qsa_compress_groups_with_ratio(
        _NpuTensorView(torch.empty(16, 1, 128, dtype=torch.bfloat16), dev),
        _NpuTensorView(torch.empty(8, 1, 3, dtype=torch.int32), dev),
        state_cache,
        block_table,
        torch.zeros(8, dtype=torch.int32),
        torch.tensor([0, 8, 8], dtype=torch.int32),
        torch.arange(8, dtype=torch.int64),
        torch.full((8,), -1, dtype=torch.int64),
        4,
        None,
        source_row_map=source_map,
        norm_weight=norm_weight,
        rotary_cache=rotary_cache,
        compressed_cache=compressed_cache,
    )
    assert len(recorder.launches) == 1
    assert recorder.launches[0][0] == (8,)
    assert recorder.launches[0][2]["USE_SOURCE_ROW_MAP"] is True
    assert recorder.launches[0][2]["FUSE_C8_STORE"] is False

    # INT8 C8 fused store preserves persistent dispatch, scales view, and slot stride.
    recorder.launches.clear()
    c8_cache = _NpuTensorView(torch.empty(16, 128, 1, 132, dtype=torch.int8), dev)
    strided_slots = torch.full((16,), -1, dtype=torch.int64)[::2]
    qsa.qsa_compress_groups_with_ratio(
        _NpuTensorView(torch.empty(8, 1, 128, dtype=torch.bfloat16), dev),
        _NpuTensorView(torch.empty(8, 1, 3, dtype=torch.int64), dev),
        state_cache,
        block_table,
        torch.zeros(8, dtype=torch.int32),
        torch.tensor([0, 8, 8], dtype=torch.int32),
        torch.arange(8, dtype=torch.int64),
        strided_slots,
        4,
        None,
        norm_weight=norm_weight,
        rotary_cache=rotary_cache,
        compressed_cache=c8_cache,
    )
    assert len(recorder.launches) == 1
    assert recorder.launches[0][0] == (8,)
    assert recorder.launches[0][1][23] == 2  # compressed_slots.stride(0)
    assert recorder.launches[0][2]["FUSE_C8_STORE"] is True
    assert recorder.launches[0][2]["compressed_scales_ptr"] is not None
    assert recorder.launches[0][2]["compressed_scale_stride_block"] > 0


def test_qsa_kernels_do_not_specialize_counts_and_reexport_legacy_entry() -> None:
    mrope_unspec = _extract_do_not_specialize(
        qsa_rmsnorm_mrope._qsa_rmsnorm_mrope_kernel,
        "vllm_ascend/ops/triton/qwen4_exp/qsa_rmsnorm_mrope.py",
        "_qsa_rmsnorm_mrope_kernel",
    )
    assert {
        "num_tokens",
        "input_stride_token",
        "output_stride_token",
        "position_stride_axis",
        "cache_rows",
    } <= mrope_unspec
    assert "weight_stride" not in mrope_unspec

    compress_unspec = _extract_do_not_specialize(
        qsa._compress_qsa_groups_kernel,
        "vllm_ascend/ops/triton/qwen4_exp/qsa.py",
        "_compress_qsa_groups_kernel",
    )
    assert {
        "num_rows",
        "num_source_rows",
        "num_requests",
        "rotary_cache_rows",
        "compressed_num_slots",
        "stride_raw_row",
        "stride_raw_positions_dim",
        "stride_compressed_slots",
        "compressed_scale_stride_block",
        "compressed_scale_stride_token",
    } <= compress_unspec
    assert compress_unspec.isdisjoint({"stride_raw_dim", "COMPRESSED_STRIDE_DIM"})
    assert legacy_qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope is qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope

    # Both refactored kernels avoid INT64 tl.gather and match [1, D] axis=1 RMSNorm reduction.
    for rel_path, fn_name in (
        ("vllm_ascend/ops/triton/qwen4_exp/qsa.py", "_compress_qsa_groups_kernel"),
        ("vllm_ascend/ops/triton/qwen4_exp/qsa_rmsnorm_mrope.py", "_qsa_rmsnorm_mrope_kernel"),
        ("vllm_ascend/ops/triton/qwen4_exp/qsa_rmsnorm_mrope.py", "_load_qsa_rotary_pair"),
    ):
        tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        gather_calls = [
            n
            for n in ast.walk(func)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "gather"
        ]
        assert gather_calls == [], (rel_path, fn_name)
    assert not hasattr(qsa_rmsnorm_mrope, "_apply_qsa_norm_rope_1d")
    qsa_tree = ast.parse((_REPO_ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa.py").read_text(encoding="utf-8"))
    compress_fn = next(
        n for n in qsa_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_compress_qsa_groups_kernel"
    )
    sum_axes = [
        ast.literal_eval(kw.value)
        for n in ast.walk(compress_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sum"
        for kw in n.keywords
        if kw.arg == "axis"
    ]
    assert sum_axes == [1]
