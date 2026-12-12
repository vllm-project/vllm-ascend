# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU dispatch and specialization checks for persistent 1D-DMA QSA Triton kernels."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_ascend.ops.triton.linearnorm import qsa_rmsnorm_mrope
from vllm_ascend.ops.triton.qwen4_exp import qsa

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

    def __getitem__(self, item):
        return _NpuTensorView(self._tensor[item], self.device)


def _ensure_triton_math_helpers(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    triton_obj = module.triton
    if not hasattr(triton_obj, "next_power_of_2") or not hasattr(triton_obj, "cdiv"):
        monkeypatch.setattr(
            module,
            "triton",
            SimpleNamespace(
                next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
                cdiv=lambda n, d: (n + d - 1) // d,
            ),
        )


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


@pytest.mark.parametrize(
    (
        "num_tokens",
        "num_heads",
        "layout",
        "expected_grid",
        "expected_flat",
        "expected_block_t",
        "expected_split",
    ),
    [
        (0, 4, "contiguous", None, None, None, None),
        (1, 1, "contiguous", (1,), True, 8, False),
        (1024, 1, "contiguous", (40,), True, 8, False),
        (8, 4, "contiguous", (2,), True, 4, False),
        (1024, 4, "contiguous", (40,), True, 4, False),
        (1024, 8, "contiguous", (40,), True, 2, False),
        (1024, 16, "contiguous", (40,), True, 1, False),
        (1024, 4, "strided_tokens", (40,), True, 1, False),
        (8, 3, "contiguous", (24,), False, 1, True),
        (1024, 3, "contiguous", (40,), False, 1, False),
        (8, 4, "strided_heads", (32,), False, 1, True),
        (64, 4, "strided_heads", (40,), False, 1, False),
    ],
)
def test_qsa_rmsnorm_mrope_persistent_grid_block_t_and_split_heads(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    num_heads: int,
    layout: str,
    expected_grid: tuple[int, ...] | None,
    expected_flat: bool | None,
    expected_block_t: int | None,
    expected_split: bool | None,
) -> None:
    recorder = _RecordedKernel()
    _ensure_triton_math_helpers(monkeypatch, qsa_rmsnorm_mrope)
    monkeypatch.setattr(qsa_rmsnorm_mrope, "_qsa_rmsnorm_mrope_kernel", recorder)
    monkeypatch.setattr(qsa_rmsnorm_mrope, "get_vectorcore_num", lambda: 40)

    if layout == "strided_heads":
        tensor = torch.empty(num_tokens, num_heads * 2, 128, dtype=torch.bfloat16)[:, ::2, :]
    elif layout == "strided_tokens":
        tensor = torch.empty(num_tokens, num_heads + 1, 128, dtype=torch.bfloat16)[:, :num_heads, :]
    else:
        tensor = torch.empty(num_tokens, num_heads, 128, dtype=torch.bfloat16)
    weight = torch.empty(128, dtype=torch.bfloat16)
    cache = torch.empty(257, 64, dtype=torch.bfloat16)
    positions = torch.zeros(3, num_tokens, dtype=torch.int64)

    out = qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(tensor, weight, cache, 1e-6, [11, 11, 10], 64, positions)
    assert out.shape == tensor.shape
    assert out.is_contiguous()
    if expected_grid is None:
        assert recorder.launches == []
        return
    assert len(recorder.launches) == 1
    grid, args, kwargs = recorder.launches[0]
    assert grid == expected_grid
    assert args[11] == num_tokens
    assert kwargs["FLAT_HEADS"] is expected_flat
    assert kwargs["BLOCK_T"] == expected_block_t
    assert kwargs["SPLIT_HEADS"] is expected_split
    assert kwargs["GATHER_CACHE"] is True


def test_qsa_rmsnorm_mrope_compile_keys_stable_across_tokens_and_split_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _RecordedKernel()
    _ensure_triton_math_helpers(monkeypatch, qsa_rmsnorm_mrope)
    monkeypatch.setattr(qsa_rmsnorm_mrope, "_qsa_rmsnorm_mrope_kernel", recorder)
    monkeypatch.setattr(qsa_rmsnorm_mrope, "get_vectorcore_num", lambda: 40)

    weight = torch.empty(128, dtype=torch.bfloat16)
    cache = torch.empty(257, 64, dtype=torch.bfloat16)
    constexpr_keys = (
        "NUM_HEADS",
        "HEAD_DIM",
        "ROPE_DIM",
        "HAS_MROPE",
        "BLOCK_DIM",
        "BLOCK_T",
        "FLAT_HEADS",
        "SPLIT_HEADS",
        "GATHER_CACHE",
        "MROPE_SECTION_H",
        "MROPE_SECTION_W",
    )

    # H=1 and H=4 keep a single compile-time signature across decode and prefill token counts.
    for num_heads, expected_block_t in ((1, 8), (4, 4)):
        recorder.launches.clear()
        for num_tokens in (1, 7, 32, 129, 1024):
            tensor = torch.empty(num_tokens, num_heads, 128, dtype=torch.bfloat16)
            positions = torch.zeros(3, num_tokens, dtype=torch.int64)
            qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(tensor, weight, cache, 1e-6, [11, 11, 10], 64, positions)
        sigs = [{k: launch[2][k] for k in constexpr_keys} for launch in recorder.launches]
        assert all(sig == sigs[0] for sig in sigs)
        assert sigs[0]["BLOCK_T"] == expected_block_t
        assert sigs[0]["FLAT_HEADS"] is True

    # SPLIT_HEADS=True reuses one compile signature across all small-batch token counts (< core_num).
    recorder.launches.clear()
    for num_tokens in (1, 4, 8, 16, 39):
        tensor = torch.empty(num_tokens, 3, 128, dtype=torch.bfloat16)
        positions = torch.zeros(3, num_tokens, dtype=torch.int64)
        qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(tensor, weight, cache, 1e-6, [11, 11, 10], 64, positions)
    split_sigs = [{k: launch[2][k] for k in constexpr_keys} for launch in recorder.launches]
    assert all(sig == split_sigs[0] for sig in split_sigs)
    assert split_sigs[0]["SPLIT_HEADS"] is True
    assert split_sigs[0]["BLOCK_T"] == 1

    # Legacy gathered cos_sin with non-contiguous token stride safely falls back to BLOCK_T=1.
    recorder.launches.clear()
    strided_cs = torch.empty(3, 16, 80, dtype=torch.bfloat16)[:, :, :64]
    qsa_rmsnorm_mrope.triton_qsa_rmsnorm_mrope(
        torch.empty(16, 4, 128, dtype=torch.bfloat16), weight, strided_cs, 1e-6, [11, 11, 10], 64
    )
    assert recorder.launches[0][2]["BLOCK_T"] == 1
    assert recorder.launches[0][2]["FLAT_HEADS"] is True


@pytest.mark.parametrize(
    ("rows", "strided_raw", "expected_grid", "expected_burst"),
    [
        (0, False, None, None),
        (8, False, (8,), True),
        (1024, False, (40,), True),
        (1024, True, (40,), False),
    ],
)
def test_compress_qsa_groups_persistent_grid_and_burst_flag(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    strided_raw: bool,
    expected_grid: tuple[int, ...] | None,
    expected_burst: bool | None,
) -> None:
    recorder = _RecordedKernel()
    _ensure_triton_math_helpers(monkeypatch, qsa)
    monkeypatch.setattr(qsa, "HAS_TRITON", True)
    monkeypatch.setattr(qsa, "_compress_qsa_groups_kernel", recorder)
    monkeypatch.setattr(qsa, "_get_vectorcore_num", lambda: 40)

    dev = SimpleNamespace(type="npu")
    raw_backing = (
        torch.empty(rows, 1, 160, dtype=torch.bfloat16)[:, :, :128]
        if strided_raw
        else torch.empty(rows, 1, 128, dtype=torch.bfloat16)
    )
    raw_keys = _NpuTensorView(raw_backing, dev)
    raw_positions = _NpuTensorView(torch.empty(rows, 1, 3, dtype=torch.int64), dev)
    state_cache = _NpuTensorView(torch.empty(2, 4, 1, 128, dtype=torch.bfloat16), dev)
    block_table = torch.zeros(2, 1, dtype=torch.int32)
    token_to_req = torch.zeros(rows, dtype=torch.int32)
    query_start_loc = torch.tensor([0, rows, rows], dtype=torch.int32)
    logical_positions = torch.arange(rows, dtype=torch.int64)
    compressed_slots = torch.full((rows,), -1, dtype=torch.int64)
    norm_weight = _NpuTensorView(torch.empty(128, dtype=torch.bfloat16), dev)
    rotary_cache = _NpuTensorView(torch.empty(257, 64, dtype=torch.bfloat16), dev)
    compressed_cache = _NpuTensorView(torch.empty(16, 128, 1, 128, dtype=torch.bfloat16), dev)

    result = qsa.qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        4,
        None,
        norm_weight=norm_weight,
        rotary_cache=rotary_cache,
        compressed_cache=compressed_cache,
    )
    assert result is None
    if expected_grid is None:
        assert recorder.launches == []
        return
    assert len(recorder.launches) == 1
    grid, _, kwargs = recorder.launches[0]
    assert grid == expected_grid
    assert kwargs["FUSE_NORM_STORE"] is True
    assert kwargs["RAW_ROWS_CONTIGUOUS"] is expected_burst
    assert kwargs["rotary_cache_rows"] == 257
    assert kwargs["compressed_num_slots"] == 16 * 128


@pytest.mark.parametrize(
    ("kernel", "rel_path", "kernel_name", "required_unspecialized", "must_remain_specialized"),
    [
        (
            qsa_rmsnorm_mrope._qsa_rmsnorm_mrope_kernel,
            "vllm_ascend/ops/triton/linearnorm/qsa_rmsnorm_mrope.py",
            "_qsa_rmsnorm_mrope_kernel",
            {"num_tokens", "input_stride_token", "output_stride_token", "position_stride_axis", "cache_rows"},
            {"weight_stride"},
        ),
        (
            qsa._compress_qsa_groups_kernel,
            "vllm_ascend/ops/triton/qwen4_exp/qsa.py",
            "_compress_qsa_groups_kernel",
            {"num_rows", "num_requests", "rotary_cache_rows", "compressed_num_slots", "stride_raw_row"},
            {
                "stride_raw_dim",
                "stride_compressor_state_dim",
                "stride_pooled_dim",
                "stride_positions_dim",
                "COMPRESSED_STRIDE_DIM",
            },
        ),
    ],
)
def test_qsa_kernels_do_not_specialize_counts_but_keep_inner_unit_strides(
    kernel: object,
    rel_path: str,
    kernel_name: str,
    required_unspecialized: set[str],
    must_remain_specialized: set[str],
) -> None:
    unspecialized = _extract_do_not_specialize(kernel, rel_path, kernel_name)
    assert required_unspecialized <= unspecialized
    assert unspecialized.isdisjoint(must_remain_specialized)
