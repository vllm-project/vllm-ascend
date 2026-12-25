# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""UTs for the DeepSeek-V4 indexer C4 cache (``vllm_ascend/device/indexer_c4.py``).

Pins the two formats' geometry (72 vs 68 bytes/row, quant mode 6 vs 5), the
quantize calls behind them, and the ``PAD_SLOT_ID`` redirection in the scatter.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch_npu
from pytest import MonkeyPatch

from vllm_ascend.device import indexer_c4

BLOCKS = 4
BLOCK_SIZE = 8
HEAD_DIM = 128
VALUES_PER_ROW = HEAD_DIM // 2

_FP4_DTYPE = "fp4-packed-dtype"
_QUANT_UTILS = "vllm_ascend.quantization.utils"


def _paged(dtype: torch.dtype, width: int, blocks: int = BLOCKS) -> torch.Tensor:
    return torch.zeros(blocks, BLOCK_SIZE, 1, width, dtype=dtype)


def _rows(count: int) -> torch.Tensor:
    """Distinct, non-zero packed rows so a wrongly addressed write is visible."""
    rows = torch.arange(1, count + 1, dtype=torch.float32).reshape(count, 1, 1)
    return rows.expand(count, 1, VALUES_PER_ROW).contiguous().to(torch.uint8)


def test_hifloat4_geometry_and_quant_mode(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)

    assert indexer_c4.cache_format() == "hif4"
    assert indexer_c4.quant_mode() == 6
    assert indexer_c4.scale_dim(HEAD_DIM) == 2
    assert indexer_c4.scale_bytes(HEAD_DIM) == 8
    assert indexer_c4.row_bytes(HEAD_DIM) == 72
    assert indexer_c4.scale_dtype() == torch.float32


def test_mxfp4_geometry_and_quant_mode(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: False)

    assert indexer_c4.cache_format() == "mxfp4"
    assert indexer_c4.quant_mode() == 5
    assert indexer_c4.scale_dim(HEAD_DIM) == 4
    assert indexer_c4.scale_bytes(HEAD_DIM) == 4
    assert indexer_c4.row_bytes(HEAD_DIM) == 68
    assert indexer_c4.scale_dtype() == torch.float8_e8m0fnu


def test_scatter_lands_on_the_slot_block_and_offset(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    cache = _paged(torch.uint8, VALUES_PER_ROW)
    slots = torch.tensor([0, BLOCK_SIZE + 1, 3 * BLOCK_SIZE + 7])
    rows = _rows(slots.numel())

    indexer_c4.scatter_rows(cache, None, slots, rows, None)

    for slot, row in zip(slots.tolist(), rows.tolist()):
        block, offset = divmod(slot, BLOCK_SIZE)
        assert cache[block, offset, 0].tolist() == row[0]
    # Exactly the addressed rows moved, nothing else.
    written = (cache != 0).any(dim=-1).any(dim=-1)
    assert int(written.sum()) == slots.numel()


def test_pad_slots_do_not_wrap_into_the_last_block(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    cache = _paged(torch.uint8, VALUES_PER_ROW)
    slots = torch.tensor([BLOCK_SIZE + 2, indexer_c4.PAD_SLOT_ID, indexer_c4.PAD_SLOT_ID])
    rows = _rows(slots.numel())

    indexer_c4.scatter_rows(cache, None, slots, rows, None)

    # The one real token is written.
    assert cache[1, 2, 0].tolist() == rows[0, 0].tolist()
    # The padding rows must not have reached the last block's last row ...
    assert int(cache[BLOCKS - 1, BLOCK_SIZE - 1].sum()) == 0
    # ... nor any slot other than the one they were redirected onto.
    written = (cache != 0).any(dim=-1).any(dim=-1)
    assert int(written.sum()) == 1


def test_pad_slots_keep_the_first_row_value(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    cache = _paged(torch.uint8, VALUES_PER_ROW)
    slots = torch.tensor([0, indexer_c4.PAD_SLOT_ID])
    rows = _rows(slots.numel())

    indexer_c4.scatter_rows(cache, None, slots, rows, None)

    # Row 0 is written last, so the padding rows redirecting onto it cannot
    # clobber it with the value it held before the write.
    assert cache[0, 0, 0].tolist() == rows[0, 0].tolist()


def test_all_pad_slots_leave_the_cache_untouched(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    values = _paged(torch.uint8, VALUES_PER_ROW)
    values.fill_(0x5A)
    scales_per_row = indexer_c4.scale_dim(HEAD_DIM)
    scale_cache = _paged(torch.float32, scales_per_row)
    scale_cache.fill_(0.25)
    slots = torch.full((3,), indexer_c4.PAD_SLOT_ID, dtype=torch.int64)
    rows = _rows(slots.numel())
    scales = torch.full((slots.numel(), 1, scales_per_row), 0.5, dtype=torch.float32)
    expected_values = values.clone()
    expected_scales = scale_cache.clone()

    indexer_c4.scatter_rows(values, scale_cache, slots, rows, scales)

    # An all-PAD dummy batch must not redirect its dummy payload into a live
    # slot, in particular physical slot 0.
    assert torch.equal(values, expected_values)
    assert torch.equal(scale_cache, expected_scales)


def test_leading_pad_slots_redirect_to_the_first_valid_row(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    cache = _paged(torch.uint8, VALUES_PER_ROW)
    cache.fill_(0x5A)
    scales_per_row = indexer_c4.scale_dim(HEAD_DIM)
    scale_cache = _paged(torch.float32, scales_per_row)
    scale_cache.fill_(0.25)
    slots = torch.tensor([indexer_c4.PAD_SLOT_ID, BLOCK_SIZE + 2, indexer_c4.PAD_SLOT_ID])
    rows = _rows(slots.numel())
    scales = torch.full((slots.numel(), 1, scales_per_row), 0.5, dtype=torch.float32)

    indexer_c4.scatter_rows(cache, scale_cache, slots, rows, scales)

    # Only the real token is written; the leading padding row must not write
    # its dummy payload into slot 0.
    written = (cache != 0x5A).any(dim=-1).any(dim=-1)
    expected_written = torch.zeros((BLOCKS, BLOCK_SIZE), dtype=torch.bool)
    expected_written[1, 2] = True
    assert torch.equal(written, expected_written)
    assert cache[1, 2, 0].tolist() == rows[1, 0].tolist()
    assert torch.equal((scale_cache != 0.25).any(dim=-1).any(dim=-1), expected_written)
    assert scale_cache[1, 2, 0].tolist() == scales[1, 0].tolist()


def test_empty_slot_mapping_is_a_no_op(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    cache = _paged(torch.uint8, VALUES_PER_ROW)
    cache.fill_(0x5A)
    expected = cache.clone()
    slots = torch.empty(0, dtype=torch.int64)
    rows = torch.empty((0, 1, VALUES_PER_ROW), dtype=torch.uint8)

    indexer_c4.scatter_rows(cache, None, slots, rows, None)

    assert torch.equal(cache, expected)


def test_scatter_writes_the_hifloat4_scale_plane(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    scales_per_row = indexer_c4.scale_dim(HEAD_DIM)
    values = _paged(torch.uint8, VALUES_PER_ROW)
    scale_cache = _paged(torch.float32, scales_per_row)
    slots = torch.tensor([BLOCK_SIZE + 3, indexer_c4.PAD_SLOT_ID])
    rows = _rows(slots.numel())
    scales = torch.full((slots.numel(), 1, scales_per_row), 0.5, dtype=torch.float32)

    indexer_c4.scatter_rows(values, scale_cache, slots, rows, scales)

    assert torch.equal(scale_cache[1, 3, 0], scales[0, 0])
    assert int(scale_cache[BLOCKS - 1, BLOCK_SIZE - 1].sum()) == 0


def _fake_hif4_quant(calls: list[tuple[tuple[int, ...], int]]):
    """Stand-in for ``hif4_dynamic_quant``: records the call, packs HiFloat4 bytes."""

    def quant(x: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((tuple(x.shape), axis))
        return torch.zeros(x.shape[0], VALUES_PER_ROW, dtype=torch.uint8), torch.zeros(
            x.shape[0], HEAD_DIM // indexer_c4.HIF4_BLOCK, dtype=torch.float32
        )

    return quant


def _stub_hif4(monkeypatch: MonkeyPatch, quant) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    monkeypatch.setitem(sys.modules, _QUANT_UTILS, SimpleNamespace(hif4_dynamic_quant=quant))


def _stub_mx(monkeypatch: MonkeyPatch, quant=None) -> None:
    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: False)
    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", quant, raising=False)


def test_hifloat4_quantize_packs_values_and_block_scales(monkeypatch: MonkeyPatch) -> None:
    calls: list[tuple[tuple[int, ...], int]] = []
    _stub_hif4(monkeypatch, _fake_hif4_quant(calls))

    values, scales = indexer_c4.quantize(torch.randn(2, 3, HEAD_DIM))

    assert calls == [((6, HEAD_DIM), -1)]
    assert (values.dtype, values.shape) == (torch.uint8, (2, 3, VALUES_PER_ROW))
    assert (scales.dtype, scales.shape) == (torch.float32, (2, 3, 2))


def test_hifloat4_quantize_rejects_a_head_dim_off_the_block(monkeypatch: MonkeyPatch) -> None:
    quant = MagicMock()
    _stub_hif4(monkeypatch, quant)

    with pytest.raises(ValueError, match="is not a multiple of the HiFloat4 block"):
        indexer_c4.quantize(torch.randn(1, indexer_c4.HIF4_BLOCK + 32))

    quant.assert_not_called()


def test_mxfp4_quantize_packs_values_and_e8m0_pairs(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(indexer_c4, "fp4_dtype", lambda: _FP4_DTYPE)
    dst: list[object] = []

    def quant(x: torch.Tensor, dst_type=None) -> tuple[torch.Tensor, torch.Tensor]:
        dst.append(dst_type)
        values = torch.zeros(x.shape[0], VALUES_PER_ROW, dtype=torch.int8)
        return values, torch.zeros(x.shape[0], HEAD_DIM // indexer_c4.MX_BLOCK, dtype=torch.uint8)

    _stub_mx(monkeypatch, quant)

    values, scales = indexer_c4.quantize(torch.randn(2, HEAD_DIM))

    assert dst == [_FP4_DTYPE]
    assert (values.dtype, values.shape) == (torch.uint8, (2, VALUES_PER_ROW))
    assert (scales.dtype, scales.shape) == (torch.float8_e8m0fnu, (2, 2, 2))


def test_mxfp4_quantize_requires_the_fp4_dtype(monkeypatch: MonkeyPatch) -> None:
    _stub_mx(monkeypatch)
    monkeypatch.setattr(indexer_c4, "fp4_dtype", lambda: None)

    with pytest.raises(RuntimeError, match="float4_e2m1fn_x2 is unavailable"):
        indexer_c4.quantize(torch.randn(1, HEAD_DIM))


def test_mxfp4_quantize_rejects_a_head_dim_off_the_mx_block(monkeypatch: MonkeyPatch) -> None:
    _stub_mx(monkeypatch)
    monkeypatch.setattr(indexer_c4, "fp4_dtype", lambda: _FP4_DTYPE)

    with pytest.raises(ValueError, match="is not a multiple of the MX block"):
        indexer_c4.quantize(torch.randn(1, indexer_c4.MX_BLOCK + indexer_c4.MX_BLOCK // 2))


def test_fp4_dtype_reports_the_packed_npu_dtype(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(torch_npu, "float4_e2m1fn_x2", _FP4_DTYPE, raising=False)

    assert indexer_c4.fp4_dtype() is _FP4_DTYPE


def test_scale_views_pair_the_mx_bytes_and_pass_hifloat4_through(monkeypatch: MonkeyPatch) -> None:
    pairs = torch.arange(8, dtype=torch.uint8).reshape(2, 1, 2, 2)
    _stub_mx(monkeypatch)

    assert torch.equal(indexer_c4.scale_view_for_op(indexer_c4.scale_view_for_cache(pairs)), pairs)

    monkeypatch.setattr(indexer_c4, "hif4_enabled", lambda vllm_config=None: True)
    scales = torch.zeros(2, 1, 2, dtype=torch.float32)
    assert indexer_c4.scale_view_for_cache(scales) is scales
    assert indexer_c4.scale_view_for_op(scales) is scales


@pytest.mark.parametrize(
    ("indexer_kv_dtype", "expected_hif4", "expected_format"),
    [
        ("hif4", True, "hif4"),
        ("mxfp4", False, "mxfp4"),
        ("fp8", False, "mxfp4"),
        (None, False, "mxfp4"),
    ],
)
def test_c4_format_reads_the_indexer_kv_dtype(
    indexer_kv_dtype: str | None,
    expected_hif4: bool,
    expected_format: str,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(indexer_c4, "_current_indexer_kv_dtype", lambda: indexer_kv_dtype)

    assert indexer_c4.hif4_enabled() is expected_hif4
    assert indexer_c4.cache_format() == expected_format


@pytest.mark.parametrize(
    ("indexer_kv_dtype", "expected"),
    [("hif4", True), ("mxfp4", True), ("fp8", False), ("auto", False), (None, False)],
)
def test_enabled_reads_the_indexer_kv_dtype_from_the_config(
    indexer_kv_dtype: str | None, expected: bool, monkeypatch: MonkeyPatch
) -> None:
    _stub_mx(monkeypatch)
    vllm_config = SimpleNamespace(attention_config=SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype))

    assert indexer_c4.enabled(vllm_config) is expected
