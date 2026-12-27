# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Step5 summary layout and wrapper arguments on CPU."""

import inspect
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.models.step5.summary_cache import INT8_SUMMARY_ROW_BYTES, bind_int8_summary_cache
from vllm_ascend.ops.triton.step5 import summary_update


def _padded_cache(page_rows=16):
    backing = torch.zeros((2, 1, page_rows, INT8_SUMMARY_ROW_BYTES), dtype=torch.uint8)[:, :, :16]
    cache = bind_int8_summary_cache(backing)
    return backing, cache.mean, cache.scale


@pytest.mark.parametrize("page_rows", [16, 19])
def test_interleaved_288_byte_cache(page_rows):
    _, mean, scale = _padded_cache(page_rows)
    result = summary_update._summary_quantization_layout(mean, scale)
    assert result[0] is scale
    assert result[1:] == (288, page_rows * 144, 144, True)
    assert summary_update.summary_layout(mean) == (page_rows * 288, 128)


def test_separate_padded_scale_plane():
    # Adjacent, non-overlapping planes may share one allocation.
    backing = torch.empty(2 * 16 * 288, dtype=torch.int8)
    mean = backing[:8192].view(2, 16, 256)
    scale = backing[8192:].view(torch.float16).view(2, 16, 16)[..., :1]
    result = summary_update._summary_quantization_layout(mean, scale)
    assert result[1:] == (256, 256, 16, True)


@pytest.mark.parametrize(
    "offset, row_bytes, page_bytes", [(0, 288, 4640), (224, 288, 4640), (256, 256, 4640), (256, 288, 4608)]
)
def test_scale_store_overlaps_int8_data(offset, row_bytes, page_bytes):
    # The first scale can fit even when a later row or page hits an INT8 vector.
    backing = torch.empty(2 * 4640, dtype=torch.int8)
    mean = backing.as_strided((2, 16, 256), (4640, 288, 1))
    scale = backing[offset:].view(torch.float16).as_strided((2, 16, 1), (page_bytes // 2, row_bytes // 2, 1))
    with pytest.raises(ValueError, match="overlap"):
        summary_update._summary_quantization_layout(mean, scale)


@pytest.mark.parametrize(
    "bad_layout", ["missing", "compact", "unaligned", "short_tail", "mean_row", "mean_page", "scale_page"]
)
def test_invalid_int8_scale_layout_rejected(bad_layout):
    _, mean, scale = _padded_cache()
    if bad_layout == "missing":
        scale = None
    elif bad_layout == "compact":
        scale = torch.empty((2, 16, 1), dtype=torch.float16)
    elif bad_layout == "unaligned":
        backing = torch.empty(2 * 16 * 16 + 1, dtype=torch.float16)
        scale = backing[1:].as_strided((2, 16, 1), (256, 16, 1))
    elif bad_layout == "short_tail":
        scale = torch.empty_strided((2, 16, 1), (256, 16, 1), dtype=torch.float16)
    elif bad_layout == "scale_page":
        scale = torch.empty(512, dtype=torch.float16).as_strided((2, 16, 1), (240, 16, 1))
    else:
        strides = (4096, 224, 1) if bad_layout == "mean_row" else (4064, 256, 1)
        mean = torch.empty_strided((2, 16, 256), strides, dtype=torch.int8)
    with pytest.raises(ValueError):
        summary_update._summary_quantization_layout(mean, scale)


def test_fp8_layout_without_scale_preserved():
    mean = torch.zeros((2, 19, 256), dtype=torch.uint8)[:, :16]
    result = summary_update._summary_quantization_layout(mean, None)
    assert result[0] is mean
    assert result[1:] == (256, 0, 0, False)
    assert summary_update.summary_layout(mean) == (19 * 256, 128)


@pytest.mark.parametrize("operation", ["decode", "verify", "prefill"])
def test_wrapper_passes_cache_views_and_all_strides(monkeypatch, operation):
    kernel_name = "_update_" + operation
    kernel = getattr(summary_update, kernel_name)
    # Triton exposes the original function as .fn. On CPU the JIT
    # decorator can also return the function itself.
    signature = inspect.signature(getattr(kernel, "fn", kernel))
    launch = MagicMock()
    monkeypatch.setattr(summary_update, kernel_name, launch)
    monkeypatch.setattr(summary_update, "_write_ring", MagicMock())
    _, mean, scale = _padded_cache()
    key = torch.zeros((2, 1, 256), dtype=torch.bfloat16)
    z = key.clone()
    slots = torch.tensor([7, 15], dtype=torch.int64)
    positions = slots.clone()
    bases = torch.tensor([0, 16], dtype=torch.int64)
    ring = torch.zeros((32, 512), dtype=torch.bfloat16)
    if operation == "decode":
        summary_update.update_decode(key[:, 0], z[:, 0], slots, positions, bases, mean, ring, 16, mean_scale=scale)
    elif operation == "verify":
        summary_update.update_verify(
            key,
            z,
            slots,
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([8, 16], dtype=torch.int32),
            bases,
            mean,
            ring,
            16,
            mean_scale=scale,
        )
    else:
        summary_update.update_prefill(
            key, z, torch.zeros((2, 10), dtype=torch.int64), positions, bases, slots, mean, ring, 16, mean_scale=scale
        )
    args, kwargs = launch.__getitem__.return_value.call_args
    bound = signature.bind(*args).arguments
    assert bound["mean_ptr"] is mean and bound["mean_scale_ptr"] is scale and bound["ring_ptr"] is ring
    # Each store must fill exactly the space between this scale and the next INT8 row.
    assert bound["SCALE_LANES"] * scale.element_size() == mean[0, 1].data_ptr() - scale.data_ptr()
    assert {
        name: bound[name]
        for name in (
            "MEAN_BLOCK_STRIDE",
            "BLOCK_TOKENS",
            "MEAN_REGION_STRIDE",
            "SCALE_BLOCK_STRIDE",
            "SCALE_REGION_STRIDE",
            "INT8_SUMMARY",
        )
    } == {
        "MEAN_BLOCK_STRIDE": 4608,
        "BLOCK_TOKENS": 128,
        "MEAN_REGION_STRIDE": 288,
        "SCALE_BLOCK_STRIDE": 2304,
        "SCALE_REGION_STRIDE": 144,
        "INT8_SUMMARY": True,
    }
    assert kwargs["enable_fp_fusion"] is False
