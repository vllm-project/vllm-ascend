"""Stride gate for the MXFP4 indexer cache writers (CPU-only validation).

The kernels address a row as ``base + lane offset`` and step through the strides
they are given, so a correctly shaped view with a non-unit innermost stride, or
with overlapping rows/pages, must be rejected before any launch.
"""

import pytest
import torch

from vllm_ascend.ops.triton import quantize_mxfp4_indexer as kernels
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import (
    write_mxfp4_indexer_cache,
    write_mxfp4_indexer_cache_linear,
)

WIDTH = 128
PACKED = WIDTH // 2
GROUPS = WIDTH // 32
ROWS = 32
PAGE_BYTES = ROWS * (PACKED + GROUPS)


def _plane(width: int, *, pages=2, rows=ROWS, page_stride=PAGE_BYTES, row_stride=None, channel_stride=1):
    row_stride = width if row_stride is None else row_stride
    elements = (pages - 1) * page_stride + (rows - 1) * row_stride + (width - 1) * channel_stride + 1
    backing = torch.zeros(elements, dtype=torch.uint8)
    return backing.as_strided(
        (pages, rows, 1, width),
        (page_stride, row_stride, width, channel_stride),
        0,
    )


def _good_planes():
    return _plane(PACKED), _plane(GROUPS, row_stride=GROUPS)


def _tokens(count=4):
    return torch.zeros((count, WIDTH), dtype=torch.bfloat16), torch.arange(count, dtype=torch.int32)


@pytest.fixture()
def stub_kernels(monkeypatch):
    linear = type("Stub", (), {"__getitem__": lambda self, grid: lambda *a, **k: None})()
    slots = type("Stub", (), {"__getitem__": lambda self, grid: lambda *a, **k: None})()
    monkeypatch.setattr(kernels, "_write_mxfp4_indexer_cache_linear_kernel", linear)
    monkeypatch.setattr(kernels, "_write_mxfp4_indexer_cache_kernel", slots)
    return linear, slots


def test_accepts_unit_stride_planes(stub_kernels):
    x, slots = _tokens()
    data, scale = _good_planes()
    write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)
    two_d = torch.stack((slots // ROWS, slots % ROWS), dim=1)
    write_mxfp4_indexer_cache(x, two_d, data, scale)


@pytest.mark.parametrize("bad", ["data", "scale"])
def test_rejects_non_unit_channel_stride(stub_kernels, bad):
    x, slots = _tokens()
    data, scale = _good_planes()
    if bad == "data":
        data = _plane(PACKED, channel_stride=2)
    else:
        scale = _plane(GROUPS, row_stride=GROUPS, channel_stride=2)
    with pytest.raises(ValueError, match="unit-stride on its innermost axis"):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)
    two_d = torch.stack((slots // ROWS, slots % ROWS), dim=1)
    with pytest.raises(ValueError, match="unit-stride on its innermost axis"):
        write_mxfp4_indexer_cache(x, two_d, data, scale)


def test_rejects_overlapping_rows(stub_kernels):
    x, slots = _tokens()
    data = _plane(PACKED, row_stride=PACKED // 2)
    _, scale = _good_planes()
    with pytest.raises(ValueError, match="row stride"):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)


def test_rejects_page_stride_that_does_not_cover_its_rows(stub_kernels):
    x, slots = _tokens()
    data = _plane(PACKED, page_stride=PACKED)
    _, scale = _good_planes()
    with pytest.raises(ValueError, match="page stride"):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)


def test_rejects_non_uint8_planes(stub_kernels):
    x, slots = _tokens()
    data, scale = _good_planes()
    with pytest.raises(ValueError, match="must be uint8"):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data.to(torch.int8), scale_cache=scale)


def test_rejects_unaligned_page_geometry(stub_kernels):
    x, slots = _tokens()
    data, _ = _good_planes()
    scale = _plane(GROUPS, pages=3, row_stride=GROUPS)
    with pytest.raises(ValueError, match="share one page geometry"):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)
