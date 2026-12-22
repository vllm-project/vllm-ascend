# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact native K/V and K-scale parity for QSA HiSparse INT8 and MXFP8 C8 Decode."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.cache_ops import gather_resident_rows
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.hisparse_c8 import _DECODE_QUERY_CHUNK, _resolved_qsa_c8_layout, _unpack_c8_pages
from vllm_ascend.ops.triton.qwen4_exp.qsa_int8_c8_gather import (
    try_gather_qsa_c8_pages,
    try_prepare_qsa_c8_decode_layout,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available()
    or get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="requires QSA C8 on an Ascend A2, A3 or A5 NPU",
)


@pytest.mark.parametrize("queries,selected_width,carrier_dtype", [(1, 11, torch.uint8), (3, 2051, torch.bfloat16)])
def test_gather_c8_pages_matches_packed_gather(queries, selected_width, carrier_dtype):
    fmt = QSAKVCacheFormat.MXFP8_C8 if get_ascend_device_type() == AscendDeviceType.A5 else QSAKVCacheFormat.INT8_C8
    head_dim = 256
    page_size = GBSA_PAGE_SIZE
    row_bytes = qsa_c8_row_width(fmt, 1, head_dim)
    src_pages = 19
    pages_per_query = (selected_width + page_size - 1) // page_size
    padded_width = pages_per_query * page_size
    # Stride over a neighbor's page and start at a nonzero slab offset.
    rng = torch.Generator().manual_seed(41)
    backing = torch.randint(256, (2 * src_pages, page_size, row_bytes), dtype=torch.uint8, generator=rng)
    scale_bits = backing.view(torch.int32)[1::2, :, 2 * head_dim // 4]
    scale_bits[0, :4] = torch.tensor([-(1 << 31), 0x7FC00021, 0x7F800000, 0x3F800000], dtype=torch.int32)
    packed = backing.to("npu")[1::2].view(carrier_dtype)

    lanes = torch.arange(queries * selected_width, dtype=torch.int32).reshape(queries, selected_width)
    selected = (lanes * 19) % (src_pages * page_size)
    selected[:, :9] = torch.tensor([0, 1, 2, 3, -1, page_size - 1, page_size, 0, src_pages * page_size - 1])
    selected[:, -1] = -1
    if queries > 1:
        selected[-1].fill_(-1)
    padded_ids = torch.full((queries, padded_width), -1, dtype=torch.int32, device="npu")
    padded_ids[:, :selected_width].copy_(selected)
    # The fused operator receives the compact width and uses the actual input stride.
    compact_ids = padded_ids[:, :selected_width]
    result = try_gather_qsa_c8_pages(packed, compact_ids, pages_per_query, head_dim, fmt)
    assert result is not None

    staging = packed.new_empty((queries * pages_per_query, page_size, packed.shape[-1]))
    gather_resident_rows(packed, staging, padded_ids.flatten())
    expected = _unpack_c8_pages(fmt, staging, 1, head_dim)

    for actual, reference in zip(result, expected):
        assert actual.dtype == reference.dtype and actual.shape == reference.shape
        assert actual.is_contiguous()
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), reference.view(torch.uint8).cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("queries", [18, 32, 33, 56, 64, 65, 77])
def test_prepare_c8_layout_preserves_complete_groups_and_tail(queries):
    page_size = GBSA_PAGE_SIZE
    page_stride = 3133  # A3: 1,704,352 bytes per physical page stride / 544 bytes per row.
    pages = 19
    width = 2051
    rng = torch.Generator().manual_seed(97)
    # The 3 code paths exercise valid prefixes, interior group holes, and
    # empty rows on each side of every production chunk boundary.
    virtual = torch.randint(pages * page_size, (queries, width), generator=rng, dtype=torch.int32)
    original = virtual // page_size * page_stride + virtual % page_size
    original[0::5, 8:12] = original[0::5, 0:4]  # Duplicate an entire valid group.
    original[1::5, 1] = -1
    original[1::5, 31] = page_stride + page_size  # In-page gap.
    original[1::5, 1028] = pages * page_stride  # Beyond the final physical page.
    original[1::5, -2] = -1
    original[2::5, 508:-3] = -2  # Complete valid prefix and two residual rows.
    original[2::5, -3] = -1
    original[3::5, :-2] = -1  # Tail only.
    original[4::5].fill_(-1)

    backing = torch.empty((queries, width + 13), dtype=torch.int32, device="npu")
    physical = backing[:, 3 : 3 + width]
    lengths = torch.empty(queries, dtype=torch.int32, device="npu")
    for step in range(8):
        # Repeating the launch with different holes catches bugs that a
        # one-shot scan comparison can miss on older Triton-Ascend versions.
        reference = original.roll(step, dims=0)
        physical.copy_(reference)
        for start in range(0, queries, _DECODE_QUERY_CHUNK):
            chunk = slice(start, start + _DECODE_QUERY_CHUNK)
            result = try_prepare_qsa_c8_decode_layout(physical[chunk], lengths[chunk], pages, page_size, page_stride)
            assert result is not None
            got_rows, got_compact, got_table, requests, positions, bounds = result
            rows, compact, expected_lengths, table = _resolved_qsa_c8_layout(
                reference[chunk], pages, page_size, page_stride
            )
            count = rows.shape[0]
            for actual, expected in (
                (got_rows, rows),
                (got_compact, compact),
                (got_table, table),
                (lengths[chunk], expected_lengths),
                (requests, torch.arange(count, dtype=torch.int32)),
                (positions, expected_lengths - 1),
                (bounds, torch.arange(count + 1, dtype=torch.int64)),
            ):
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="MXFP8 requires A5")
@pytest.mark.parametrize("graph,carrier", [(False, torch.uint8), (True, torch.bfloat16)])
def test_a5_mxfp8_decode_kernels(graph, carrier):
    page, cols, height, pages, width = 128, 2051, 4, 19, 544
    native_pages = (cols + page - 1) // page
    generator = torch.Generator().manual_seed(25586)
    # A neighboring slab separates the logical pages. Byte codes include NaN
    # and every scale bit pattern; compare the bytes without evaluating floats.
    backing = torch.randint(256, (2 * pages, page, width), dtype=torch.uint8, generator=generator)
    host = backing[1::2].reshape(pages * page, width)
    packed = backing.to("npu")[1::2].view(carrier)
    stride = packed.stride(0) // packed.stride(1)
    physical = torch.full((height, cols + 9), -1, dtype=torch.int32, device="npu")[:, 3 : 3 + cols]
    lengths = torch.empty(height, dtype=torch.int32, device="npu")

    def forward():
        layout = try_prepare_qsa_c8_decode_layout(physical, lengths, pages, page, stride)
        assert layout is not None
        outputs = try_gather_qsa_c8_pages(packed, layout[0], native_pages, 256, QSAKVCacheFormat.MXFP8_C8)
        assert outputs is not None
        return layout, outputs

    if graph:
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            forward()
        torch.npu.synchronize()
        recorded = torch.npu.NPUGraph()
        with torch.npu.graph(recorded, stream=stream):
            result = forward()

    ids = torch.randint(pages * page, (height, cols), dtype=torch.int32, generator=generator)
    ids = (ids // page) * stride + ids % page
    ids[0, :-3:13] = -1  # Drop whole four-token groups containing an invalid lane.
    ids[0, -3:] = torch.tensor([1, -1, 3])
    ids[1, 6] = page  # Invalid physical offset inside a slab gap.
    ids[1, 7] = pages * stride
    ids[2, :-2] = -1
    ids[3].fill_(-1)
    for reference in (ids, ids.roll(1, 0)):
        physical.copy_(reference)
        if graph:
            recorded.replay()
        else:
            result = forward()
        torch.npu.synchronize()
        (actual_rows, actual_compact, actual_table, actual_reqs, actual_pos, actual_bounds), planes = result
        rows, compact, counts, table = _resolved_qsa_c8_layout(reference, pages, page, stride)
        for actual, expected in (
            (actual_rows, rows),
            (actual_compact, compact),
            (actual_table, table),
            (lengths, counts),
            (actual_reqs, torch.arange(height, dtype=torch.int32)),
            (actual_pos, counts - 1),
            (actual_bounds, torch.arange(height + 1, dtype=torch.int64)),
        ):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        padded = torch.zeros((height, native_pages * page), dtype=torch.long)
        padded[:, :cols].copy_(rows.clamp_min(0))
        selected = host.index_select(0, padded.flatten()).view(-1, page, width)
        for index, (actual, expected) in enumerate(
            zip(planes, (selected[..., :256], selected[..., 256:512], selected[..., 512:520]))
        ):
            shape = (height * native_pages, page, 1, 256) if index < 2 else (height * native_pages, page, 1, 4, 2)
            dtype = torch.float8_e4m3fn if index < 2 else torch.float8_e8m0fnu
            assert actual.shape == shape and actual.dtype == dtype and actual.is_contiguous()
            torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected.reshape(shape), rtol=0, atol=0)
