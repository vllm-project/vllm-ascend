# SPDX-License-Identifier: Apache-2.0
"""Unit tests for heterogeneous page mapping."""

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.page_mapping import (
    PageGeometry,
    align_page_ids,
    iter_block_token_spans,
    span_addrs,
    span_batches,
    state_transfer_span,
)


def test_iter_block_token_spans_head_aligns_different_page_sizes():
    spans = list(iter_block_token_spans([7, 8], [3], remote_block_size=4, local_block_size=8))
    assert spans == [(7, 0, 3, 0, 4), (8, 0, 3, 4, 4)]


def test_iter_block_token_spans_rejects_non_positive_sizes():
    with pytest.raises(ValueError):
        list(iter_block_token_spans([0], [0], remote_block_size=0, local_block_size=4))


def test_span_batches_respects_capacity():
    spans = [(0, 0, 0, 0, 4), (1, 0, 0, 4, 4), (2, 0, 1, 0, 2)]
    assert list(span_batches(spans, 8)) == [[spans[0], spans[1]], [spans[2]]]


def test_span_batches_rejects_oversized_span():
    with pytest.raises(ValueError):
        list(span_batches([(0, 0, 0, 0, 9)], 8))


def test_align_page_ids_keeps_both_sides_when_prefixes_match():
    assert align_page_ids([5, 6], [1, 2], [5, 6], 8, 8, 16, 8, 8) == ([5, 6], [1, 2])


def test_align_page_ids_trims_the_side_with_extra_pages():
    assert align_page_ids([5, 6], [1, 2], [4, 5, 6], 8, 8, 16, 8, 8) == ([5, 6], [2])


def test_align_page_ids_requires_source_pages():
    with pytest.raises(ValueError):
        align_page_ids([1], [], [1], 8, 8, 8, 8, 8)


def test_align_page_ids_rejects_out_of_bounds_pages():
    with pytest.raises(ValueError):
        align_page_ids([9], [1], [9], 8, 8, 8, 8, 8)


def test_align_page_ids_rejects_unaligned_prefix():
    with pytest.raises(ValueError):
        align_page_ids([5, 6], [1, 2], [4, 5, 6], 8, 12, 16, 8, 8)


def test_span_addrs_returns_row_addresses():
    local = PageGeometry(base_addr=1000, page_stride=64, rows=4, row_bytes=16, num_pages=8)
    remote = PageGeometry(base_addr=5000, page_stride=32, rows=4, row_bytes=16, num_pages=8)
    assert span_addrs(local, remote, (2, 1, 3, 2, 2)) == (1224, 5080, 32)


def test_span_addrs_rejects_row_width_mismatch():
    local = PageGeometry(base_addr=1000, page_stride=64, rows=4, row_bytes=16, num_pages=8)
    remote = PageGeometry(base_addr=5000, page_stride=64, rows=4, row_bytes=8, num_pages=8)
    with pytest.raises(RuntimeError):
        span_addrs(local, remote, (0, 0, 0, 0, 1))


@pytest.mark.parametrize("span", [(8, 0, 0, 0, 1), (0, 4, 0, 0, 1), (0, 0, 0, 0, 5)])
def test_span_addrs_rejects_out_of_bounds_spans(span):
    local = PageGeometry(base_addr=1000, page_stride=64, rows=4, row_bytes=16, num_pages=8)
    remote = PageGeometry(base_addr=5000, page_stride=64, rows=4, row_bytes=16, num_pages=8)
    with pytest.raises(RuntimeError):
        span_addrs(local, remote, span)


def test_state_transfer_span_copies_fp32_rows():
    local = PageGeometry(base_addr=1000, page_stride=128, rows=2, row_bytes=32, num_pages=4)
    remote = PageGeometry(base_addr=5000, page_stride=128, rows=2, row_bytes=32, num_pages=4)
    cache = torch.zeros(4, 2, 8, dtype=torch.float32)
    assert state_transfer_span(cache, local, remote, (1, 0, 2, 1, 1)) == (1000 + 2 * 128 + 32, 5000 + 128, 32)


def test_state_transfer_span_rejects_non_fp32_cache():
    local = PageGeometry(base_addr=1000, page_stride=128, rows=2, row_bytes=32, num_pages=4)
    remote = PageGeometry(base_addr=5000, page_stride=128, rows=2, row_bytes=32, num_pages=4)
    with pytest.raises(RuntimeError):
        state_transfer_span(torch.zeros(4, 2, 8, dtype=torch.bfloat16), local, remote, (0, 0, 0, 0, 1))


def test_state_transfer_span_rejects_non_contiguous_rows():
    local = PageGeometry(base_addr=1000, page_stride=256, rows=2, row_bytes=32, num_pages=4)
    remote = PageGeometry(base_addr=5000, page_stride=256, rows=2, row_bytes=32, num_pages=4)
    cache = torch.zeros(4, 4, 8, dtype=torch.float32)[:, ::2]
    with pytest.raises(RuntimeError):
        state_transfer_span(cache, local, remote, (0, 0, 0, 0, 1))
