# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import dspark_swa_indices as ops


def _patch_triton(monkeypatch):
    kernel = MagicMock()
    monkeypatch.setattr(ops, "_build_dspark_swa_indices_kernel", kernel)
    monkeypatch.setattr(
        ops,
        "triton",
        SimpleNamespace(
            next_power_of_2=lambda n: 1 << (max(n, 1) - 1).bit_length(),
            cdiv=lambda a, b: (a + b - 1) // b,
        ),
    )
    return kernel


def test_reuses_preallocated_output_buffers_without_allocating(monkeypatch):
    kernel = _patch_triton(monkeypatch)
    query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
    seq_lens = torch.tensor([16, 20], dtype=torch.int32)
    indices_buf = torch.empty((16, 1, 128), dtype=torch.int32)
    lengths_buf = torch.empty((16, 1), dtype=torch.int32)
    indices_view = indices_buf[:6]
    lengths_view = lengths_buf[:6]

    empty_spy = MagicMock(wraps=torch.empty)
    monkeypatch.setattr(ops.torch, "empty", empty_spy)

    indices, lengths = ops.build_dspark_swa_indices_triton(
        query_start_loc,
        seq_lens,
        num_tokens=6,
        index_width=128,
        window_size=64,
        indices_output=indices_view,
        lengths_output=lengths_view,
    )

    assert indices is indices_view
    assert lengths is lengths_view
    assert indices.data_ptr() == indices_buf.data_ptr()
    assert lengths.data_ptr() == lengths_buf.data_ptr()
    empty_spy.assert_not_called()
    kernel.__getitem__.assert_called_once_with((6, 1))
    kernel.__getitem__.return_value.assert_called_once_with(
        query_start_loc,
        seq_lens,
        indices_view,
        lengths_view,
        2,
        128,
        WINDOW_SIZE=64,
        BLOCK_REQS=2,
        BLOCK_COLS=128,
    )


@pytest.mark.parametrize(("provide_indices", "provide_lengths"), [(False, False), (True, False), (False, True)])
def test_allocates_only_omitted_output_buffers(monkeypatch, provide_indices, provide_lengths):
    kernel = _patch_triton(monkeypatch)
    query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
    seq_lens = torch.tensor([12], dtype=torch.int32)
    indices_in = torch.empty((4, 1, 128), dtype=torch.int32) if provide_indices else None
    lengths_in = torch.empty((4, 1), dtype=torch.int32) if provide_lengths else None

    indices, lengths = ops.build_dspark_swa_indices_triton(
        query_start_loc,
        seq_lens,
        num_tokens=4,
        index_width=128,
        window_size=64,
        indices_output=indices_in,
        lengths_output=lengths_in,
    )

    assert indices.shape == (4, 1, 128) and indices.dtype == torch.int32
    assert lengths.shape == (4, 1) and lengths.dtype == torch.int32
    if provide_indices:
        assert indices is indices_in
    if provide_lengths:
        assert lengths is lengths_in
    kernel.__getitem__.assert_called_once_with((4, 1))
    launch_args = kernel.__getitem__.return_value.call_args.args
    assert launch_args[2] is indices
    assert launch_args[3] is lengths


@pytest.mark.parametrize("reuse_buffers", [False, True])
def test_zero_tokens_skips_kernel_launch(monkeypatch, reuse_buffers):
    kernel = _patch_triton(monkeypatch)
    query_start_loc = torch.tensor([0], dtype=torch.int32)
    seq_lens = torch.empty((0,), dtype=torch.int32)
    indices_in = torch.empty((8, 1, 128), dtype=torch.int32)[:0] if reuse_buffers else None
    lengths_in = torch.empty((8, 1), dtype=torch.int32)[:0] if reuse_buffers else None
    empty_spy = MagicMock(wraps=torch.empty)
    monkeypatch.setattr(ops.torch, "empty", empty_spy)

    indices, lengths = ops.build_dspark_swa_indices_triton(
        query_start_loc,
        seq_lens,
        num_tokens=0,
        index_width=128,
        window_size=64,
        indices_output=indices_in,
        lengths_output=lengths_in,
    )

    assert indices.shape == (0, 1, 128) and indices.dtype == torch.int32
    assert lengths.shape == (0, 1) and lengths.dtype == torch.int32
    if reuse_buffers:
        assert indices is indices_in
        assert lengths is lengths_in
        empty_spy.assert_not_called()
    kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize(
    ("num_tokens", "index_width", "window_size", "make_outputs", "match"),
    [
        (-1, 128, 64, lambda: (None, None), "num_tokens"),
        (4, 0, 64, lambda: (None, None), "index_width"),
        (4, 128, -1, lambda: (None, None), "window_size"),
        (4, 128, 64, lambda: (torch.empty((4, 1, 64), dtype=torch.int32), None), "indices_output"),
        (4, 128, 64, lambda: (torch.empty((3, 1, 128), dtype=torch.int32), None), "indices_output"),
        (4, 128, 64, lambda: (torch.empty((4, 1, 128), dtype=torch.int64), None), "indices_output"),
        (4, 128, 64, lambda: (torch.empty((4, 1, 128), dtype=torch.int32, device="meta"), None), "indices_output"),
        (4, 128, 64, lambda: (torch.empty((4, 1, 256), dtype=torch.int32)[:, :, ::2], None), "indices_output"),
        (0, 128, 64, lambda: (torch.empty((0, 1, 64), dtype=torch.int32), None), "indices_output"),
        (4, 128, 64, lambda: (None, torch.empty((4,), dtype=torch.int32)), "lengths_output"),
        (4, 128, 64, lambda: (None, torch.empty((3, 1), dtype=torch.int32)), "lengths_output"),
        (4, 128, 64, lambda: (None, torch.empty((4, 1), dtype=torch.int64)), "lengths_output"),
        (4, 128, 64, lambda: (None, torch.empty((4, 1), dtype=torch.int32, device="meta")), "lengths_output"),
        (4, 128, 64, lambda: (None, torch.empty((8, 1), dtype=torch.int32)[::2]), "lengths_output"),
    ],
)
def test_rejects_invalid_arguments_and_output_buffers(
    monkeypatch, num_tokens, index_width, window_size, make_outputs, match
):
    kernel = _patch_triton(monkeypatch)
    query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
    seq_lens = torch.tensor([12], dtype=torch.int32)
    indices_out, lengths_out = make_outputs()

    with pytest.raises(ValueError, match=match):
        ops.build_dspark_swa_indices_triton(
            query_start_loc,
            seq_lens,
            num_tokens=num_tokens,
            index_width=index_width,
            window_size=window_size,
            indices_output=indices_out,
            lengths_output=lengths_out,
        )

    kernel.__getitem__.assert_not_called()
