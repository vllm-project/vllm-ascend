# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact copy and page routing tests for RecoverSSM convolution compaction."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state  # noqa: E402

HISTORY = 3


@pytest.fixture
def npu():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.manual_seed(419)
    return torch.device("npu")


@pytest.mark.parametrize(
    "channels,channel_first,align,batch,layers",
    [
        (127, None, False, 4, 2),  # Resolve channel strides from the layer table.
        (127, True, False, 4, 2),
        (8192, False, False, 4, 2),  # A3 double tile and one-token in-place history.
        (2048, False, False, 11, 11),  # Qwen3.6 TP4 channels; synthetic B11/L11.
        (2560, True, True, 4, 2),  # Qwen3.8 TP4
        (5120, False, True, 4, 2),  # Qwen3.8 TP2
    ],
)
def test_compaction_page_routing(npu, channels, channel_first, align, batch, layers):
    """Check the shared convolution wrapper independently of state recovery."""
    # (source, accepted, final, boundary, boundary_length), including an in-place
    # history, a null source and a zero-length commit.
    plan = [(1, 4, 3, 4, 2), (2, 1, 2, 0, 0), (0, 3, 6, 0, 0), (5, 0, 5, 0, 0)]
    pages, span = 7, HISTORY + 4  # history followed by one MTP3 window
    padding = 128  # different gaps between consecutive pages in each layer
    backings = [
        torch.full((pages, channels * span + gap), -3, dtype=torch.bfloat16, device=npu)
        for gap in (padding * (layer + 1) for layer in range(layers))
    ]
    views, expected = [], []
    for layer, backing in enumerate(backings):
        # In the table-driven case the two layers have different channel and token strides.
        dim_first = channel_first if channel_first is not None else layer == 1
        inner = (span, 1) if dim_first else (1, channels)
        view = backing.as_strided((pages, channels, span), (backing.stride(0), *inner))
        view.copy_(torch.randn_like(view))
        golden = backing.clone()
        target = golden.as_strided(view.shape, view.stride())
        for src, count, dst, bound, steps in plan:
            if src and count:
                target[dst, :, :HISTORY] = view[src, :, count - 1 : count - 1 + HISTORY]
                if align and bound:
                    target[bound, :, :HISTORY] = view[src, :, steps - 1 : steps - 1 + HISTORY]
        views.append(view)
        expected.append(golden)
    address = torch.tensor([view.data_ptr() for view in views], dtype=torch.int64, device=npu)
    page_stride, channel_stride, token_stride = (
        torch.tensor([view.stride(axis) for view in views], dtype=torch.int64, device=npu) for axis in range(3)
    )
    source, lengths, finals, boundary, boundary_len = (
        torch.tensor([*values, *([0] * (batch - len(plan)))], dtype=torch.int32, device=npu) for values in zip(*plan)
    )
    compact_conv_state(
        views[0],
        address,
        page_stride,
        channel_stride,
        token_stride,
        source,
        lengths,
        finals,
        boundary,
        boundary_len,
        conv_history_len=HISTORY,
        align_mode=align,
        dim_stride=None if channel_first is None else views[0].stride(1),
        null_block_id=0,
    )
    for backing, golden in zip(backings, expected):
        torch.testing.assert_close(backing, golden, atol=0, rtol=0)
