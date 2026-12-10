# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.batch_invariant import enable_batch_invariant_mode
from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def reference(selected, positions, compress_ratio):
    visible = ((positions + 1) // compress_ratio).unsqueeze(-1)
    valid = (selected >= 0) & (selected < visible)
    sentinel = torch.iinfo(torch.int32).max
    selected = torch.where(valid, selected, sentinel).sort(dim=-1).values
    return torch.where(selected == sentinel, -1, selected)


@pytest.mark.parametrize(
    "compress_ratio,tokens,topk",
    [
        (compress_ratio, tokens, topk)
        # Pair row counts and top-k widths; keep aligned and tail boundaries.
        for compress_ratio, single_row_topks, multi_row_topks in (
            (1, (1, 2047), (33, 2048)),
            (2, (33, 2048), (1, 2047)),
        )
        for tokens, topks in ((1, single_row_topks), (129, multi_row_topks), (3, (8,)), (41, (2048,)), (0, (1,)))
        for topk in topks
    ]
    + [(1, 1, 512)],  # Preserve the independent 512-column specialization.
)
@torch.inference_mode()
def test_prepare_indexer_indices(topk, tokens, compress_ratio):
    torch.manual_seed(41)
    selected = torch.randint(-3, 1000, (tokens, topk), dtype=torch.int32, device="npu")
    positions = torch.randint(-1, 2000, (tokens,), dtype=torch.int64, device="npu")
    original = selected.clone()
    actual = prepare_indexer_indices(selected, positions, compress_ratio)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), reference(selected.cpu(), positions.cpu(), compress_ratio), rtol=0, atol=0)
    torch.testing.assert_close(selected, original, rtol=0, atol=0)


@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_prepare_indexer_indices_boundaries(compress_ratio, position_dtype):
    # Preserve distinct INT32 indices above FP32's exact-integer range, ties,
    # negative sentinels, causal boundaries and all-invalid rows.
    row = torch.tensor([0, -1, -3, 9, 9, 10, 11, 2**24 - 1, 2**24, 2**24 + 1, 2**24 + 2, 2**31 - 2, 2**31 - 1])
    selected = row.int().repeat(5, 1).npu()
    positions = torch.tensor([-1, 0, 19, 2**25 + 3, 2**31 - 1], dtype=position_dtype, device="npu")
    actual = prepare_indexer_indices(selected, positions, compress_ratio)
    torch.testing.assert_close(actual.cpu(), reference(selected.cpu(), positions.cpu(), compress_ratio), rtol=0, atol=0)


@torch.inference_mode()
def test_prepare_indexer_indices_full_int32_range():
    torch.manual_seed(42)
    selected = torch.randint(0, 2**31 - 1, (41, 2048), dtype=torch.int32, device="npu")
    positions = torch.full((41,), 2**32, dtype=torch.int64, device="npu")
    actual = prepare_indexer_indices(selected, positions, 2)
    torch.testing.assert_close(actual.cpu(), reference(selected.cpu(), positions.cpu(), 2), rtol=0, atol=0)


@torch.inference_mode()
def test_prepare_indexer_indices_noncontiguous():
    selected = torch.randint(-1, 2000, (41, 256), dtype=torch.int32, device="npu")[:, ::2]
    positions = torch.arange(82, dtype=torch.int64, device="npu")[::2]
    actual = prepare_indexer_indices(selected, positions, 2)
    torch.testing.assert_close(actual.cpu(), reference(selected.cpu(), positions.cpu(), 2), rtol=0, atol=0)


@torch.inference_mode()
def test_prepare_indexer_indices_uses_supplied_output():
    selected = torch.tensor([[7, 3, -1], [5, 1, 3]], dtype=torch.int32, device="npu")
    positions = torch.tensor([7, 5], dtype=torch.int64, device="npu")
    output = torch.empty_like(selected)

    actual = prepare_indexer_indices(selected, positions, 2, output=output)

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual.cpu(), reference(selected.cpu(), positions.cpu(), 2), rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,compress_ratio,output_mode",
    [
        pytest.param(41, 1, "indices-only", id="41-1"),
        pytest.param(41, 2, "fused-lengths", id="41-2"),
        pytest.param(129, 1, "fused-lengths", id="129-1"),
        pytest.param(129, 2, "fused-lengths", id="129-2"),
        pytest.param(257, 2, "separate-lengths", id="batch-invariant-separate-lengths"),
    ],
)
def test_prepare_indexer_indices_graph_replay(tokens, compress_ratio, output_mode):
    if output_mode == "separate-lengths":
        pytest.importorskip("batch_invariant_ops")
        # Batch invariance installs process-wide PyTorch operators.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
            worker.submit(
                _check_indexer_graph_replay, tokens, compress_ratio, output_mode, torch.npu.current_device()
            ).result()
    else:
        _check_indexer_graph_replay(tokens, compress_ratio, output_mode)


@torch.inference_mode()
def _check_indexer_graph_replay(tokens, compress_ratio, output_mode, batch_invariant_device=None):
    if batch_invariant_device is not None:
        torch.npu.set_device(batch_invariant_device)
        init_device_properties_triton()
        enable_batch_invariant_mode()
    selected = torch.randint(-1, 4096, (tokens, 2048), dtype=torch.int32, device="npu")
    positions = torch.full((tokens,), 4095, dtype=torch.int64, device="npu")
    buffers = {}
    if output_mode != "indices-only":
        buffers["indices_output"] = torch.empty_like(selected)
        buffers["lengths_output"] = torch.empty((tokens, 1), dtype=torch.int32, device=selected.device)
    prepare_indexer_indices(selected, positions, compress_ratio, **buffers)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        actual = prepare_indexer_indices(selected, positions, compress_ratio, **buffers)
    pointer = actual.data_ptr()
    if buffers:
        assert actual is buffers["indices_output"]
    else:
        assert pointer != selected.data_ptr()
    for last_position in (0, 127, 8191):
        selected.copy_(torch.randint_like(selected, -1, 4096))
        positions.fill_(last_position)
        expected = reference(selected.cpu(), positions.cpu(), compress_ratio)
        actual.fill_(-2)
        if buffers:
            buffers["lengths_output"].fill_(-1)
        graph.replay()
        torch.npu.synchronize()
        assert actual.data_ptr() == pointer
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        if buffers:
            expected_lengths = (expected >= 0).count_nonzero(dim=-1).int().unsqueeze(-1)
            torch.testing.assert_close(buffers["lengths_output"].cpu(), expected_lengths, rtol=0, atol=0)
