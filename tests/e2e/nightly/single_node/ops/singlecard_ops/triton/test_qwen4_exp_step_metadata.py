# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Requires Ascend Triton")


@pytest.mark.parametrize(
    "ratio,circular,padded_width",
    [(1, 0, 0), (4, 0, 0), (1, 128, 0), (1, 2, 0), (4, 0, 5), (4, 0, 8)],
)
def test_qsa_step_metadata(ratio, circular, padded_width):
    starts = torch.tensor([0, padded_width] if padded_width else [0, 2, 2, 6], dtype=torch.int32)
    expected = _build_step("cpu", _build_qsa_metadata_torch, starts, ratio, circular, padded_width)
    actual = _build_step("npu", qsa.qsa_indexer.build_qsa_metadata, starts, ratio, circular, padded_width)
    for tensor, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [128, 129, 1024, 1025])
@pytest.mark.parametrize("strided", [None, "query_start_loc", "seq_lens", "slot_mapping"])
def test_qsa_token_tiles_and_strides(monkeypatch, rows, strided):
    # The first token of the last tile is live, including the one-row tails.
    starts = torch.tensor([0, 2, 2, rows], dtype=torch.int32)
    expected = _build_step("cpu", _build_qsa_metadata_torch, starts, 4, 0, pad=0)
    monkeypatch.setattr(qsa.qsa_indexer, "_build_qsa_metadata_torch", lambda *a, **kw: pytest.fail("Torch fallback"))
    actual = _build_step("npu", qsa.qsa_indexer.build_qsa_metadata, starts, 4, 0, pad=0, strided=strided)
    for tensor, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("work_rows", [256, 257, 2048, 2049])
def test_explicit_qsa_work_buffer(work_rows):
    # External callers can still request work. Leave one inactive row to check padding.
    starts = torch.tensor([0, 2, 2, 2 + 4 * (work_rows - 2)], dtype=torch.int32)
    expected = _build_step("cpu", _build_qsa_metadata_torch, starts, 4, 0, work_rows=work_rows)
    actual = _build_step("npu", qsa.qsa_indexer.build_qsa_metadata, starts, 4, 0, work_rows=work_rows)
    for tensor, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


def _build_step(device, builder, starts, ratio, circular, padded_width=0, *, pad=2, strided=None, work_rows=0):
    # FULL graph padding appends a dummy request to the device offsets only.
    device_starts = torch.cat((starts, starts[-1:] + padded_width)) if padded_width else starts
    seq_lens = [16, 0] if padded_width else [128, 9, max(512, int(starts[-1]) + 4)]
    owners = torch.repeat_interleave(torch.arange(starts.numel() - 1, dtype=torch.int32), starts.diff().long())
    owners = torch.nn.functional.pad(owners, (0, padded_width or pad))
    rows = owners.numel()
    slots = torch.arange(1, rows + 1, dtype=torch.int64)
    if pad:
        slots[int(starts[-1]) - 1 :] = -1
    columns = max(2, (max(seq_lens) + 511) // 512)
    table = torch.arange(1, 1 + len(seq_lens) * columns, dtype=torch.int32).view(len(seq_lens), columns)
    table[1].zero_()

    common = SimpleNamespace(
        num_actual_tokens=rows,
        query_start_loc_cpu=starts,
        query_start_loc=device_starts.to(device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        slot_mapping=slots.to(device),
        block_table_tensor=table.to(device),
        _token_to_req_indices_cache=None,
        token_to_req_indices=lambda _: owners.to(device),
    )
    if strided is not None:
        vector = getattr(common, strided)
        view = torch.stack((vector, torch.full_like(vector, -1)), dim=1)[:, 0]
        assert view.stride(0) == 2
        setattr(common, strided, view)
    buffers = [torch.empty(rows, dtype=t, device=device) for t in (torch.int32, torch.int64, torch.int32, torch.int64)]
    work = torch.full((work_rows, 2), -2, dtype=torch.int32, device=device) if work_rows else None
    outputs = builder(
        common,
        *buffers,
        storage_block_size=128,
        compress_ratio=ratio,
        circular_buffer_size=circular,
        k_work_metadata_buffer=work,
    )
    return (*outputs, work) if work is not None else outputs


def test_ple_pcp_segments_share_request_history():
    state = object.__new__(AscendQwen4ExpModelState)
    state.ngram_context = torch.full((4, 2), -1, dtype=torch.int32, device="npu")
    state.ngram_eos_token_id = 99
    # Local segments of request 1 start at positions 0 and 6.
    batch = SimpleNamespace(
        pcp=object(),
        num_reqs=2,
        num_reqs_after_padding=3,
        idx_mapping=torch.tensor([1, 1], dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([2, 8], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device="npu"),
    )
    tokens = torch.arange(16, dtype=torch.int32, device="npu").view(2, 8)
    context = state._prepare_ngram_context(batch, SimpleNamespace(all_token_ids=SimpleNamespace(gpu=tokens)))
    assert context.cpu().tolist() == [[99, 99], [12, 13], [99, 99]]
    assert state.ngram_context[3].cpu().tolist() == [-1, -1]


def test_ple_and_gbsa_padded_metadata():
    tokens = torch.arange(36, dtype=torch.int32).reshape(3, 12).npu()
    mapping = torch.tensor([2, 0], dtype=torch.int32, device="npu")
    context = torch.empty(4, 2, dtype=torch.int32, device="npu")
    qsa_metadata.prepare_ple_ngram_context_ascend(
        context,
        mapping,
        tokens,
        num_reqs=2,
        eos_token_id=99,
        num_computed_tokens=torch.tensor([1, 0, 4], dtype=torch.int32, device="npu"),
    )
    assert context.cpu().tolist() == [[26, 27], [99, 0], [99, 99], [99, 99]]

    visible = torch.empty(4, dtype=torch.int32, device="npu")
    counts = torch.empty(2, 4, dtype=torch.int32, device="npu")
    qsa_metadata.prepare_gbsa_visible_and_counts(
        torch.tensor([0, 15, 2049, -1], device="npu"),
        torch.tensor([1, 12, 2100], dtype=torch.int32, device="npu"),
        torch.tensor([0, 1, -1, 2], dtype=torch.int32, device="npu"),
        visible,
        counts,
        rows=4,
        max_groups=512,
        compress_ratio=4,
        num_kv_heads=2,
    )
    assert visible.cpu().tolist() == [1, 12, 2050, 0]
    assert counts.cpu().tolist() == [[0, 3, 512, 0]] * 2
