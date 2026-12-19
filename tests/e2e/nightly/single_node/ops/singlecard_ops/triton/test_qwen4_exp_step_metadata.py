# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Requires Ascend Triton")


@pytest.mark.parametrize("ratio,circular", [(1, 0), (4, 0), (1, 128)])
def test_qsa_step_metadata(monkeypatch, ratio, circular):
    from vllm_ascend.models.qwen4_exp import qsa

    monkeypatch.setattr(qsa, "use_fused_step_metadata", lambda: True)
    starts = torch.tensor([0, 2, 2, 6], dtype=torch.int32)
    expected = _build_step("cpu", _build_qsa_metadata_torch, starts, ratio, circular)
    actual = _build_step("npu", qsa.qsa_indexer.build_qsa_metadata, starts, ratio, circular)
    for tensor, reference in zip(actual, expected):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


def _build_step(device, builder, starts, ratio, circular):
    # Includes a zero-query request, a masked slot and graph padding.
    owners = torch.repeat_interleave(torch.arange(3, dtype=torch.int32), starts.diff().long())
    owners = torch.nn.functional.pad(owners, (0, 2))
    rows = owners.numel()

    common = SimpleNamespace(
        num_actual_tokens=rows,
        query_start_loc_cpu=starts,
        query_start_loc=starts.to(device),
        seq_lens=torch.tensor([128, 9, 512], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor([1, 2, 3, 4, 5, -1, -1, -1], device=device),
        block_table_tensor=torch.tensor([[1, 2], [0, 0], [3, 4]], dtype=torch.int32, device=device),
        _token_to_req_indices_cache=None,
        token_to_req_indices=lambda _: owners,
    )
    buffers = [torch.empty(rows, dtype=t, device=device) for t in (torch.int32, torch.int64, torch.int32, torch.int64)]
    work = torch.empty((8, 2), dtype=torch.int32, device=device)
    return (
        *builder(
            common,
            *buffers,
            storage_block_size=128,
            compress_ratio=ratio,
            circular_buffer_size=circular,
            k_work_metadata_buffer=work,
        ),
        work,
    )


def test_qsa_work_lists_on_independent_streams():
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    boundaries = [torch.tensor(v, dtype=torch.int32) for v in ([0, 2, 2, 6], [0, 0, 5, 6])]
    expected = [_build_step("cpu", _build_qsa_metadata_torch, starts, 4, 0)[-1] for starts in boundaries]
    assert not torch.equal(expected[0], expected[1])
    outputs = []
    for _ in range(4):
        for i, stream in enumerate(streams):
            with torch.npu.stream(stream):
                work = _build_step("npu", qsa_metadata.build_qsa_metadata_ascend, boundaries[i], 4, 0)[-1]
                outputs.append((work, expected[i]))
    for stream in streams:
        stream.synchronize()
    for work, reference in outputs:
        torch.testing.assert_close(work.cpu(), reference, rtol=0, atol=0)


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
