# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp import moe_gate_add, qsa_metadata

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Requires Ascend Triton")


@pytest.mark.parametrize("rows,width", [(1, 512), (40, 2560), (80, 2560), (512, 2560)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_shared_gate_quant(rows, width, dtype):
    gen = torch.Generator().manual_seed(2026)
    x = torch.randn(rows, width, generator=gen).to(dtype).npu()
    w = torch.randn(1, width, generator=gen).to(dtype).npu()
    q, scale, gate = moe_gate_add.dynamic_quant_and_gate(x, w)
    ref_q, ref_scale = torch_npu.npu_dynamic_quant(x)
    torch.testing.assert_close(q.cpu(), ref_q.cpu(), atol=1, rtol=0)
    torch.testing.assert_close(scale.cpu(), ref_scale.cpu(), atol=1e-7, rtol=1e-5)
    ref_gate = F.linear(x.cpu().float(), w.cpu().float()).to(dtype)
    torch.testing.assert_close(gate.cpu(), ref_gate, atol=1e-3, rtol=torch.finfo(dtype).eps)


@pytest.mark.parametrize("ratio,circular", [(1, 0), (4, 0), (1, 128)])
def test_qsa_step_metadata(ratio, circular):
    # Includes a zero-query request, a masked slot and graph padding.
    starts = torch.tensor([0, 2, 2, 6], dtype=torch.int32)
    owners = torch.tensor([0, 0, 2, 2, 2, 2, 0, 0], dtype=torch.int32)
    rows = owners.numel()

    def build(device, builder):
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
        buffers = [
            torch.empty(rows, dtype=t, device=device) for t in (torch.int32, torch.int64, torch.int32, torch.int64)
        ]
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

    expected = build("cpu", _build_qsa_metadata_torch)
    actual = build("npu", qsa_metadata.build_qsa_metadata_ascend)
    for tensor, reference in zip(actual, expected):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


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
