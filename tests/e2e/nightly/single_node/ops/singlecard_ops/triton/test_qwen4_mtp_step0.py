# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp.hc import gather_mtp_step0_rows
from vllm_ascend.ops.triton.qwen4_exp.mtp_embedding import vocab_parallel_embedding_lookup
from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import pack_local_argmax_pair, reduce_tp_argmax_pairs
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")


@pytest.mark.parametrize("strided", [False, True])
def test_qwen4_mtp_step0_selected_rows(strided):
    generator = torch.Generator().manual_seed(321)
    inputs = [torch.randn(80, width, dtype=torch.bfloat16, generator=generator).to("npu") for width in (8192, 2048, 4)]
    indices = torch.arange(80, device="npu", dtype=torch.int32)[3::4]
    if not strided:
        indices = indices.contiguous()
    outputs = gather_mtp_step0_rows(*inputs, indices)
    for full, selected in zip(inputs, outputs):
        torch.testing.assert_close(selected, full.index_select(0, indices.long()), rtol=0, atol=0)


def test_qwen4_mtp_vocab_shard_boundaries():
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(16, 2048, generator=generator, dtype=torch.bfloat16)
    ids = torch.tensor([[31, 32], [47, 48]], dtype=torch.int32)
    actual = vocab_parallel_embedding_lookup(ids.npu(), weight.npu(), 32, 48)
    expected = torch.zeros(2, 2, 2048, dtype=weight.dtype)
    expected[0, 1] = weight[0]
    expected[1, 0] = weight[-1]
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_qwen4_mtp_local_argmax_ties(tp_size):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(20, 512 * tp_size, generator=generator, dtype=torch.bfloat16)
    logits[0, 511:513] = 32
    logits[1, :] = -1
    pairs = []
    for rank, shard in enumerate(logits.chunk(tp_size, dim=-1)):
        local = shard.contiguous().npu()
        pairs.append(pack_local_argmax_pair(local, local.argmax(dim=-1), rank * 512))
    actual = reduce_tp_argmax_pairs(torch.cat(pairs), tp_size)
    torch.testing.assert_close(actual.cpu(), logits.argmax(dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("blocked", [0, 1, 2], ids=["hidden", "attention", "injection"])
def test_qwen4_mtp_step0_nz_graph_replay(blocked):
    generator = torch.Generator().manual_seed(321)
    reference = [torch.randn(80, width, dtype=torch.bfloat16, generator=generator) for width in (8192, 2048, 4)]
    inputs = [t.to("npu") for t in reference]
    indices = torch.tensor([79, 0, 17, 17], dtype=torch.int64, device="npu")
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        inputs[blocked] = torch_npu.npu_format_cast(inputs[blocked], ACL_FORMAT_FRACTAL_NZ)
        assert torch_npu.get_npu_format(inputs[blocked]) == ACL_FORMAT_FRACTAL_NZ
        eager = gather_mtp_step0_rows(*inputs, indices)
        for full, selected in zip(reference, eager):
            torch.testing.assert_close(selected.cpu(), full.index_select(0, indices.cpu()), rtol=0, atol=0)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = gather_mtp_step0_rows(*inputs, indices)
        indices.copy_(torch.tensor([3, 24, 0, 64], dtype=torch.int64, device="npu"))
        graph.replay()
        for full, selected in zip(reference, outputs):
            torch.testing.assert_close(selected.cpu(), full.index_select(0, indices.cpu()), rtol=0, atol=0)
    finally:
        torch.npu.config.allow_internal_format = previous


@pytest.mark.parametrize("case", ["odd", "padded", "no_injection", "empty", "wide_batch"])
def test_qwen4_mtp_step0_gather_shapes(case):
    generator = torch.Generator().manual_seed(35)
    reference = [torch.randn(81, width, dtype=torch.bfloat16, generator=generator) for width in (8192, 2048, 4)]
    inputs = [t.to("npu") for t in reference]
    if case == "padded":
        inputs[1] = torch.nn.functional.pad(inputs[1], (0, 16))[:, :2048]
        assert inputs[1].stride(0) > 2048
    if case == "no_injection":
        inputs[2] = None
    indices = torch.tensor([80, 0, 7, 14, 7, 22, 35], dtype=torch.int32)
    if case == "empty":
        indices = indices[:0]
    elif case == "wide_batch":
        indices = torch.arange(65, dtype=torch.int32)
    outputs = gather_mtp_step0_rows(*inputs, indices.npu())
    for i, output in enumerate(outputs):
        if i == 2 and case == "no_injection":
            assert output is None
        else:
            torch.testing.assert_close(output.cpu(), reference[i].index_select(0, indices.long()), rtol=0, atol=0)
