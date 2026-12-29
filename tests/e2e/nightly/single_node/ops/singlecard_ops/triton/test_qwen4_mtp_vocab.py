# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from vllm_ascend.ops.triton.qwen4_exp.mtp_embedding import vocab_parallel_embedding_lookup
from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import pack_local_argmax_pair, reduce_tp_argmax_pairs

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")


def test_qwen4_mtp_vocab_shard_boundaries():
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(16, 2048, generator=generator, dtype=torch.bfloat16).npu()
    ids = torch.tensor([[31, 32], [47, 48]], dtype=torch.int32, device="npu")
    actual = vocab_parallel_embedding_lookup(ids, weight, 32, 48)
    # Compare with the unfused mask, lookup and zero-fill on the same device.
    outside = (ids < 32) | (ids >= 48)
    local_ids = (ids - 32).masked_fill(outside, 0).long()
    expected = torch.nn.functional.embedding(local_ids, weight)
    expected.masked_fill_(outside.unsqueeze(-1), 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_qwen4_mtp_local_argmax_ties(tp_size):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(20, 512 * tp_size, generator=generator, dtype=torch.bfloat16)
    logits[0, 511:513] = 32
    logits[1, :] = -1
    logits[2, 0] = torch.nan
    logits[2, 1] = 9.0
    logits[3, :] = torch.nan
    logits[4, :512] = torch.nan
    logits[5, :] = -torch.inf
    logits[5, 512:] = torch.nan
    # Place signed zeros on opposite shards in both orders.
    logits[6:8, :] = -1
    logits[6, 511], logits[6, 512] = -0.0, 0.0
    logits[7, 511], logits[7, 512] = 0.0, -0.0
    logits = logits.npu()
    pairs = []
    for rank, shard in enumerate(logits.chunk(tp_size, dim=-1)):
        local = shard.contiguous()
        pairs.append(pack_local_argmax_pair(local, greedy_argmax(local), rank * 512))
    actual = reduce_tp_argmax_pairs(torch.cat(pairs), tp_size)
    torch.testing.assert_close(actual.cpu(), greedy_argmax(logits).cpu(), rtol=0, atol=0)


def test_mtp_hidden_buffer_graph_replay():
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.models.qwen4_exp import model  # noqa: F401 - register the custom op

    name = "model.mtp_hidden_buffer"
    holder = torch.nn.Module()
    holder._mtp_hidden_buffer = torch.full((8, 64), -1, dtype=torch.bfloat16, device="npu")
    context = ForwardContext(no_compile_layers={name: holder}, attn_metadata={}, slot_mapping={})
    packed = torch.zeros((4, 80), dtype=torch.bfloat16, device="npu")
    record = torch.ops.vllm.qwen4_exp_record_mtp_hidden
    graph = torch.npu.NPUGraph()
    with override_forward_context(context):
        record(packed[:, :16], packed[:, 16:], name)
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            sample = record(packed[:, :16], packed[:, 16:], name)
    for value in (3, 7):
        packed[:, :16].fill_(value)
        packed[:, 16:].fill_(value + 1)
        graph.replay()
        torch.testing.assert_close(sample.cpu(), packed[:, :16].cpu(), rtol=0, atol=0)
        expected = torch.full((8, 64), -1, dtype=torch.bfloat16)
        expected[:4].fill_(value + 1)
        torch.testing.assert_close(holder._mtp_hidden_buffer.cpu(), expected, rtol=0, atol=0)
