# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu

from vllm_ascend import batch_invariant as bi


def _check_ascendc_fia(_rank):
    assert bi.HAS_ASCENDC_BATCH_INVARIANT, "The nightly image must provide batch_invariant_ops"
    bi.enable_batch_invariant_mode()
    fia = torch_npu.npu_fused_infer_attention_score
    get_workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace
    assert fia is torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant
    assert get_workspace is bi.batch_invariant_ops._npu_fused_infer_attention_score_batch_invariant_get_max_workspace

    generator = torch.Generator().manual_seed(42)

    def attention_args(query_len, batch):
        return dict(
            input_layout="BNSD",
            num_heads=8,
            num_key_value_heads=8,
            scale=128**-0.5,
            actual_seq_lengths=[query_len] * batch,
            actual_seq_lengths_kv=[512] * batch,
            pre_tokens=65535,
            next_tokens=65535,
        )

    for query_len in (1, 64):
        q, k, v = [torch.randn((2, 8, length, 128), generator=generator).half() for length in (query_len, 512, 512)]
        expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
        kwargs = attention_args(query_len, 2)
        inputs = (q.npu(), k.npu(), v.npu())
        result, lse = fia(*inputs, **kwargs)
        batched = result.cpu()
        torch.testing.assert_close(batched.float(), expected, rtol=0.01, atol=0.001)

        # Use the queried buffer for the same out overload used by full_graph_fia.
        workspace = get_workspace(*inputs, **kwargs)
        assert workspace is not None
        out = torch.full_like(result, float("nan"))
        fia.out(*inputs, **kwargs, workspace=workspace, out=[out, torch.empty_like(lse)])
        torch.testing.assert_close(out.cpu(), batched, rtol=0, atol=0)

        single, _ = fia(*(x[:1] for x in inputs), **attention_args(query_len, 1))
        reordered, _ = fia(q.flip(0).npu(), k.flip(0).npu(), v.flip(0).npu(), **kwargs)
        torch.testing.assert_close(single.cpu(), batched[:1], rtol=0, atol=0)
        torch.testing.assert_close(reordered.cpu(), batched.flip(0), rtol=0, atol=0)


def test_ascendc_batch_invariant_fia():
    # Keep process-wide torch_npu overrides out of unrelated tests.
    torch.multiprocessing.spawn(_check_ascendc_fia, nprocs=1)
