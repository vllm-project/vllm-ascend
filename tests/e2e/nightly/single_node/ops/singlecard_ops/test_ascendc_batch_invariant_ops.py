# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import torch
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend import batch_invariant as bi
from vllm_ascend.ops.triton.batch_invariant.softmax import softmax_batch_invariant


class _ReduceSumProbe(TorchDispatchMode):
    """Observe the registered op below the Python wrapper without replacing its kernel."""

    def __init__(self):
        super().__init__()
        self.target = torch.ops.batch_invariant_ops.npu_reduce_sum_batch_invariant.default
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is self.target:
            self.calls += 1
        return func(*args, **(kwargs or {}))


def _check_ascendc_reductions(_rank):
    assert bi.HAS_ASCENDC_BATCH_INVARIANT, "The nightly image must provide batch_invariant_ops"
    bi.enable_batch_invariant_mode()
    generator = torch.Generator().manual_seed(42)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for width in (4095, 4096, 4097):
            # Positive inputs avoid cancellation when comparing different reduction orders.
            values = torch.rand((32, width), generator=generator).to(dtype)
            x = values.npu()
            expected = bi.torch_sum(values.float(), dim=-1).to(dtype)
            with _ReduceSumProbe() as probe:
                batched = torch.sum(x, dim=-1)
            assert probe.calls, f"torch.sum bypassed AscendC ReduceSum for {dtype}, {width=}"
            batched = batched.cpu()
            torch.testing.assert_close(batched, expected)

            with _ReduceSumProbe() as probe:
                kept = x.sum(dim=1, keepdim=True)
            assert probe.calls, f"Tensor.sum bypassed AscendC ReduceSum for {dtype}, {width=}"
            torch.testing.assert_close(kept.cpu(), expected.unsqueeze(1))

            with _ReduceSumProbe() as probe:
                result = softmax_batch_invariant(x, dim=-1)
            assert probe.calls, f"Softmax bypassed AscendC ReduceSum for {dtype}, {width=}"
            torch.testing.assert_close(result.cpu(), torch.softmax(values.float(), dim=-1).to(dtype))

            # Move the same rows between singleton, batched and permuted inputs.
            for row in (0, 15, 31):
                single = torch.sum(x[row : row + 1], dim=-1)
                torch.testing.assert_close(single.cpu(), batched[row : row + 1], rtol=0, atol=0)
            perm = torch.randperm(len(values), generator=generator)
            reordered = torch.sum(values[perm].npu(), dim=-1)
            torch.testing.assert_close(reordered.cpu(), batched[perm], rtol=0, atol=0)

    x = torch.rand((32, 128), generator=generator, dtype=torch.float16).npu()
    for kwargs in ({"dim": 0}, {"dim": -1, "dtype": torch.float32}):
        with _ReduceSumProbe() as probe:
            actual = torch.sum(x, **kwargs)
        assert not probe.calls, f"Expected native reduction for {kwargs}"
        torch.testing.assert_close(actual.cpu(), bi.torch_sum(x, **kwargs).cpu(), rtol=0, atol=0)


def test_ascendc_batch_invariant_reductions():
    # Registration changes process-wide torch functions and NPU dispatch tables.
    torch.multiprocessing.spawn(_check_ascendc_reductions, nprocs=1)


def _run_matmul(op, probe, rhs, lhs):
    probe.reset_mock()
    result = op(lhs.npu(), rhs).cpu()
    probe.assert_called_once()
    return result


def _check_ascendc_matmuls(_rank):
    assert bi.HAS_ASCENDC_BATCH_INVARIANT, "The nightly image must provide batch_invariant_ops"
    ops = torch.ops.batch_invariant_ops
    # ATen captures these callables during registration. Forward every call to the real kernel.
    with (
        patch.object(ops, "npu_mm_batch_invariant", wraps=ops.npu_mm_batch_invariant) as mm,
        patch.object(ops, "npu_matmul_batch_invariant", wraps=ops.npu_matmul_batch_invariant) as matmul,
    ):
        bi.enable_batch_invariant_mode()

    generator = torch.Generator().manual_seed(42)
    for dtype in (torch.float16, torch.bfloat16):
        for op, probe, shape in ((torch.mm, mm, (32, 256)), (torch.matmul, matmul, (8, 16, 256))):
            x = torch.randn(shape, generator=generator).to(dtype)
            weight = torch.randn((256, 128), generator=generator).to(dtype)
            expected = (x.float() @ weight.float()).to(dtype)
            rhs = weight.npu()

            batched = _run_matmul(op, probe, rhs, x)
            torch.testing.assert_close(batched, expected, rtol=0.01, atol=0.001)
            torch.testing.assert_close(_run_matmul(op, probe, rhs, x[:1]), batched[:1], rtol=0, atol=0)
            perm = torch.randperm(len(x), generator=generator)
            torch.testing.assert_close(_run_matmul(op, probe, rhs, x[perm]), batched[perm], rtol=0, atol=0)


def test_ascendc_batch_invariant_matmuls():
    torch.multiprocessing.spawn(_check_ascendc_matmuls, nprocs=1)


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
