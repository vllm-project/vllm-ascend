# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import torch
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
