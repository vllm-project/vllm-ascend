# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import torch
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend import batch_invariant as bi
from vllm_ascend.ops.triton.batch_invariant.softmax import softmax_batch_invariant


def _require_ascendc_ops():
    assert bi.HAS_ASCENDC_BATCH_INVARIANT, "The nightly image must provide batch_invariant_ops"


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor):
    """Use zero tolerance for comparisons between runs of the same kernel."""
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


def _check_reduction_case(dtype, width, generator):
    def run(op, *args, **kwargs):
        with _ReduceSumProbe() as probe:
            result = op(*args, **kwargs)
        assert probe.calls, f"{op.__name__} bypassed AscendC ReduceSum for {dtype}, {width=}, {kwargs}"
        return result.cpu()

    # Positive inputs avoid cancellation when comparing different reduction orders.
    values = torch.rand((32, width), generator=generator).to(dtype)
    x = values.npu()
    expected = bi.torch_sum(values.float(), dim=-1).to(dtype)

    batched = run(torch.sum, x, dim=-1)
    torch.testing.assert_close(batched, expected)
    kept = run(x.sum, dim=1, keepdim=True)
    torch.testing.assert_close(kept, expected.unsqueeze(1))
    softmax = run(softmax_batch_invariant, x, dim=-1)
    torch.testing.assert_close(softmax, torch.softmax(values.float(), dim=-1).to(dtype))

    for row in (0, 15, 31):
        single = run(torch.sum, x[row : row + 1], dim=-1)
        _assert_exact(single, batched[row : row + 1])
    perm = torch.randperm(len(values), generator=generator)
    _assert_exact(run(torch.sum, values[perm].npu(), dim=-1), batched[perm])


def _check_reduction_fallback(generator):
    x = torch.rand((32, 128), generator=generator, dtype=torch.float16).npu()
    for kwargs in ({"dim": 0}, {"dim": -1, "dtype": torch.float32}):
        with _ReduceSumProbe() as probe:
            actual = torch.sum(x, **kwargs)
        assert not probe.calls, f"Expected native reduction for {kwargs}"
        _assert_exact(actual.cpu(), bi.torch_sum(x, **kwargs).cpu())


def _check_reductions(_rank):
    _require_ascendc_ops()
    bi.enable_batch_invariant_mode()
    generator = torch.Generator().manual_seed(42)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for width in (4095, 4096, 4097):
            _check_reduction_case(dtype, width, generator)
    _check_reduction_fallback(generator)


def _check_matmul_case(op, probe, shape, dtype, generator):
    x = torch.randn(shape, generator=generator).to(dtype)
    weight = torch.randn((shape[-1], 128), generator=generator).to(dtype)
    expected = (x.float() @ weight.float()).to(dtype)
    rhs = weight.npu()

    def run(lhs):
        probe.reset_mock()
        result = op(lhs.npu(), rhs).cpu()
        probe.assert_called_once()
        return result

    batched = run(x)
    torch.testing.assert_close(
        batched, expected, rtol=0.01, atol=0.001, msg=lambda msg: f"{op.__name__} {shape=} {dtype}: {msg}"
    )
    _assert_exact(run(x[:1]), batched[:1])
    perm = torch.randperm(len(x), generator=generator)
    _assert_exact(run(x[perm]), batched[perm])


def _check_matmuls(_rank):
    _require_ascendc_ops()
    ops = torch.ops.batch_invariant_ops
    # ATen captures these callables during registration. Forward every call to the real kernel.
    with (
        patch.object(ops, "npu_mm_batch_invariant", wraps=ops.npu_mm_batch_invariant) as mm,
        patch.object(ops, "npu_matmul_batch_invariant", wraps=ops.npu_matmul_batch_invariant) as matmul,
    ):
        bi.enable_batch_invariant_mode()

    generator = torch.Generator().manual_seed(42)
    for dtype in (torch.float16, torch.bfloat16):
        _check_matmul_case(torch.mm, mm, (32, 256), dtype, generator)
        _check_matmul_case(torch.matmul, matmul, (8, 16, 256), dtype, generator)


def _fia_kwargs(inputs):
    query, key, _ = inputs
    batch, heads, query_len, head_dim = query.shape
    return {
        "input_layout": "BNSD",
        "num_heads": heads,
        "num_key_value_heads": key.shape[1],
        "scale": head_dim**-0.5,
        "actual_seq_lengths": [query_len] * batch,
        "actual_seq_lengths_kv": [key.shape[2]] * batch,
        "pre_tokens": 65535,
        "next_tokens": 65535,
    }


def _run_fia_with_workspace(inputs, kwargs, result, lse):
    # Exercise the same workspace query and out overload as full_graph_fia.
    get_workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace
    assert get_workspace is bi.batch_invariant_ops._npu_fused_infer_attention_score_batch_invariant_get_max_workspace
    workspace = get_workspace(*inputs, **kwargs)
    assert workspace is not None
    out = torch.full_like(result, float("nan"))
    torch_npu.npu_fused_infer_attention_score.out(
        *inputs, **kwargs, workspace=workspace, out=[out, torch.empty_like(lse)]
    )
    return out.cpu()


def _check_fia(_rank):
    _require_ascendc_ops()
    bi.enable_batch_invariant_mode()
    fia = torch_npu.npu_fused_infer_attention_score
    assert fia is torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant

    generator = torch.Generator().manual_seed(42)
    for query_len in (1, 64):
        q, k, v = [torch.randn((2, 8, length, 128), generator=generator).half() for length in (query_len, 512, 512)]
        expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
        inputs = (q.npu(), k.npu(), v.npu())
        kwargs = _fia_kwargs(inputs)
        result, lse = fia(*inputs, **kwargs)
        batched = result.cpu()
        torch.testing.assert_close(
            batched.float(),
            expected,
            rtol=0.01,
            atol=0.001,
            msg=lambda msg, length=query_len: f"FIA query_len={length}: {msg}",
        )
        _assert_exact(_run_fia_with_workspace(inputs, kwargs, result, lse), batched)

        single_inputs = tuple(x[:1] for x in inputs)
        single, _ = fia(*single_inputs, **_fia_kwargs(single_inputs))
        reordered, _ = fia(q.flip(0).npu(), k.flip(0).npu(), v.flip(0).npu(), **kwargs)
        _assert_exact(single.cpu(), batched[:1])
        _assert_exact(reordered.cpu(), batched.flip(0))


# Registration changes process-wide torch functions and NPU dispatch tables.
def test_ascendc_batch_invariant_reductions():
    torch.multiprocessing.spawn(_check_reductions, nprocs=1)


def test_ascendc_batch_invariant_matmuls():
    torch.multiprocessing.spawn(_check_matmuls, nprocs=1)


def test_ascendc_batch_invariant_fia():
    torch.multiprocessing.spawn(_check_fia, nprocs=1)
