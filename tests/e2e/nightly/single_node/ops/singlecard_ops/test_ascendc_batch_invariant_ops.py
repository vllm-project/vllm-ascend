# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check AscendC dispatch, reference accuracy and batch invariance in isolated processes."""

from itertools import accumulate
from unittest.mock import patch

import torch
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend import batch_invariant as bi
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.ops.triton.batch_invariant.softmax import softmax_batch_invariant


def _require_ascendc_ops():
    assert bi.HAS_ASCENDC_BATCH_INVARIANT, "The nightly image must provide batch_invariant_ops"


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor):
    """Use zero tolerance for comparisons between runs of the same kernel."""
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# ReduceSum and the reduction inside Softmax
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


# Matrix multiplication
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


# Fused inference attention (FIA) - layout-specific metadata
def _bnsd_kwargs(inputs):
    """Dense [batch, heads, sequence, dim] tensors carry each request on a separate row."""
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


def _tnd_prefill_kwargs(inputs, lengths, mask):
    """Packed [tokens, heads, dim] uses cumulative ends for both Q and KV."""
    query, key, _ = inputs
    _, heads, head_dim = query.shape
    # A(17) + B(65) -> [17, 82]. Repacking B + A -> [65, 82].
    ends = list(accumulate(lengths))
    return {
        "input_layout": "TND",
        "num_heads": heads,
        "num_key_value_heads": key.shape[1],
        "scale": head_dim**-0.5,
        "actual_seq_lengths": ends,
        "actual_seq_lengths_kv": ends,
        "atten_mask": mask,
        "sparse_mode": 3,
    }


def _tnd_decode_kwargs(inputs, kv_lengths, block_table):
    """Each request contributes one query token and reads its own paged KV cache."""
    query, key_cache, _ = inputs
    batch, heads, head_dim = query.shape
    # Q ends stay [1, 2]. KV lengths [129, 201] and block-table rows move together.
    return {
        "input_layout": "TND",
        "num_heads": heads,
        "num_key_value_heads": key_cache.shape[-1] // head_dim,
        "scale": head_dim**-0.5,
        "actual_seq_lengths": list(range(1, batch + 1)),
        "actual_seq_lengths_kv": kv_lengths,
        "block_table": block_table,
        "block_size": key_cache.shape[1],
        "sparse_mode": 0,
    }


# Shared FIA checks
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


def _check_fia_batches(pack, expected, output_sizes, *, phase):
    """Rebuild the layout-specific inputs for each request order, keeping the same logical tokens."""
    inputs, kwargs = pack([0, 1])
    result, lse = torch_npu.npu_fused_infer_attention_score(*inputs, **kwargs)
    assert result.dtype == inputs[0].dtype
    batched = result.cpu()
    case = f"FIA {kwargs['input_layout']} {phase} {result.dtype} query={tuple(inputs[0].shape)}"
    # Short causal prefixes expose BF16 rounding near zero. Batch and workspace comparisons stay exact.
    atol = 0.005 if result.dtype == torch.bfloat16 else 0.001
    torch.testing.assert_close(
        batched.float(),
        expected,
        rtol=0.01,
        atol=atol,
        msg=lambda msg: f"{case}: {msg}",
    )
    _assert_exact(_run_fia_with_workspace(inputs, kwargs, result, lse), batched)

    # Compare complete requests. Reversing the token axis would also reverse tokens within each request.
    parts = batched.split(output_sizes)
    for order in ([0], [1], [1, 0]):
        inputs, kwargs = pack(order)
        actual, _ = torch_npu.npu_fused_infer_attention_score(*inputs, **kwargs)
        _assert_exact(actual.cpu(), torch.cat([parts[i] for i in order]))
    max_error = (batched.float() - expected).abs().max()
    print(f"{case} max_abs_error={max_error:.6f} workspace and batch checks passed")


# FIA inputs and independent CPU references
def _check_bnsd_fia(dtype, query_len, generator):
    q, k, v = [torch.randn((2, 8, length, 128), generator=generator).to(dtype) for length in (query_len, 512, 512)]
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())

    def pack(order):
        inputs = tuple(x[order].npu() for x in (q, k, v))
        return inputs, _bnsd_kwargs(inputs)

    phase = "decode" if query_len == 1 else "prefill"
    _check_fia_batches(pack, expected, output_sizes=(1, 1), phase=phase)


def _tnd_reference(q, k, v, *, causal):
    # Compute each request independently so attention across request boundaries is detectable.
    inputs = (x.transpose(0, 1).float() for x in (q, k, v))
    return torch.nn.functional.scaled_dot_product_attention(*inputs, is_causal=causal).transpose(0, 1)


def _check_tnd_prefill(dtype, generator):
    lengths = (17, 65)
    heads, dim = 8, 128
    requests = [
        tuple(torch.randn((length, heads, dim), generator=generator).to(dtype) for _ in range(3)) for length in lengths
    ]
    expected = torch.cat([_tnd_reference(*request, causal=True) for request in requests])
    mask = AttentionMaskBuilder(torch.device("npu")).get_splitfuse_attn_mask()

    def pack(order):
        batch = [requests[i] for i in order]
        inputs = tuple(torch.cat(parts).npu() for parts in zip(*batch))
        ordered_lengths = [len(q) for q, _, _ in batch]
        return inputs, _tnd_prefill_kwargs(inputs, ordered_lengths, mask)

    _check_fia_batches(pack, expected, output_sizes=lengths, phase="prefill")


def _check_tnd_decode(dtype, generator):
    lengths = (129, 201)
    heads, dim, block_size = 8, 128, 128
    q = torch.randn((2, heads, dim), generator=generator).to(dtype)
    k, v = [torch.randn((2, 2 * block_size, heads, dim), generator=generator).to(dtype) for _ in range(2)]
    expected = torch.cat(
        [_tnd_reference(q[i : i + 1], k[i, :length], v[i, :length], causal=False) for i, length in enumerate(lengths)]
    )
    cache = tuple(x.view(-1, block_size, heads * dim).npu() for x in (k, v))
    blocks = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)

    def pack(order):
        # Keep physical pages fixed while selecting the logical requests.
        inputs = (q[order].npu(), *cache)
        kv_lengths = [lengths[i] for i in order]
        return inputs, _tnd_decode_kwargs(inputs, kv_lengths, blocks[order].npu())

    _check_fia_batches(pack, expected, output_sizes=(1, 1), phase="decode")


def _check_fia(_rank):
    _require_ascendc_ops()
    bi.enable_batch_invariant_mode()
    fia = torch_npu.npu_fused_infer_attention_score
    assert fia is torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant

    generator = torch.Generator().manual_seed(42)
    for dtype in (torch.float16, torch.bfloat16):
        for query_len in (1, 64):
            _check_bnsd_fia(dtype, query_len, generator)
        _check_tnd_prefill(dtype, generator)
        _check_tnd_decode(dtype, generator)


# Registration changes process-wide torch functions and NPU dispatch tables.
def test_ascendc_batch_invariant_reductions():
    torch.multiprocessing.spawn(_check_reductions, nprocs=1)


def test_ascendc_batch_invariant_matmuls():
    torch.multiprocessing.spawn(_check_matmuls, nprocs=1)


def test_ascendc_batch_invariant_fia():
    torch.multiprocessing.spawn(_check_fia, nprocs=1)
