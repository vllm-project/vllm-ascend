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


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor, *, context: str = ""):
    """Use zero tolerance for comparisons between runs of the same kernel."""
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda msg: f"{context} {msg}".strip())


def _check_mixed_batch(run, inputs, batched, *, context):
    """Keep the first request fixed while changing its neighbors, position and batch size."""
    anchor = inputs[:1]
    # A permutation alone cannot expose errors that depend on the other requests' magnitudes.
    mixed = torch.cat((-32 * inputs[1:2], anchor, inputs[2:3] / 32, anchor))
    expected = torch.cat((batched[:1], batched[:1]))
    _assert_exact(run(mixed)[1::2], expected, context=context)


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


def _check_reduction_case(dtype, shape, generator, *, check_softmax=True):
    rows, width = shape

    def run(op, *args, **kwargs):
        with _ReduceSumProbe() as probe:
            result = op(*args, **kwargs)
        assert probe.calls, f"{op.__name__} bypassed AscendC ReduceSum for {dtype}, {width=}, {kwargs}"
        return result.cpu()

    # Positive inputs avoid cancellation when comparing different reduction orders.
    values = torch.rand(shape, generator=generator).to(dtype)
    x = values.npu()
    expected = bi.torch_sum(values.float(), dim=-1).to(dtype)

    batched = run(torch.sum, x, dim=-1)
    torch.testing.assert_close(batched, expected)
    kept = run(x.sum, dim=1, keepdim=True)
    torch.testing.assert_close(kept, expected.unsqueeze(1))
    if check_softmax:
        softmax = run(softmax_batch_invariant, x, dim=-1)
        torch.testing.assert_close(softmax, torch.softmax(values.float(), dim=-1).to(dtype))

    for row in (0, (rows - 1) // 2, rows - 1):
        single = run(torch.sum, x[row : row + 1], dim=-1)
        _assert_exact(single, batched[row : row + 1], context=f"ReduceSum {dtype} {width=} {row=}")
    perm = torch.randperm(len(values), generator=generator)
    _assert_exact(run(torch.sum, values[perm].npu(), dim=-1), batched[perm])
    _check_mixed_batch(
        lambda batch: run(torch.sum, batch.npu(), dim=-1), values, batched, context=f"ReduceSum {dtype} {width=}"
    )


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
            _check_reduction_case(dtype, (32, width), generator)
    _check_reduction_fallback(generator)

    # Wide rows can change the reduction order with batch size, even if row zero matches.
    _check_reduction_case(torch.float32, (65, 16384), generator.manual_seed(42), check_softmax=False)


# Matrix multiplication
def _check_matmul_case(op, probe, x, weight, generator):
    expected = (x.float() @ weight.float()).to(x.dtype)
    rhs = weight.npu()

    def run(lhs):
        probe.reset_mock()
        result = op(lhs.npu(), rhs).cpu()
        probe.assert_called_once()
        return result

    batched = run(x)
    case = f"{op.__name__} shape={tuple(x.shape)} {x.dtype}"
    torch.testing.assert_close(batched, expected, rtol=0.01, atol=0.001, msg=lambda msg: f"{case}: {msg}")
    _assert_exact(run(x[:1]), batched[:1], context=f"{case} singleton")
    perm = torch.randperm(len(x), generator=generator)
    _assert_exact(run(x[perm]), batched[perm], context=f"{case} permutation")
    _check_mixed_batch(run, x, batched, context=f"{case} mixed batch")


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
        for op, probe, shape in ((torch.mm, mm, (32, 256)), (torch.matmul, matmul, (8, 16, 256))):
            x = torch.randn(shape, generator=generator).to(dtype)
            weight = torch.randn((shape[-1], 128), generator=generator).to(dtype)
            _check_matmul_case(op, probe, x, weight, generator)

        # Exercise both dispatch paths with the same wide projection, one decode token per request.
        wide = torch.Generator().manual_seed(42)
        x = torch.randn((129, 7168), generator=wide).to(dtype)
        weight = (torch.randn((x.shape[-1], 512), generator=wide) * x.shape[-1] ** -0.5).to(dtype)
        _check_matmul_case(torch.mm, mm, x, weight, wide)
        _check_matmul_case(torch.matmul, matmul, x.unsqueeze(1), weight, wide)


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
    case = (
        f"FIA {kwargs['input_layout']} {phase} {result.dtype} query={tuple(inputs[0].shape)} "
        f"kv={kwargs['actual_seq_lengths_kv']} kv_heads={kwargs['num_key_value_heads']}"
    )
    # Short causal prefixes expose BF16 rounding near zero. Batch and workspace comparisons stay exact.
    atol = 0.005 if result.dtype == torch.bfloat16 else 0.001
    torch.testing.assert_close(
        batched.float(),
        expected,
        rtol=0.01,
        atol=atol,
        msg=lambda msg: f"{case}: {msg}",
    )
    _assert_exact(_run_fia_with_workspace(inputs, kwargs, result, lse), batched, context=f"{case} workspace")

    # Compare complete requests. Reversing the token axis would also reverse tokens within each request.
    parts = batched.split(output_sizes)
    for order in ([0], [1], [1, 0]):
        inputs, kwargs = pack(order)
        actual, lse = torch_npu.npu_fused_infer_attention_score(*inputs, **kwargs)
        expected_order = torch.cat([parts[i] for i in order])
        _assert_exact(actual.cpu(), expected_order, context=f"{case} {order=}")
        with_workspace = _run_fia_with_workspace(inputs, kwargs, actual, lse)
        _assert_exact(with_workspace, expected_order, context=f"{case} {order=} workspace")
    max_error = (batched.float() - expected).abs().max()
    print(f"{case} max_abs_error={max_error:.6f} workspace and batch checks passed")


# FIA inputs and independent CPU references
def _check_bnsd_fia(dtype, query_len, generator, *, kv_len=512, heads=8, kv_heads=8):
    q, k, v = [
        torch.randn((2, length, count, 128), generator=generator).to(dtype).transpose(1, 2).contiguous()
        for length, count in ((query_len, heads), (kv_len, kv_heads), (kv_len, kv_heads))
    ]
    # Dense, unmasked attention lets each KV head serve its query group without copying the cache.
    grouped_q = q.reshape(2, kv_heads, -1, 128)
    expected = torch.nn.functional.scaled_dot_product_attention(grouped_q.float(), k.float(), v.float()).reshape_as(q)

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


def _check_tnd_decode(dtype, generator, *, lengths=(129, 201)):
    heads, dim, block_size = 8, 128, 128
    batch = len(lengths)
    blocks_per_request = (max(lengths) + block_size - 1) // block_size
    capacity = blocks_per_request * block_size
    q = torch.randn((batch, heads, dim), generator=generator).to(dtype)
    k, v = [torch.randn((batch, capacity, heads, dim), generator=generator).to(dtype) for _ in range(2)]
    expected = torch.cat(
        [_tnd_reference(q[i : i + 1], k[i, :length], v[i, :length], causal=False) for i, length in enumerate(lengths)]
    )
    cache = tuple(x.view(-1, block_size, heads * dim).npu() for x in (k, v))
    blocks = torch.arange(batch * blocks_per_request, dtype=torch.int32).view(batch, blocks_per_request)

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

    # With long KV, singleton and batched decode can both pass the FP32 check yet disagree in BF16.
    # Give each case a fixed input independent of the short cases and their execution order.
    _check_bnsd_fia(torch.bfloat16, 1, generator.manual_seed(42), kv_len=4096)
    _check_tnd_decode(torch.bfloat16, generator.manual_seed(42), lengths=(4089, 4089))
    _check_bnsd_fia(torch.bfloat16, 1, generator.manual_seed(42), kv_len=8192, heads=64, kv_heads=4)


# Registration changes process-wide torch functions and NPU dispatch tables.
def test_ascendc_batch_invariant_reductions():
    torch.multiprocessing.spawn(_check_reductions, nprocs=1)


def test_ascendc_batch_invariant_matmuls():
    torch.multiprocessing.spawn(_check_matmuls, nprocs=1)


def test_ascendc_batch_invariant_fia():
    torch.multiprocessing.spawn(_check_fia, nprocs=1)
