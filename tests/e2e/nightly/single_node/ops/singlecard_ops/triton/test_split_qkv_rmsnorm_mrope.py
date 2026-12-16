import gc
import importlib
from typing import TypedDict

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
    triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
    triton_split_qkv_rmsnorm_mrope,
    triton_split_qkv_rmsnorm_mrope_with_gate_out,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope

MROPE_CASES = [
    # Keep both rotary model shapes and pairwise shape/dtype/gate/layout coverage.
    (4096, 16, 2, 128, [24, 20, 20], torch.bfloat16, False, False),
    (4096, 16, 2, 128, [24, 20, 20], torch.bfloat16, True, True),
    (4096, 16, 2, 128, [24, 20, 20], torch.float16, True, False),
    (4096, 16, 2, 256, [11, 11, 10], torch.bfloat16, False, True),
    (4096, 16, 2, 256, [11, 11, 10], torch.float16, False, False),
    (4096, 16, 2, 256, [11, 11, 10], torch.float16, True, True),
    # Use the original small-head decode shape for the single-token boundary.
    (1, 2, 1, 128, [24, 20, 20], torch.bfloat16, False, False),
    (1, 2, 1, 128, [24, 20, 20], torch.bfloat16, True, True),
    (1, 16, 2, 128, [11, 11, 10], torch.float16, True, False),
]
EPS = [1e-6]
DEVICES = [f"npu:{0}"]


def _assert_qk_accuracy(actual: torch.Tensor, reference: torch.Tensor) -> None:
    """Apply the contribution guide to the output dtype, not the weight dtype."""
    assert actual.shape == reference.shape, "Q/K shape mismatch"
    assert actual.dtype == reference.dtype, "Q/K dtype mismatch"
    rtol, atol, max_abs = {
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[actual.dtype]
    actual, reference = actual.detach().cpu().double(), reference.detach().cpu().double()
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all(), "nonfinite Q/K"
    if not actual.numel():
        return
    error = (actual - reference).abs()
    passed = torch.count_nonzero(error <= atol + rtol * reference.abs()).item()
    assert 100 * passed >= 99 * actual.numel(), "fewer than 99% of Q/K elements within tolerance"
    assert error.max().item() <= max_abs, "Q/K maximum absolute error exceeded"


def _assert_copy_exact(actual: torch.Tensor, reference: torch.Tensor) -> None:
    """Compare copy outputs as bytes, retaining signed zero and other bit patterns."""
    assert actual.shape == reference.shape, "copy shape mismatch"
    assert actual.dtype == reference.dtype, "copy dtype mismatch"
    actual = actual.detach().cpu().contiguous().view(torch.uint8)
    reference = reference.detach().cpu().contiguous().view(torch.uint8)
    assert torch.equal(actual, reference), "copy bytes differ"


def apply_interleaved_rope(x: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
    """Apply interleaved MRoPE to 3D rotary embeddings.
    Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
    interleaved [THTHWHTHW...TT], preserving frequency continuity.
    """
    x_t = x[0].clone()
    x_t[..., 1 : mrope_section[1] * 3 : 3] = x[1, ..., 1 : mrope_section[1] * 3 : 3]
    x_t[..., 2 : mrope_section[2] * 3 : 3] = x[2, ..., 2 : mrope_section[2] * 3 : 3]
    return x_t


def rms_norm(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps,
    norm_bias=None,
):
    x = x.cpu()
    norm_weight = norm_weight.cpu()

    x = x.to(torch.float32)
    norm_weight = norm_weight.to(torch.float32).cpu()
    reciprocal_std = 1 / torch.sqrt(torch.mean(x**2, axis=-1, keepdims=True) + eps)
    out = x * reciprocal_std * norm_weight

    if norm_bias is not None:
        norm_bias = norm_bias.cpu().to(torch.float32)
        out = out + norm_bias

    return out


def naive_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
):
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size

    # split
    qkv = qkv.cpu()
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

    # norm
    q = rms_norm(q.reshape(-1, head_size), q_weight, eps, norm_bias=q_bias)
    k = rms_norm(k.reshape(-1, head_size), k_weight, eps, norm_bias=k_bias)

    # mrope
    rotary_dim = rope_dim
    num_tokens = qkv.shape[0]
    n_q_head = num_q_heads
    n_kv_head = num_kv_heads
    q_reshaped = q.view(num_tokens, n_q_head, head_size)
    k_reshaped = k.view(num_tokens, n_kv_head, head_size)
    cos_reshaped = cos.permute(1, 2, 0)
    sin_reshaped = sin.permute(1, 2, 0)
    half_rd = rotary_dim // 2

    for token_idx in range(num_tokens):
        token_cos = cos_reshaped[token_idx]
        token_sin = sin_reshaped[token_idx]

        cos_row = torch.zeros(half_rd, device=q.device, dtype=q.dtype)
        sin_row = torch.zeros(half_rd, device=q.device, dtype=q.dtype)

        t_end = mrope_section[0]
        h_end = t_end + mrope_section[1]

        if t_end > 0:
            cos_row[:t_end] = token_cos[:t_end, 0]
            sin_row[:t_end] = token_sin[:t_end, 0]

        if mrope_section[1] > 0:
            cos_row[t_end:h_end] = token_cos[t_end:h_end, 1]
            sin_row[t_end:h_end] = token_sin[t_end:h_end, 1]

        if mrope_section[2] > 0:
            w_start = h_end
            cos_row[w_start:half_rd] = token_cos[w_start:half_rd, 2]
            sin_row[w_start:half_rd] = token_sin[w_start:half_rd, 2]

        q_token = q_reshaped[token_idx]
        k_token = k_reshaped[token_idx]

        q1 = q_token[:, :half_rd]
        q2 = q_token[:, half_rd:rotary_dim]
        k1 = k_token[:, :half_rd]
        k2 = k_token[:, half_rd:rotary_dim]

        cos_half = cos_row.unsqueeze(0)
        sin_half = sin_row.unsqueeze(0)

        new_q1 = q1 * cos_half - q2 * sin_half
        new_q2 = q2 * cos_half + q1 * sin_half

        new_k1 = k1 * cos_half - k2 * sin_half
        new_k2 = k2 * cos_half + k1 * sin_half

        q_reshaped[token_idx, :, :rotary_dim] = torch.cat([new_q1, new_q2], dim=1)
        k_reshaped[token_idx, :, :rotary_dim] = torch.cat([new_k1, new_k2], dim=1)

    q_result = q_reshaped.view(num_tokens, -1)
    k_result = k_reshaped.view(num_tokens, -1)

    q = q_result.to(qkv.dtype)
    k = k_result.to(qkv.dtype)
    v = v.to(qkv.dtype)

    return q, k, v


def naive_split_qkv_rmsnorm_mrope_interleaved(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
):
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size

    # split
    qkv = qkv.cpu()
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

    # norm
    q = rms_norm(q.reshape(-1, head_size), q_weight, eps, norm_bias=q_bias)
    k = rms_norm(k.reshape(-1, head_size), k_weight, eps, norm_bias=k_bias)

    # mrope
    rotary_dim = rope_dim
    num_tokens = qkv.shape[0]
    n_q_head = num_q_heads
    n_kv_head = num_kv_heads
    q_reshaped = q.view(num_tokens, n_q_head, head_size)
    k_reshaped = k.view(num_tokens, n_kv_head, head_size)
    cos_reshaped = apply_interleaved_rope(cos, mrope_section)
    sin_reshaped = apply_interleaved_rope(sin, mrope_section)
    half_rd = rotary_dim // 2

    for token_idx in range(num_tokens):
        cos_row = cos_reshaped[token_idx]
        sin_row = sin_reshaped[token_idx]

        q_token = q_reshaped[token_idx]
        k_token = k_reshaped[token_idx]

        q1 = q_token[:, :half_rd]
        q2 = q_token[:, half_rd:rotary_dim]
        k1 = k_token[:, :half_rd]
        k2 = k_token[:, half_rd:rotary_dim]

        cos_half = cos_row.unsqueeze(0)
        sin_half = sin_row.unsqueeze(0)

        new_q1 = q1 * cos_half - q2 * sin_half
        new_q2 = q2 * cos_half + q1 * sin_half

        new_k1 = k1 * cos_half - k2 * sin_half
        new_k2 = k2 * cos_half + k1 * sin_half

        q_reshaped[token_idx, :, :rotary_dim] = torch.cat([new_q1, new_q2], dim=1)
        k_reshaped[token_idx, :, :rotary_dim] = torch.cat([new_k1, new_k2], dim=1)

    q_result = q_reshaped.view(num_tokens, -1)
    k_result = k_reshaped.view(num_tokens, -1)

    q = q_result.to(qkv.dtype)
    k = k_result.to(qkv.dtype)
    v = v.to(qkv.dtype)

    return q, k, v


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "num_tokens,num_q_heads,num_kv_heads,head_size,mrope_section,dtype,has_gate,is_interleaved",
    MROPE_CASES,
)
@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope(
    num_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    mrope_section: list[int],
    eps: float,
    dtype: torch.dtype,
    device: str,
    is_interleaved: bool,
    has_gate: bool,
):
    torch.set_default_device(device)
    rope_dim = 2 * sum(mrope_section)
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size

    # input tensor
    if has_gate:
        qkv = torch.randn(num_tokens, 2 * q_size + kv_size * 2, dtype=dtype, device=device)
    else:
        qkv = torch.randn(num_tokens, q_size + kv_size * 2, dtype=dtype, device=device)
    q_weight = torch.randn(head_size, dtype=dtype, device=device)
    k_weight = torch.randn(head_size, dtype=dtype, device=device)
    q_bias = None
    k_bias = None

    cos_sin = torch.randn(3, num_tokens, rope_dim, dtype=dtype, device=device)
    cos, sin = cos_sin.chunk(2, dim=-1)

    cos = cos.contiguous()
    sin = sin.contiguous()

    if has_gate:
        q_gate_data = qkv[:, : q_size * 2].view(-1, num_q_heads, head_size * 2)
        q_data, golden_gate = torch.chunk(q_gate_data, 2, dim=-1)
        golden_gate = golden_gate.reshape(-1, q_size)
        q_data = q_data.reshape(-1, q_size)
        k_data = qkv[:, 2 * q_size : 2 * q_size + kv_size]
        v_data = qkv[:, 2 * q_size + kv_size :]
        qkv_for_ref = torch.cat([q_data, k_data, v_data], dim=-1)
    else:
        qkv_for_ref = qkv

    if is_interleaved:
        golden_q, golden_k, golden_v = naive_split_qkv_rmsnorm_mrope_interleaved(
            qkv_for_ref.cpu(),
            q_weight.cpu(),
            q_bias,
            k_weight.cpu(),
            k_bias,
            cos.cpu(),
            sin.cpu(),
            num_q_heads,
            num_kv_heads,
            head_size,
            eps,
            mrope_section,
            rope_dim,
        )
    else:
        golden_q, golden_k, golden_v = naive_split_qkv_rmsnorm_mrope(
            qkv_for_ref.cpu(),
            q_weight.cpu(),
            q_bias,
            k_weight.cpu(),
            k_bias,
            cos.cpu(),
            sin.cpu(),
            num_q_heads,
            num_kv_heads,
            head_size,
            eps,
            mrope_section,
            rope_dim,
        )

    real_q, real_k, real_v, real_gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin=cos_sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=eps,
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        rope_dim=rope_dim,
        has_gate=has_gate,
    )

    _assert_qk_accuracy(real_q, golden_q)

    _assert_qk_accuracy(real_k, golden_k)

    _assert_copy_exact(real_v, golden_v)
    if has_gate:
        _assert_copy_exact(real_gate, golden_gate)
    else:
        _assert_copy_exact(real_gate, qkv.new_empty((num_tokens, 0)))

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.parametrize("rows", [0, 1, 32, 129])
@pytest.mark.parametrize("axes", [1, 3])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_q_heads", [2, 12])
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3/A5"
)
@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_with_positions(
    rows: int, axes: int, weight_dtype: torch.dtype, num_q_heads: int
) -> None:
    torch.manual_seed(17)
    cache = torch.randn(129, 64, dtype=torch.bfloat16, device="npu")
    # Model-runner buffers can have much larger axis strides than active rows.
    storage = torch.randint(-4, 140, (3, 2 * rows + 17), device="npu", dtype=torch.int64)
    positions = storage[:, : 2 * rows : 2] if axes == 3 else storage[0, : 2 * rows : 2]
    gathered = cache[positions.clamp(0, 128)]
    qkv = torch.randn(rows, (2 * num_q_heads + 2) * 256, dtype=torch.bfloat16, device="npu")
    qw, kw = [torch.randn(256, dtype=weight_dtype, device="npu") for _ in range(2)]
    expected = triton_split_qkv_rmsnorm_mrope(
        qkv,
        1 + qw,
        1 + kw,
        gathered if axes == 3 else gathered.repeat(3, 1, 1),
        num_q_heads=num_q_heads,
        num_kv_heads=1,
        head_size=256,
        eps=1e-6,
        mrope_section=[11, 11, 10],
        is_interleaved=True,
        rope_dim=64,
        has_gate=True,
    )
    actual = triton_split_qkv_rmsnorm_mrope(
        qkv,
        qw,
        kw,
        cache,
        positions=positions,
        num_q_heads=num_q_heads,
        num_kv_heads=1,
        head_size=256,
        eps=1e-6,
        mrope_section=[11, 11, 10],
        is_interleaved=True,
        rope_dim=64,
        has_gate=True,
    )
    for result, reference in zip(actual[:2], expected[:2]):
        _assert_qk_accuracy(result, reference)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    for result, reference in zip(actual[2:], expected[2:]):
        _assert_copy_exact(result, reference)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3/A5"
)
@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_positions_replay() -> None:
    rows = 32
    qkv = torch.randn(rows, 1536, dtype=torch.bfloat16, device="npu")
    main_weight = torch.randn(256, dtype=torch.bfloat16, device="npu")
    cache = torch.randn(129, 64, dtype=torch.bfloat16, device="npu")
    positions = torch.zeros(3, rows + 7, dtype=torch.int64, device="npu")[:, :rows]

    def run():
        main = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
            qkv, main_weight, main_weight, cache, 2, 1, 256, 1e-6, [11, 11, 10], True, 64, None, None, True, positions
        )
        return main

    for _ in range(3):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    for offset in [-3, 37, 135]:
        positions.copy_(torch.arange(3 * rows, device="npu").reshape(3, rows) + offset)
        qkv.mul_(0.875)
        graph.replay()
        expected = run()
        for actual, reference in zip(captured[:2], expected[:2]):
            _assert_qk_accuracy(actual, reference)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        for actual, reference in zip(captured[2:], expected[2:]):
            _assert_copy_exact(actual, reference)


@pytest.mark.parametrize("direct", [False, True], ids=["legacy", "direct"])
@pytest.mark.parametrize(
    "block_m,heads,tokens", [(2, (24, 4), 1961), (4, (6, 1), 1961), (4, (6, 1), 2001), (4, (6, 1), 2041)]
)
@torch.inference_mode()
def test_adaptive_routes_and_remainders(monkeypatch, direct, block_m, heads, tokens):
    """Observe natural product launches, then compare all outputs to the CPU reference."""
    op = importlib.import_module("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope")
    from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num

    if get_vectorcore_num() != 40 or get_ub_size_bytes() is None:
        pytest.skip("adaptive regression requires a qualified 40-vector-core device")
    hq, hkv = heads
    d, r = 256, 64
    qsize, kvsize = hq * d, hkv * d
    qkv = torch.randn(tokens, 2 * qsize + 2 * kvsize, dtype=torch.bfloat16, device="npu:0")
    qw, kw = [torch.randn(d, dtype=qkv.dtype, device=qkv.device) for _ in range(2)]
    coeff = torch.randn(3, tokens, r, dtype=qkv.dtype, device=qkv.device)
    positions = None
    if direct:
        cache = torch.randn(tokens + 7, r, dtype=qkv.dtype, device=qkv.device)
        positions = torch.arange(tokens, dtype=torch.int64, device=qkv.device).repeat(3, 1)
        coeff = cache[positions].contiguous()
        runtime_coeff = cache
        ref_qw, ref_kw = (qw + 1).to(qw.dtype), (kw + 1).to(kw.dtype)
    else:
        runtime_coeff = coeff
        ref_qw, ref_kw = qw, kw
    q, gate = qkv[:, : 2 * qsize].reshape(tokens, hq, 2, d).unbind(2)
    packed = torch.cat((q.reshape(tokens, qsize), qkv[:, 2 * qsize :]), dim=-1)
    cos, sin = coeff.chunk(2, dim=-1)
    golden = naive_split_qkv_rmsnorm_mrope_interleaved(
        packed.cpu(),
        ref_qw.cpu(),
        None,
        ref_kw.cpu(),
        None,
        cos.cpu().contiguous(),
        sin.cpu().contiguous(),
        hq,
        hkv,
        d,
        1e-6,
        [11, 11, 10],
        r,
    )
    launches = []
    original = op._M2_KERNEL

    class ObserveLaunch:
        def __getitem__(self, grid):
            launch = original[grid]

            def observe(*args, **kwargs):
                # BLOCK_M is the wrapper's final positional launch argument.
                launches.append((args[-1], kwargs["HEAD_GROUPED"]))
                return launch(*args, **kwargs)

            return observe

    monkeypatch.setattr(op, "_M2_KERNEL", ObserveLaunch())
    actual = op.triton_split_qkv_rmsnorm_mrope(
        qkv,
        qw,
        kw,
        runtime_coeff,
        hq,
        hkv,
        d,
        1e-6,
        [11, 11, 10],
        True,
        rope_dim=r,
        has_gate=True,
        positions=positions,
    )
    assert launches == [(block_m, False)]
    assert (tokens // 40) % block_m != 0  # The smallest partition executes the single-row tail.
    for result, reference in zip(actual[:2], golden[:2]):
        _assert_qk_accuracy(result, reference)
    _assert_copy_exact(actual[2], golden[2])
    _assert_copy_exact(actual[3], gate.reshape(tokens, qsize))


class _GateGeometry(TypedDict):
    num_q_heads: int
    num_kv_heads: int
    head_size: int
    eps: float
    mrope_section: list[int]
    is_interleaved: bool
    rope_dim: int


def _gate_case(rows):
    torch.manual_seed(23)
    heads, kv_heads, width = 12, 1, 256
    qkv = torch.randn(rows, (2 * heads + 2 * kv_heads) * width, dtype=torch.bfloat16, device="npu")
    weights = [torch.randn(width, dtype=torch.bfloat16, device="npu") for _ in range(2)]
    cache = torch.randn(129, 64, dtype=torch.bfloat16, device="npu")
    storage = torch.arange(3 * (rows + 7), dtype=torch.int64, device="npu").reshape(3, rows + 7)
    storage.sub_(3)
    positions = storage[:, :rows]
    gathered = cache[positions.clamp(0, cache.shape[0] - 1)]
    geometry: _GateGeometry = dict(
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        head_size=width,
        eps=1e-6,
        mrope_section=[11, 11, 10],
        is_interleaved=True,
        rope_dim=64,
    )
    expected = triton_split_qkv_rmsnorm_mrope(qkv, weights[0] + 1, weights[1] + 1, gathered, has_gate=True, **geometry)
    gate = torch.empty(rows, heads * width, dtype=qkv.dtype, device=qkv.device)
    return qkv, weights, cache, positions, gathered, geometry, expected, gate


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3/A5"
)
@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@pytest.mark.parametrize("rows, direct_positions", [(0, False), (1, True), (32, False), (129, True), (3584, True)])
@torch.inference_mode()
def test_split_qkv_gate_out_and_unit_weight_offset(rows, direct_positions):
    qkv, weights, cache, positions, gathered, geometry, expected, gate = _gate_case(rows)
    actual = triton_split_qkv_rmsnorm_mrope_with_gate_out(
        qkv,
        weights[0],
        weights[1],
        cache if direct_positions else gathered,
        gate,
        positions=positions if direct_positions else None,
        weight_offset=1.0,
        **geometry,
    )
    for result, reference in zip((*actual, gate), expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3/A5"
)
@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@pytest.mark.parametrize("rows, separate", [(1, False), (32, True), (129, False), (1, True)])
@torch.inference_mode()
def test_joint_indexer_qk_and_payload(rows, separate):
    qkv, weights, cache, positions, gathered, geometry, expected, gate = _gate_case(rows)
    index_heads, dim = 4, 128
    index = torch.randn(rows, index_heads + 1, dim, dtype=qkv.dtype, device=qkv.device)
    weight = torch.randn(dim, dtype=qkv.dtype, device=qkv.device) * 0.05
    index_q = triton_qsa_rmsnorm_mrope(
        index[:, :-1].contiguous(), weight, gathered, geometry["eps"], geometry["mrope_section"], geometry["rope_dim"]
    )
    index_k = index[:, -1:].contiguous()
    payload = torch.cat((index_k.flatten(1).view(torch.int32), positions.T.int()), dim=1)
    geometry.pop("is_interleaved")
    projection = index.flatten(1)
    q, kv, actual_q, actual_k, actual_payload = triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
        projection=qkv if separate else torch.cat((qkv, projection), dim=1),
        index_projection=projection if separate else None,
        q_weight=weights[0],
        k_weight=weights[1],
        index_q_weight=weight,
        cos_sin=cache,
        positions=positions,
        gate_output=gate,
        index_num_q_heads=index_heads,
        index_head_size=dim,
        index_eps=geometry["eps"],
        **geometry,
    )
    for result, reference in zip((q, kv[:, 0], kv[:, 1], gate), expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    torch.testing.assert_close(actual_q, index_q, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(actual_k, index_k, rtol=0, atol=0)
    torch.testing.assert_close(actual_payload, payload, rtol=0, atol=0)
