import gc

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.rotary_embedding import AscendMRotaryEmbedding
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
    triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
    triton_split_qkv_rmsnorm_mrope,
    triton_split_qkv_rmsnorm_mrope_with_gate_out,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
from vllm_ascend.patch.worker.mrope_utils import can_use_fused_mrope

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)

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
DTYPES = [torch.bfloat16, torch.float16]
DEVICES = ["npu:0"]
DEFAULT_ATOL = 1e-2
DEFAULT_RTOL = 1e-2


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

    torch.testing.assert_close(real_q.cpu(), golden_q.cpu(), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    torch.testing.assert_close(real_k.cpu(), golden_k.cpu(), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    torch.testing.assert_close(real_v.cpu(), golden_v.cpu(), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    if has_gate:
        torch.testing.assert_close(real_gate.cpu(), golden_gate.cpu(), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Inline cos/sin (positions + inv_freq) tests
# ---------------------------------------------------------------------------

# Model-like configs mirroring the real inline MRoPE call sites:
# - qwen35: Qwen3.5-35B-A3B text attention, 16q/2kv, head_size 256, gate
#   output, interleaved sections [11,11,10], partial rope 64, zero-centered
#   weights (rms_weight_offset=1.0).
# - qwen38_24q / qwen38_tp3: Qwen3.8 Flash Next's 24 query heads globally,
#   including the 3-query-head local tile at TP=8.
# - qwen3vl: Qwen3-VL-32B text attention, 64q/8kv, head_size 128, full rope
#   128, interleaved sections [24,20,20], plain weights.
# - partial_small: small partial-rope shape exercising kv_head_tile == 1.
INLINE_CONFIGS = [
    ("qwen35", 16, 2, 256, [11, 11, 10], True, 1.0, 64),
    ("qwen38_24q", 24, 2, 256, [11, 11, 10], True, 1.0, 64),
    ("qwen38_tp3", 3, 2, 256, [11, 11, 10], True, 1.0, 64),
    ("qwen3vl", 64, 8, 128, [24, 20, 20], False, 0.0, 128),
    ("partial_small", 2, 1, 256, [24, 20, 20], False, 0.0, 128),
]
INLINE_NUM_TOKENS = [1, 40, 512, 4096]
ROPE_THETA = 10000000.0
MAX_POSITION_ID = 4096


@pytest.mark.parametrize("scaling_factor", [None, 2.0], ids=["default", "yarn"])
def test_inline_cos_sin_model_inputs(scaling_factor: float | None):
    with set_current_vllm_config(VllmConfig()), torch.device("cpu"):
        rotary_emb = AscendMRotaryEmbedding(
            head_size=128,
            rotary_dim=64,
            max_position_embeddings=128,
            base=ROPE_THETA,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[11, 11, 10],
            scaling_factor=scaling_factor,
        )
        qkv = torch.empty(4, 128, dtype=torch.bfloat16)
        text_positions = torch.arange(4)
        multi_axis_positions = torch.arange(12).reshape(3, 4)

    assert rotary_emb.inv_freq.dtype == torch.float32
    for positions in (text_positions, multi_axis_positions):
        assert can_use_fused_mrope(rotary_emb, 1, 1, positions, qkv)
        phase = positions[..., None].float() * rotary_emb.inv_freq
        generated = torch.cat((phase.cos(), phase.sin()), dim=-1) * rotary_emb.mscale
        torch.testing.assert_close(generated.to(qkv), rotary_emb.cos_sin_cache[positions], atol=0, rtol=0)


@pytest.mark.parametrize("num_q_heads", [24, 3], ids=["global_q_heads", "tp8_local_q_heads"])
def test_inline_cos_sin_accepts_non_power_of_two_query_heads(num_q_heads: int):
    with set_current_vllm_config(VllmConfig()), torch.device("cpu"):
        rotary_emb = AscendMRotaryEmbedding(
            head_size=256,
            rotary_dim=64,
            max_position_embeddings=128,
            base=ROPE_THETA,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[11, 11, 10],
        )
        num_kv_heads = 2
        qkv = torch.empty(1, (num_q_heads + 2 * num_kv_heads) * 256, dtype=torch.bfloat16)
        positions = torch.zeros(1, dtype=torch.int64)

    assert can_use_fused_mrope(rotary_emb, num_kv_heads, num_q_heads, positions, qkv)


def make_mrope_inv_freq(rope_dim: int, device: str) -> torch.Tensor:
    """fp32 contiguous inv_freq of length rope_dim // 2, as registered by the model."""
    return (
        1.0 / (ROPE_THETA ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    ).contiguous()


def make_inline_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin planes [3, num_tokens, rope_dim // 2] computed from positions."""
    freqs = positions.to(torch.float32)[:, :, None] * inv_freq[None, None, :]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _run_inline_case(
    cfg: tuple,
    num_tokens: int,
    dtype: torch.dtype,
    device: str,
    has_bias: bool,
    is_interleaved: bool,
    positions: torch.Tensor | None = None,
) -> dict:
    """Build inputs, run the inline and cached paths, and compute the golden.

    The golden cos/sin are derived from positions/inv_freq exactly like the
    model does (outer product, rounded to the qkv dtype), and the golden
    weights carry rms_weight_offset pre-applied in the weight dtype, matching
    the cached cos/sin call sites of the old baseline.
    """
    torch.manual_seed(0)
    _, num_q_heads, num_kv_heads, head_size, mrope_section, has_gate, rms_weight_offset, rope_dim = cfg
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    gate_size = q_size if has_gate else 0
    eps = EPS[0]

    qkv = torch.randn(num_tokens, q_size + gate_size + 2 * kv_size, dtype=dtype, device=device)
    q_weight = torch.randn(head_size, dtype=dtype, device=device)
    k_weight = torch.randn(head_size, dtype=dtype, device=device)
    q_bias = 0.1 * torch.randn(head_size, dtype=dtype, device=device) if has_bias else None
    k_bias = 0.1 * torch.randn(head_size, dtype=dtype, device=device) if has_bias else None
    if positions is None:
        positions = torch.randint(0, MAX_POSITION_ID, (3, num_tokens), dtype=torch.int64, device=device)
    positions_ref = positions.contiguous()
    inv_freq = make_mrope_inv_freq(rope_dim, device)
    cos, sin = make_inline_cos_sin(positions_ref, inv_freq, dtype)
    cos_sin_cache = torch.cat([cos, sin], dim=-1)

    q_weight_ref = (q_weight.float() + rms_weight_offset).to(dtype) if rms_weight_offset != 0.0 else q_weight
    k_weight_ref = (k_weight.float() + rms_weight_offset).to(dtype) if rms_weight_offset != 0.0 else k_weight

    if has_gate:
        q_gate_data = qkv[:, : q_size * 2].view(-1, num_q_heads, head_size * 2)
        q_data, golden_gate = torch.chunk(q_gate_data, 2, dim=-1)
        golden_gate = golden_gate.reshape(-1, q_size)
        q_data = q_data.reshape(-1, q_size)
        k_data = qkv[:, 2 * q_size : 2 * q_size + kv_size]
        v_data = qkv[:, 2 * q_size + kv_size :]
        qkv_for_ref = torch.cat([q_data, k_data, v_data], dim=-1)
    else:
        golden_gate = None
        qkv_for_ref = qkv

    naive_fn = naive_split_qkv_rmsnorm_mrope_interleaved if is_interleaved else naive_split_qkv_rmsnorm_mrope
    golden_q, golden_k, golden_v = naive_fn(
        qkv_for_ref.cpu(),
        q_weight_ref.cpu(),
        q_bias.cpu() if has_bias else None,
        k_weight_ref.cpu(),
        k_bias.cpu() if has_bias else None,
        cos.cpu(),
        sin.cpu(),
        num_q_heads,
        num_kv_heads,
        head_size,
        eps,
        mrope_section,
        rope_dim,
    )

    op = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope
    common = dict(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=eps,
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        rope_dim=rope_dim,
        q_bias=q_bias,
        k_bias=k_bias,
        has_gate=has_gate,
    )
    inline_out = op(
        cos_sin=None,
        positions=positions,
        inv_freq=inv_freq,
        weight_offset=rms_weight_offset,
        **common,
    )
    cache_out = op(
        cos_sin=cos_sin_cache,
        **(common | {"q_weight": q_weight_ref, "k_weight": k_weight_ref}),
    )

    return dict(
        golden=(golden_q, golden_k, golden_v, golden_gate),
        inline=inline_out,
        cache=cache_out,
    )


def _assert_inline_qk_accuracy(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert actual.shape == expected.shape, f"{name}: shape mismatch"
    assert actual.dtype == expected.dtype, f"{name}: dtype mismatch"
    # Per-dtype limits from the Triton contribution guide's reference accuracy criteria.
    tolerance, max_abs_error = {
        torch.float16: (2**-9, 0.1),
        torch.bfloat16: (2**-6, 1.0),
    }[actual.dtype]
    expected = expected.float()
    error = (actual.cpu().float() - expected).abs()
    passing = torch.count_nonzero(error <= tolerance + tolerance * expected.abs()).item()
    assert passing * 100 >= 99 * expected.numel(), f"{name}: only {passing}/{expected.numel()} elements pass"
    worst_error = error.max().item()
    assert worst_error <= max_abs_error, f"{name}: maximum absolute error {worst_error} exceeds {max_abs_error}"


def _assert_inline_case(result: dict, has_gate: bool) -> None:
    golden_q, golden_k, golden_v, golden_gate = result["golden"]
    real_q, real_k, real_v, real_gate = result["inline"]
    _assert_inline_qk_accuracy(real_q, golden_q, "Q")
    _assert_inline_qk_accuracy(real_k, golden_k, "K")
    torch.testing.assert_close(real_v.cpu(), golden_v, atol=0, rtol=0)
    if has_gate:
        torch.testing.assert_close(real_gate.cpu(), golden_gate.cpu(), atol=0, rtol=0)
    # P0 numerics: the inline path must be bit-exact with the cached cos/sin path
    cache_q, cache_k, cache_v, cache_gate = result["cache"]
    assert torch.equal(real_q, cache_q)
    assert torch.equal(real_k, cache_k)
    assert torch.equal(real_v, cache_v)
    if has_gate:
        assert torch.equal(real_gate, cache_gate)


@pytest.mark.parametrize("num_tokens", INLINE_NUM_TOKENS)
@pytest.mark.parametrize("inline_cfg", INLINE_CONFIGS, ids=[cfg[0] for cfg in INLINE_CONFIGS])
@pytest.mark.parametrize("is_interleaved", [True, False])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_inline_cos_sin(
    num_tokens: int,
    inline_cfg: tuple,
    is_interleaved: bool,
    has_bias: bool,
    dtype: torch.dtype,
    device: str,
):
    result = _run_inline_case(inline_cfg, num_tokens, dtype, device, has_bias, is_interleaved)
    _assert_inline_case(result, has_gate=inline_cfg[5])
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.parametrize(
    "case",
    ["strided_tokens", "strided_planes", "expanded_planes", "int32"],
)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_inline_cos_sin_positions_layout(case: str, device: str):
    """Non-contiguous and int32 positions must match the contiguous int64 path."""
    torch.manual_seed(0)
    cfg = INLINE_CONFIGS[0]
    num_tokens = 64
    positions_ref = torch.randint(0, MAX_POSITION_ID, (3, num_tokens), dtype=torch.int64, device=device)
    if case == "strided_tokens":
        # [3, 2T] contiguous tensor viewed at even columns: strides (2T, 2)
        wide = torch.zeros(3, 2 * num_tokens, dtype=torch.int64, device=device)
        wide[:, ::2] = positions_ref
        positions = wide[:, ::2]
    elif case == "strided_planes":
        # transposed storage: [3, T] view with strides (1, 3)
        planes = torch.zeros(num_tokens, 3, dtype=torch.int64, device=device)
        planes.copy_(positions_ref.t())
        positions = planes.t()
    elif case == "expanded_planes":
        positions = positions_ref[:1].expand(3, -1)
    else:
        positions = positions_ref.to(torch.int32)
    result = _run_inline_case(
        cfg,
        num_tokens,
        torch.bfloat16,
        device,
        has_bias=False,
        is_interleaved=True,
        positions=positions,
    )
    _assert_inline_case(result, has_gate=cfg[5])
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_inline_cos_sin_core_boundary(device: str):
    """Token counts around the per-core token budget (uneven core loads)."""
    cfg = INLINE_CONFIGS[0]
    core_num = get_vectorcore_num()
    for num_tokens in (core_num - 1, core_num, core_num + 1, 2 * core_num + 1):
        result = _run_inline_case(cfg, num_tokens, torch.bfloat16, device, has_bias=False, is_interleaved=True)
        _assert_inline_case(result, has_gate=cfg[5])
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "inline_cfg,scaling_factor",
    [
        pytest.param(INLINE_CONFIGS[0], None, id="qwen35-default"),
        pytest.param(INLINE_CONFIGS[0], 2.0, id="qwen35-yarn"),
        pytest.param(INLINE_CONFIGS[3], 2.0, id="qwen3vl-yarn"),
    ],
)
@pytest.mark.parametrize("axes", [1, 3])
@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_inline_cos_sin_long_positions(
    device: str, inline_cfg: tuple, scaling_factor: float | None, axes: int, record_property
) -> None:
    """Compare inline MRoPE with model cache rows in eager and ACLGraph."""
    torch.manual_seed(0)
    _, num_q_heads, num_kv_heads, head_size, mrope_section, has_gate, rms_weight_offset, rope_dim = inline_cfg
    context_length = 262_144  # Qwen3.5-35B-A3B max_position_embeddings.
    num_tokens = 1024 if scaling_factor is not None else 8
    dtype = torch.bfloat16
    with set_current_vllm_config(VllmConfig()), torch.device("cpu"):
        rotary_emb = AscendMRotaryEmbedding(
            head_size=head_size,
            rotary_dim=rope_dim,
            max_position_embeddings=context_length,
            base=ROPE_THETA,
            is_neox_style=True,
            dtype=dtype,
            mrope_section=mrope_section,
            mrope_interleaved=True,
            positions_factor=1,
            scaling_factor=scaling_factor,
        )
    rotary_emb.to(device=device)

    width = ((2 if has_gate else 1) * num_q_heads + 2 * num_kv_heads) * head_size
    qkv = torch.randn(num_tokens, width, dtype=dtype, device=device)
    q_weight = torch.randn(head_size, dtype=dtype, device=device)
    k_weight = torch.randn(head_size, dtype=dtype, device=device)
    cache_rows = rotary_emb.cos_sin_cache.shape[0]
    if scaling_factor is None:
        offsets = torch.arange(1, axes * num_tokens + 1, dtype=torch.int64)
        if axes == 3:
            offsets = offsets.reshape(3, num_tokens)
    else:
        # Sample the full YaRN range and adjacent rows near the end of the cache.
        tail_rows = 256
        offsets = torch.cat(
            (
                torch.arange(1, tail_rows + 1),
                torch.linspace(tail_rows + 1, cache_rows - 1024, num_tokens - tail_rows, dtype=torch.float64).long(),
            )
        )
        if axes == 3:
            offsets = offsets + torch.arange(axes).unsqueeze(1)
    offsets = offsets.to(device=device)
    positions = cache_rows - 257 - offsets
    assert can_use_fused_mrope(rotary_emb, num_kv_heads, num_q_heads, positions, qkv)

    common = dict(
        qkv=qkv,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=EPS[0],
        mrope_section=mrope_section,
        is_interleaved=rotary_emb.mrope_interleaved,
        rope_dim=rope_dim,
        has_gate=has_gate,
    )
    op = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope

    def run_inline():
        return op(
            q_weight=rms_weight_offset + q_weight,
            k_weight=rms_weight_offset + k_weight,
            cos_sin=None,
            positions=positions,
            inv_freq=rotary_emb.inv_freq,
            cos_sin_scale=rotary_emb.mscale,
            **common,
        )

    def assert_matches_cache(inline_out, phase):
        cache_positions = positions if axes == 3 else positions.expand(3, -1)
        cached_out = op(
            q_weight=rms_weight_offset + q_weight,
            k_weight=rms_weight_offset + k_weight,
            cos_sin=rotary_emb.cos_sin_cache[cache_positions].to(qkv),
            **common,
        )
        for name, actual, expected in zip(("q", "k"), inline_out[:2], cached_out[:2]):
            if scaling_factor is None:
                torch.testing.assert_close(actual, expected, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
                continue

            error = (actual.cpu().float() - expected.cpu().float()).abs()
            mismatch_ratio = torch.count_nonzero(error).item() / error.numel()
            max_abs_error = error.max().item()
            record_property(f"{phase}_{name}_mismatch_ratio", mismatch_ratio)
            record_property(f"{phase}_{name}_max_abs_error", max_abs_error)
            # Allow sparse BF16 rounding differences seen in the 910B3 probe.
            # The limits leave headroom above the observed rate and max error.
            assert mismatch_ratio <= 5e-5, f"{phase} {name}: mismatch ratio {mismatch_ratio:.6g} exceeds 5e-5"
            assert max_abs_error <= 0.0625, f"{phase} {name}: max error {max_abs_error} exceeds 0.0625"
        for actual, expected in zip(inline_out[2:], cached_out[2:]):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    assert_matches_cache(run_inline(), "eager")
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run_inline()
    for distance in (129, 0):
        # Preserve the captured storage. The final replay includes the last cache row.
        positions.copy_(cache_rows - distance - offsets)
        graph.replay()
        torch.npu.synchronize()
        assert_matches_cache(captured, f"replay_{distance}")
    graph.reset()


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_inline_cos_sin_empty(device: str):
    """num_tokens == 0 early-returns empty outputs on both cos/sin paths."""
    _, num_q_heads, num_kv_heads, head_size, mrope_section, has_gate, rms_weight_offset, rope_dim = INLINE_CONFIGS[0]
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    gate_size = q_size if has_gate else 0
    width = q_size + gate_size + 2 * kv_size
    qkv = torch.randn(0, width, dtype=torch.bfloat16, device=device)
    q_weight = torch.randn(head_size, dtype=torch.bfloat16, device=device)
    k_weight = torch.randn(head_size, dtype=torch.bfloat16, device=device)
    positions = torch.zeros(3, 0, dtype=torch.int64, device=device)
    inv_freq = make_mrope_inv_freq(rope_dim, device)
    cos_sin = torch.randn(3, 0, rope_dim, dtype=torch.bfloat16, device=device)
    op = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope
    common = dict(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=EPS[0],
        mrope_section=mrope_section,
        is_interleaved=True,
        rope_dim=rope_dim,
        has_gate=has_gate,
    )
    q_i, k_i, v_i, g_i = op(cos_sin=None, positions=positions, inv_freq=inv_freq, **common)
    q_c, k_c, v_c, g_c = op(cos_sin=cos_sin, **common)
    assert q_i.shape == q_c.shape == (0, q_size)
    assert k_i.shape == k_c.shape == (0, kv_size)
    assert v_i.shape == v_c.shape == (0, kv_size)
    assert g_i.shape == g_c.shape == (0, gate_size)

    with pytest.raises(ValueError, match="positions must have shape"):
        op(cos_sin=None, positions=positions[:2], inv_freq=inv_freq, **common)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_mrope_inline_cos_sin_invalid_args(device: str):
    """Host-side validation of the inline arguments (no kernel launch)."""
    _, num_q_heads, num_kv_heads, head_size, mrope_section, _, _, rope_dim = INLINE_CONFIGS[4]
    num_tokens = 4
    qkv = torch.randn(
        num_tokens, num_q_heads * head_size + num_kv_heads * head_size * 2, dtype=torch.bfloat16, device=device
    )
    q_weight = torch.randn(head_size, dtype=torch.bfloat16, device=device)
    k_weight = torch.randn(head_size, dtype=torch.bfloat16, device=device)
    op = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope
    base = dict(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=EPS[0],
        mrope_section=mrope_section,
        is_interleaved=False,
        rope_dim=rope_dim,
        has_gate=False,
    )
    good_pos = torch.randint(0, 16, (3, num_tokens), dtype=torch.int64, device=device)
    good_inv = make_mrope_inv_freq(rope_dim, device)
    cos_sin = torch.randn(3, num_tokens, rope_dim, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError):
        op(cos_sin=cos_sin, positions=good_pos, inv_freq=good_inv, **base)
    with pytest.raises(ValueError):
        op(cos_sin=None, positions=good_pos, **base)
    with pytest.raises(ValueError):
        op(cos_sin=None, inv_freq=good_inv, **base)
    with pytest.raises(ValueError):
        op(cos_sin=None, positions=good_pos[:2], inv_freq=good_inv, **base)
    with pytest.raises(ValueError):
        op(cos_sin=None, positions=good_pos[:, : num_tokens - 1], inv_freq=good_inv, **base)
    with pytest.raises(ValueError):
        op(cos_sin=None, positions=good_pos.to(torch.float32), inv_freq=good_inv, **base)
    with pytest.raises(ValueError):
        op(cos_sin=None, positions=good_pos, inv_freq=good_inv[:-1], **base)
    with pytest.raises(ValueError, match="on the same device"):
        op(cos_sin=None, positions=good_pos, inv_freq=make_mrope_inv_freq(rope_dim, "cpu"), **base)
    with pytest.raises(ValueError, match="contiguous float32"):
        op(cos_sin=None, positions=good_pos, inv_freq=good_inv.to(torch.bfloat16), **base)
    with pytest.raises(ValueError, match="contiguous float32"):
        op(cos_sin=None, positions=good_pos, inv_freq=good_inv.repeat(2)[::2], **base)
    with pytest.raises(ValueError, match="q_weight must be contiguous"):
        op(cos_sin=None, positions=good_pos, inv_freq=good_inv, **(base | {"q_weight": q_weight.repeat(2)[::2]}))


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
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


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
        for actual, reference in zip(captured, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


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
    geometry = dict(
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
