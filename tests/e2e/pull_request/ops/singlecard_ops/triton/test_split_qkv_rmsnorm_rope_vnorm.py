import gc

import numpy as np
import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType

MAX_POSITION_EMBEDDINGS = [262144]
QKV_CASES = [
    # Cover decode/prefill, both head sizes and Q/KV ratios 2, 4 and 8 in both bias modes.
    (1, 4, 1, 512, 512),
    (10240, 16, 8, 256, 256),
    (10240, 8, 1, 512, 512),
]
EPS = [1e-6]
DTYPES = [torch.bfloat16]
SEEDS = [0]
DEVICES = [f"npu:{0}"]
DEFAULT_ATOL = 5e-2
DEFAULT_RTOL = 5e-3


def custom_rope(q, k, sin, cos):
    rotary_dim = sin.shape[-1]
    sin = sin.to(torch.float32)
    cos = cos.to(torch.float32)
    q_rot = q[..., :rotary_dim]
    k_rot = k[..., :rotary_dim]
    q_pass = q[..., rotary_dim:]
    k_pass = k[..., rotary_dim:]

    x1 = q_rot[..., : rotary_dim // 2]
    x2 = q_rot[..., rotary_dim // 2 :]
    cat_x = torch.cat([-x2, x1], axis=-1)
    mul1 = cat_x * sin
    mul2 = q_rot * cos
    q_rot = mul1 + mul2
    res1 = torch.cat([q_rot, q_pass], dim=-1)

    x1 = k_rot[..., : rotary_dim // 2]
    x2 = k_rot[..., rotary_dim // 2 :]
    cat_x = torch.cat([-x2, x1], axis=-1)
    mul1 = cat_x * sin
    mul2 = k_rot * cos
    k_rot = mul1 + mul2
    res2 = torch.cat([k_rot, k_pass], dim=-1)
    return res1, res2


def rms_norm(
    input,
    norm_weight,
    eps,
    norm_bias=None,
):
    input = input.to(torch.float32)
    norm_weight = norm_weight.to(torch.float32)
    reciprocal_std = 1 / torch.sqrt(torch.mean(input**2, axis=-1, keepdims=True) + eps)
    out = input * reciprocal_std * norm_weight
    if norm_bias is not None:
        norm_bias = norm_bias.to(torch.float32)
        out = out + norm_bias
    return out


def v_rms_norm(v, num_tokens, head_size, eps):
    """Reference for the weight-less per-head V norm the kernel applies.

    Matches `RMSNorm(head_dim, has_weight=False)`, i.e. the same reduction as
    the q/k norm with a unit scale.
    """
    ones = torch.ones(head_size, dtype=torch.float32, device="cpu")
    return rms_norm(v.reshape(-1, head_size), ones, eps).reshape(num_tokens, -1)


# PR #15332 enables this fusion on A2/A3; A5 keeps the unfused path.
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3; A5 keeps the unfused path",
)
@pytest.mark.parametrize("max_position_embeddings", MAX_POSITION_EMBEDDINGS)
@pytest.mark.parametrize(
    "num_tokens,num_q_heads,num_kv_heads,head_size,rope_dim",
    QKV_CASES + [(1024, 4, 2, 256, 256)],
)
@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_rope_vnorm(
    max_position_embeddings, num_tokens, num_q_heads, num_kv_heads, head_size, eps, dtype, seed, device, rope_dim
):
    torch.manual_seed(seed)
    torch.set_default_device(device)

    q_hidden_size = num_q_heads * head_size
    kv_hidden_size = num_kv_heads * head_size

    qkv = torch.randn(num_tokens, q_hidden_size + kv_hidden_size * 2, dtype=dtype, device=device)
    q_weight = torch.randn(head_size, dtype=dtype, device=device)
    k_weight = torch.randn(head_size, dtype=dtype, device=device)
    cos_sin_cache = torch.from_numpy(np.random.uniform(0, 1, [max_position_embeddings, rope_dim])).to(dtype).npu()
    positions = torch.randint(low=0, high=max_position_embeddings, size=(num_tokens,), dtype=torch.int64, device=device)
    # fused kernel
    q, k, v = DeviceOperator.split_qkv_rmsnorm_rope_vnorm(
        input=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        q_hidden_size=q_hidden_size,
        kv_hidden_size=kv_hidden_size,
        head_dim=head_size,
        eps=eps,
        q_bias=None,
        k_bias=None,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
    )

    cos, sin = cos_sin_cache.index_select(0, positions).view(num_tokens, 2, -1).repeat(1, 1, 2).chunk(2, dim=-2)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    # split
    _q, _k, _v = qkv.cpu().split([q_hidden_size, kv_hidden_size, kv_hidden_size], dim=-1)
    # norm
    _q = rms_norm(_q.reshape(-1, head_size), q_weight.cpu(), eps)
    _k = rms_norm(_k.reshape(-1, head_size), k_weight.cpu(), eps)
    _q = _q.reshape(num_tokens, 1, -1, head_size)
    _k = _k.reshape(num_tokens, 1, -1, head_size)
    # v is normalized per head without a learnable scale and is not roped
    v_gold = v_rms_norm(_v, num_tokens, head_size, eps)

    # rope
    q_gold, k_gold = custom_rope(_q, _k, sin.cpu(), cos.cpu())
    q_gold = q_gold.reshape(num_tokens, -1)
    k_gold = k_gold.reshape(num_tokens, -1)

    # Compare the results.
    torch.testing.assert_close(q.to(torch.float32).cpu(), q_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    torch.testing.assert_close(k.to(torch.float32).cpu(), k_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    torch.testing.assert_close(v.to(torch.float32).cpu(), v_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3; A5 keeps the unfused path",
)
@pytest.mark.parametrize("max_position_embeddings", MAX_POSITION_EMBEDDINGS)
@pytest.mark.parametrize(
    "num_tokens,num_q_heads,num_kv_heads,head_size,rope_dim",
    QKV_CASES,
)
@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_qkv_rmsnorm_rope_vnorm_with_bias(
    max_position_embeddings, num_tokens, num_q_heads, num_kv_heads, head_size, eps, dtype, seed, device, rope_dim
):
    torch.manual_seed(seed)
    torch.set_default_device(device)

    q_hidden_size = num_q_heads * head_size
    kv_hidden_size = num_kv_heads * head_size

    qkv = torch.randn(num_tokens, q_hidden_size + kv_hidden_size * 2, dtype=dtype, device=device)
    q_weight = torch.randn(head_size, dtype=dtype, device=device)
    k_weight = torch.randn(head_size, dtype=dtype, device=device)
    q_bias = torch.randn(head_size, dtype=dtype, device=device)
    k_bias = torch.randn(head_size, dtype=dtype, device=device)
    cos_sin_cache = torch.from_numpy(np.random.uniform(0, 1, [max_position_embeddings, rope_dim])).to(dtype).npu()
    positions = torch.randint(low=0, high=max_position_embeddings, size=(num_tokens,), dtype=torch.int64, device=device)
    # fused kernel
    q, k, v = DeviceOperator.split_qkv_rmsnorm_rope_vnorm(
        input=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        q_hidden_size=q_hidden_size,
        kv_hidden_size=kv_hidden_size,
        head_dim=head_size,
        eps=eps,
        q_bias=q_bias,
        k_bias=k_bias,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
    )

    cos, sin = cos_sin_cache.index_select(0, positions).view(num_tokens, 2, -1).repeat(1, 1, 2).chunk(2, dim=-2)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    # split
    _q, _k, _v = qkv.cpu().split([q_hidden_size, kv_hidden_size, kv_hidden_size], dim=-1)
    # norm
    _q = rms_norm(_q.reshape(-1, head_size), q_weight.cpu(), eps, norm_bias=q_bias.cpu())
    _k = rms_norm(_k.reshape(-1, head_size), k_weight.cpu(), eps, norm_bias=k_bias.cpu())
    _q = _q.reshape(num_tokens, 1, -1, head_size)
    _k = _k.reshape(num_tokens, 1, -1, head_size)
    # the v norm carries neither a scale nor a bias, so it is unaffected here
    v_gold = v_rms_norm(_v, num_tokens, head_size, eps)

    # rope
    q_gold, k_gold = custom_rope(_q, _k, sin.cpu(), cos.cpu())
    q_gold = q_gold.reshape(num_tokens, -1)
    k_gold = k_gold.reshape(num_tokens, -1)

    # Compare the results.
    torch.testing.assert_close(q.to(torch.float32).cpu(), q_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    torch.testing.assert_close(k.to(torch.float32).cpu(), k_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    torch.testing.assert_close(v.to(torch.float32).cpu(), v_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3; A5 keeps the unfused path",
)
@pytest.mark.parametrize(
    "num_tokens",
    [
        pytest.param(3, id="idle-vector-cores-and-partial-tile"),
        pytest.param(137, id="multi-core-partial-final-tile"),
    ],
)
@torch.inference_mode()
def test_split_qkv_rmsnorm_rope_vnorm_partial_tile_and_idle_cores(num_tokens):
    """Regression test exercising both idle vector cores (num_tokens < num_vectorcore)
    and partial final position tiles (other=0 position load substitution)."""
    torch.manual_seed(0)
    device = "npu:0"
    num_q_heads, num_kv_heads, head_size, rope_dim = 4, 2, 256, 256
    q_hidden_size = num_q_heads * head_size
    kv_hidden_size = num_kv_heads * head_size
    max_position_embeddings = 16
    eps = 1e-6
    dtype = torch.bfloat16

    qkv = torch.randn(num_tokens, q_hidden_size + kv_hidden_size * 2, dtype=dtype, device=device)
    q_weight = torch.randn(head_size, dtype=dtype, device=device)
    k_weight = torch.randn(head_size, dtype=dtype, device=device)
    cos_sin_cache = torch.from_numpy(np.random.uniform(0, 1, [max_position_embeddings, rope_dim])).to(dtype).to(device)
    positions = torch.randint(low=0, high=max_position_embeddings, size=(num_tokens,), dtype=torch.int64, device=device)

    q, k, v = DeviceOperator.split_qkv_rmsnorm_rope_vnorm(
        input=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        q_hidden_size=q_hidden_size,
        kv_hidden_size=kv_hidden_size,
        head_dim=head_size,
        eps=eps,
        q_bias=None,
        k_bias=None,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
    )

    cos, sin = cos_sin_cache.index_select(0, positions).view(num_tokens, 2, -1).repeat(1, 1, 2).chunk(2, dim=-2)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    _q, _k, _v = qkv.cpu().split([q_hidden_size, kv_hidden_size, kv_hidden_size], dim=-1)
    _q = rms_norm(_q.reshape(-1, head_size), q_weight.cpu(), eps).reshape(num_tokens, 1, -1, head_size)
    _k = rms_norm(_k.reshape(-1, head_size), k_weight.cpu(), eps).reshape(num_tokens, 1, -1, head_size)
    v_gold = v_rms_norm(_v, num_tokens, head_size, eps)
    q_gold, k_gold = custom_rope(_q, _k, sin.cpu(), cos.cpu())

    torch.testing.assert_close(
        q.to(torch.float32).cpu(), q_gold.reshape(num_tokens, -1), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
    )
    torch.testing.assert_close(
        k.to(torch.float32).cpu(), k_gold.reshape(num_tokens, -1), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
    )
    torch.testing.assert_close(v.to(torch.float32).cpu(), v_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
