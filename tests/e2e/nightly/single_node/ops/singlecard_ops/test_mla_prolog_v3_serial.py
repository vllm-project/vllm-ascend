# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc

import pytest
import torch
import torch_npu

from vllm_ascend.ops.mla_prolog_v3_serial import npu_mla_prolog_v3_serial
from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.npu.config.allow_internal_format = True

HIDDEN_SIZE = 7168
QUERY_WIDTH = 1536
KV_WIDTH = 512
HEAD_DIM = 128
ROPE_DIM = 64
CACHE_BLOCK_SIZE = 128
BF16_BYTES = 2
FP32_BYTES = 4
MERGED_CACHE_WIDTH = KV_WIDTH + ROPE_DIM * BF16_BYTES + (KV_WIDTH // CACHE_BLOCK_SIZE) * FP32_BYTES
NPU_FORMAT_FRACTAL_NZ = 29
WEIGHT_QUANT_INT8 = 2
KV_CACHE_GROUPED_INT8 = 3

PREFILL_CASES = [
    pytest.param(32, 256, 256, 0, 0, True, id="bf16-n32-t256"),
    pytest.param(32, 513, 256, 0, 0, True, id="bf16-n32-t513-tail"),
    pytest.param(16, 2048, 256, 0, 0, True, id="bf16-n16-t2048"),
    pytest.param(32, 8192, 96, 0, 0, True, id="bf16-n32-t8192"),
    pytest.param(6, 256, 256, 2, 3, False, id="w8a8-n6-t256"),
    pytest.param(6, 2048, 256, 2, 3, False, id="w8a8-n6-t2048"),
    pytest.param(24, 513, 256, 2, 3, False, id="w8a8-n24-t513-tail"),
    pytest.param(24, 8192, 96, 2, 3, False, id="w8a8-n24-t8192"),
]


def _rand(shape, dtype=torch.bfloat16, scale=0.02):
    if dtype == torch.int8:
        return torch.randint(-8, 8, shape, dtype=dtype)
    return (torch.randn(shape, dtype=torch.float32) * scale).to(dtype)


def _make_case(tokens, heads, weight_mode, kv_mode, blocks, has_rope):
    full_quant = weight_mode == WEIGHT_QUANT_INT8
    merged = kv_mode == KV_CACHE_GROUPED_INT8
    dtype = torch.int8 if full_quant else torch.bfloat16
    cache_dtype = torch.int8 if merged else torch.bfloat16
    values = {
        "token_x": _rand((tokens, HIDDEN_SIZE), dtype),
        "weight_dq": _rand((HIDDEN_SIZE, QUERY_WIDTH), dtype),
        "weight_uq_qr": _rand((QUERY_WIDTH, heads * (HEAD_DIM + ROPE_DIM)), dtype),
        "weight_uk": _rand((heads, HEAD_DIM, KV_WIDTH)),
        "weight_dkv_kr": _rand((HIDDEN_SIZE, KV_WIDTH + ROPE_DIM), dtype),
        "rmsnorm_gamma_cq": _rand((QUERY_WIDTH,), scale=0.2),
        "rmsnorm_gamma_ckv": _rand((KV_WIDTH,), scale=0.2),
        "kv_cache": _rand(
            (blocks, CACHE_BLOCK_SIZE, 1, MERGED_CACHE_WIDTH if merged else KV_WIDTH), cache_dtype
        ),
        "kr_cache": _rand((0,) if merged else (blocks, CACHE_BLOCK_SIZE, 1, ROPE_DIM)),
        "cache_index": torch.linspace(0, blocks * CACHE_BLOCK_SIZE - 1, tokens, dtype=torch.int64),
    }
    if full_quant:
        values.update(
            {
                "dequant_scale_x": torch.full((tokens, 1), 0.001, dtype=torch.float32),
                "dequant_scale_w_dq": torch.full((1, QUERY_WIDTH), 0.001, dtype=torch.float32),
                "dequant_scale_w_uq_qr": torch.full(
                    (1, heads * (HEAD_DIM + ROPE_DIM)), 0.001, dtype=torch.float32
                ),
                "dequant_scale_w_dkv_kr": torch.full((1, KV_WIDTH + ROPE_DIM), 0.001, dtype=torch.float32),
                "smooth_scales_cq": torch.ones((1, QUERY_WIDTH), dtype=torch.float32),
            }
        )
    if merged:
        values["k_nope_clip_alpha"] = torch.ones((1,), dtype=torch.float32)
    if has_rope:
        angles = torch.randn((tokens, ROPE_DIM), dtype=torch.float32) * 0.5
        values["rope_sin"] = torch.sin(angles).to(torch.bfloat16)
        values["rope_cos"] = torch.cos(angles).to(torch.bfloat16)
    else:
        values["rope_sin"] = torch.empty((tokens, 0), dtype=torch.bfloat16)
        values["rope_cos"] = torch.empty((tokens, 0), dtype=torch.bfloat16)
    options = {
        "weight_quant_mode": weight_mode,
        "kv_cache_quant_mode": kv_mode,
        "query_quant_mode": 0,
        "query_norm_flag": full_quant,
        "cache_mode": "PA_BSND",
        "ckvkr_repo_mode": int(merged),
        "quant_scale_repo_mode": int(merged),
        "tile_size": CACHE_BLOCK_SIZE,
    }
    return values, options


def _prepare(values):
    values = {name: value.npu() for name, value in values.items()}
    down_weight = torch.cat((values["weight_dq"], values["weight_dkv_kr"]), dim=1).contiguous()
    values["down_weight"] = torch_npu.npu_format_cast(down_weight, NPU_FORMAT_FRACTAL_NZ)
    for name in ("weight_dq", "weight_uq_qr", "weight_dkv_kr"):
        values[name] = torch_npu.npu_format_cast(values[name].contiguous(), NPU_FORMAT_FRACTAL_NZ)
    return values


def _rms_norm(x, gamma, epsilon, smooth=None):
    x = x.float()
    rstd = x.square().mean(dim=-1, keepdim=True).add(epsilon).sqrt().reciprocal()
    gamma = gamma.float()
    if smooth is not None and smooth.numel():
        gamma = gamma * smooth.float().flatten()
    return (x * rstd) * gamma


def _dequant_matmul(x, weight, token_scale, weight_scale):
    accum = torch_npu.npu_quant_matmul(x, weight, weight_scale, output_dtype=torch.int32)
    return accum.float() * weight_scale.float().reshape(1, -1) * token_scale.float().reshape(-1, 1)


def _pack_merged_cache(kv, kr, clip_alpha):
    tokens, kv_width = kv.shape
    grouped = kv.reshape(tokens, kv_width // CACHE_BLOCK_SIZE, CACHE_BLOCK_SIZE)
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    limit = maximum
    if clip_alpha is not None and clip_alpha.numel():
        limit = maximum * clip_alpha.float().reshape(())
        grouped = grouped.minimum(limit).maximum(-limit)
    scales = limit * (1.0 / 127.0)
    safe_scales = torch.where(maximum == 0, 1.0, scales)
    quantized = (grouped * safe_scales.reciprocal()).round().clamp(-127, 127).to(torch.int8)
    return torch.cat(
        (quantized.reshape(tokens, kv_width), kr.contiguous().view(torch.int8), scales.squeeze(-1).view(torch.int8)),
        dim=-1,
    )


def _reference_w8a8(values, options, down_scale, kv_cache):
    x = values["token_x"]
    query_width = values["rmsnorm_gamma_cq"].numel()
    kv_width = values["rmsnorm_gamma_ckv"].numel()
    heads, head_dim, query_out_width = values["weight_uk"].shape
    down = _dequant_matmul(x, values["down_weight"], options["dequant_scale_x"], down_scale)
    down_q, down_kv, kr = down.split((query_width, kv_width, ROPE_DIM), dim=-1)
    cq = _rms_norm(down_q, values["rmsnorm_gamma_cq"], 1e-5, options.get("smooth_scales_cq"))
    kv = _rms_norm(down_kv, values["rmsnorm_gamma_ckv"], 1e-5)
    kr = kr.to(torch.bfloat16)
    packed = _pack_merged_cache(kv, kr, options.get("k_nope_clip_alpha"))
    cache_index = options["cache_index"].reshape(-1)
    kv_cache.view(-1, MERGED_CACHE_WIDTH)[cache_index] = packed

    maximum = cq.abs().amax(dim=-1)
    qn_scale = maximum * (1.0 / 127.0)
    safe_max = torch.where(maximum == 0, 127.0, maximum)
    query_norm = (cq * (127.0 / safe_max).unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    up = _dequant_matmul(query_norm, values["weight_uq_qr"], qn_scale, options["dequant_scale_w_uq_qr"])
    up = up.to(torch.bfloat16)
    qc, query_rope = up.reshape(x.size(0), heads, head_dim + ROPE_DIM).split((head_dim, ROPE_DIM), dim=-1)
    query = (qc.transpose(0, 1).float() @ values["weight_uk"].float()).to(torch.bfloat16).transpose(0, 1).contiguous()
    query = query.reshape(x.size(0), heads, query_out_width)
    nope_scale = x.new_empty((0,), dtype=torch.float32)
    query_norm_scale = qn_scale.unsqueeze(-1) if options["query_norm_flag"] else nope_scale
    return (query, query_rope, nope_scale, query_norm, query_norm_scale)


def _check_close(actual, expected, output_index):
    if not actual.numel():
        assert expected.numel() == 0
        return
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    actual_cpu = actual.detach().cpu()
    expected_cpu = expected.detach().cpu()
    if actual_cpu.dtype == torch.int8:
        allowed = 4 if output_index == 0 else 1
        assert int((actual_cpu.int() - expected_cpu.int()).abs().max()) <= allowed
    elif actual_cpu.dtype == torch.float32:
        torch.testing.assert_close(actual_cpu, expected_cpu, rtol=5e-3, atol=1e-5)
    else:
        atol = 30.0 if float(expected_cpu.abs().max()) > 100 else 5e-2
        torch.testing.assert_close(actual_cpu.float(), expected_cpu.float(), rtol=3e-2, atol=atol)


def _check_merged_cache(actual, expected, cache_index):
    actual = actual.cpu().view(-1, MERGED_CACHE_WIDTH)
    expected = expected.cpu().view(-1, MERGED_CACHE_WIDTH)
    slots = cache_index.cpu()
    rope_end = KV_WIDTH + ROPE_DIM
    kv_error = int((actual[slots, :KV_WIDTH].int() - expected[slots, :KV_WIDTH].int()).abs().max())
    assert kv_error <= 1
    assert torch.equal(actual[slots, KV_WIDTH:rope_end], expected[slots, KV_WIDTH:rope_end])
    torch.testing.assert_close(
        actual[slots, rope_end:].view(torch.float32),
        expected[slots, rope_end:].view(torch.float32),
        rtol=2e-2,
        atol=1e-5,
    )
    touched = torch.zeros(actual.shape[0], dtype=torch.bool)
    touched[slots] = True
    assert torch.equal(actual[~touched], expected[~touched])


@pytest.mark.parametrize("heads,tokens,blocks,weight_mode,kv_mode,has_rope", PREFILL_CASES)
@torch.inference_mode()
def test_mla_prolog_v3_serial_prefill_precision(heads, tokens, blocks, weight_mode, kv_mode, has_rope):
    values, options = _make_case(tokens, heads, weight_mode, kv_mode, blocks, has_rope)
    values = _prepare(values)
    optional = (
        "cache_index",
        "dequant_scale_x",
        "dequant_scale_w_dq",
        "dequant_scale_w_uq_qr",
        "dequant_scale_w_dkv_kr",
        "smooth_scales_cq",
        "k_nope_clip_alpha",
    )
    options.update({name: values[name] for name in optional if name in values})
    kv_initial, kr_initial = values["kv_cache"], values["kr_cache"]
    reference_kv, reference_kr = kv_initial.clone(), kr_initial.clone()
    down_scale = None
    if weight_mode == WEIGHT_QUANT_INT8:
        down_scale = torch.cat(
            (options.pop("dequant_scale_w_dq").flatten(), options.pop("dequant_scale_w_dkv_kr").flatten())
        )
        expected = _reference_w8a8(values, options, down_scale, reference_kv)
    else:
        expected = torch_npu.npu_mla_prolog_v3(
            token_x=values["token_x"],
            weight_dq=values["weight_dq"],
            weight_uq_qr=values["weight_uq_qr"],
            weight_uk=values["weight_uk"],
            weight_dkv_kr=values["weight_dkv_kr"],
            rmsnorm_gamma_cq=values["rmsnorm_gamma_cq"],
            rmsnorm_gamma_ckv=values["rmsnorm_gamma_ckv"],
            rope_sin=values["rope_sin"],
            rope_cos=values["rope_cos"],
            kv_cache=reference_kv,
            kr_cache=reference_kr,
            **options,
        )

    actual_kv, actual_kr = kv_initial.clone(), kr_initial.clone()
    actual = npu_mla_prolog_v3_serial(
        values["token_x"],
        values["down_weight"],
        values["weight_uq_qr"],
        values["weight_uk"],
        values["rmsnorm_gamma_cq"],
        values["rmsnorm_gamma_ckv"],
        actual_kv,
        actual_kr,
        rope_width=ROPE_DIM,
        rope_sin=values["rope_sin"],
        rope_cos=values["rope_cos"],
        down_scale=down_scale,
        **options,
    )
    torch.npu.synchronize()

    for index, (actual_output, expected_output) in enumerate(zip(actual, expected)):
        if options["query_norm_flag"] or index < 3:
            _check_close(actual_output, expected_output, index)
    if kv_mode == KV_CACHE_GROUPED_INT8:
        _check_merged_cache(actual_kv, reference_kv, values["cache_index"])
    else:
        _check_close(actual_kv, reference_kv, 5)
    _check_close(actual_kr, reference_kr, 6)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


def test_mla_prolog_v3_serial_rejects_rope_for_quantized_input():
    kwargs = {
        "token_x": torch.zeros((1, 1), dtype=torch.int8),
        "down_weight": torch.zeros((1, 3), dtype=torch.int8),
        "weight_uq_qr": torch.zeros((2, 4), dtype=torch.int8),
        "weight_uk": torch.zeros((1, 2, 2), dtype=torch.bfloat16),
        "rmsnorm_gamma_cq": torch.ones(2, dtype=torch.bfloat16),
        "rmsnorm_gamma_ckv": torch.ones(1, dtype=torch.bfloat16),
        "kv_cache": torch.zeros((1, 1, 1, 1), dtype=torch.int8),
        "kr_cache": torch.empty(0, dtype=torch.bfloat16),
        "rope_width": 1,
        "rope_sin": torch.ones((1, 1), dtype=torch.bfloat16),
        "rope_cos": torch.ones((1, 1), dtype=torch.bfloat16),
        "weight_quant_mode": WEIGHT_QUANT_INT8,
    }
    with pytest.raises(ValueError, match="RoPE is only supported"):
        npu_mla_prolog_v3_serial(**kwargs)
