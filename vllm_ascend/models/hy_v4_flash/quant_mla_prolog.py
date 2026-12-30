# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 SWA decode projections and in-place rotary embedding."""

import torch
import torch_npu

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

logger = init_logger_ascend(__name__)

MXFP8_GROUP_SIZE = 32
PROLOG_TOKEN_CAPACITY = 1024
PROLOG_PAGE_SIZE = 128
ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29


def mx_scheme(projection):
    """Resolve the group-32 MXFP8 scheme shared by HY4 input projections."""
    scheme = getattr(projection.quant_method, "quant_method", None)
    if isinstance(scheme, AscendFp8BlockLinearMethod) and scheme.use_mxfp8:
        scheme = scheme.mxfp8_method
    if isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod) and scheme.group_size == MXFP8_GROUP_SIZE:
        return scheme
    return None


def prepare(layer, previous=None):
    """Pack the verified A5 SWA layout only. Keep captured addresses on reload."""
    try:
        from cann_ops_transformer.ops.attention.quant_mla_prolog.quant_mla_prolog import quant_mla_prolog
    except ImportError:
        return None
    if (layer.local_heads, layer.nope_dim, layer.latent_dim, layer.rope_dim) != (64, 192, 512, 64):
        return None
    if layer.q_a_layernorm.weight.numel() != 1024 or layer.indexer is not None:
        return None
    projections = (layer.q_a_proj, layer.q_b_proj, layer.kv_a_proj_with_mqa)

    schemes = tuple(mx_scheme(p) for p in (*projections, layer.linear_gate))
    if any(s is None for s in schemes):
        logger.info_once("HYV4 Prolog retains native projections for a non-MXFP8 layer.")
        return None
    if any(s.dynamic_mx_quant_scale_alg != 0 for s in schemes):
        return None
    if not all(
        p.weight.dtype == torch.float8_e4m3fn and not any(getattr(p, "mxfp8_tp_padding", (0, 0))) for p in projections
    ):
        return None

    weights = []
    scales = []
    for projection in projections:
        weight = torch_npu.npu_format_cast(projection.weight.detach(), ACL_FORMAT_ND).contiguous()
        weights.append(torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ))
        scale = projection.weight_scale.detach().view(torch.float8_e8m0fnu).contiguous()
        scales.append(torch_npu.npu_format_cast(scale, ACL_FORMAT_FRACTAL_NZ))
    gamma = layer.q_a_layernorm.weight.detach().float()
    gamma_k = layer.kv_a_layernorm.weight.detach().float()
    if previous is not None:
        for dest, src in zip(previous["weights"] + previous["scales"], weights + scales, strict=True):
            dest.copy_(src)
        previous["gamma"].copy_(gamma)
        previous["gamma_k"].copy_(gamma_k)
        return previous
    device = weights[0].device
    # This buffer holds only the current tokens. Persistent KV remains in the C8 pool.
    return dict(
        op=quant_mla_prolog,
        weights=weights,
        scales=scales,
        gamma=gamma,
        gamma_k=gamma_k,
        slots=torch.arange(PROLOG_TOKEN_CAPACITY, dtype=torch.int64, device=device),
        cache=torch.empty(
            (PROLOG_TOKEN_CAPACITY // PROLOG_PAGE_SIZE, PROLOG_PAGE_SIZE, 1, 576), device=device, dtype=torch.bfloat16
        ),
        eps=layer.q_a_layernorm.variance_epsilon,
    )


def project(layer, hidden, positions):
    """Return the complete rotated query, temporary KV and shared MXFP8 gate input."""
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.triton.hy_v4_flash.mrope_factors import gather_mrope_factors

    state = layer._hy4_quant_prolog
    n = hidden.shape[0]
    x, scale = torch_npu.npu_dynamic_mx_quant(hidden.contiguous(), dst_type=torch.float8_e4m3fn, scale_alg=0)
    q, _, _, _ = state["op"](
        x,
        *state["weights"],
        layer._decode_key_projection,
        scale.reshape(n, -1).view(torch.float8_e8m0fnu),
        *state["scales"],
        state["gamma"],
        state["gamma_k"],
        state["cache"],
        state["slots"][:n],
        1,
        0,
        rope_mode=0,
        return_qr=False,
        norm_eps=state["eps"],
    )
    kv = state["cache"].reshape(-1, 576)[:n]
    cache = layer.rotary_emb._match_cos_sin_cache_dtype(q)
    cos, sin = gather_mrope_factors(cache, positions, layer._mrope_channel_bits)
    # The partial rotary adaptor treats each token as a batch of length one.
    cos, sin = cos.view(n, 1, 1, layer.rope_dim), sin.view(n, 1, 1, layer.rope_dim)
    for value in (q, kv):
        DeviceOperator.apply_partial_rotary_inplace(value, cos, sin, start=layer.latent_dim, end=layer.kv_width)
    return q, kv, x, scale
