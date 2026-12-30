# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse HY4 SWA decode projections and optional MRoPE before the normal C8 write."""

import torch
import torch_npu
from vllm.forward_context import get_forward_context
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

logger = init_logger_ascend(__name__)

MXFP8_GROUP_SIZE = 32
PROLOG_TOKEN_CAPACITY = 1024
PROLOG_PAGE_SIZE = 128
ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29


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

    def scheme(p):
        s = getattr(p.quant_method, "quant_method", None)
        return s.mxfp8_method if isinstance(s, AscendFp8BlockLinearMethod) and s.use_mxfp8 else s

    schemes = tuple(scheme(p) for p in projections)
    if not all(isinstance(s, AscendW8A8MXFP8DynamicLinearMethod) and s.group_size == MXFP8_GROUP_SIZE for s in schemes):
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


def prolog_factors(rope, hidden, positions):
    """Share MRoPE factors only within one forward and one NPU stream."""
    if (
        not HAS_TRITON
        or positions.shape != (3, hidden.shape[0])
        or positions.dtype != torch.int64
        or positions.device != hidden.device
        or not getattr(rope, "mrope_interleaved", False)
        or rope.is_neox_style
        or rope.rotary_dim != 64
        or rope.head_size != 64
        or not rope.mrope_section
    ):
        return None
    table = rope._match_cos_sin_cache_dtype(hidden)
    if table.ndim != 2 or table.shape[1] != 64 or not table.is_contiguous():
        return None

    from vllm_ascend.ops.triton.hy_v4_flash.mrope_factors import gather_mrope_factors, mrope_channel_bits

    cache = get_forward_context().additional_kwargs.setdefault("hy4_swa_mrope", {})
    key = (id(table), id(positions), tuple(rope.mrope_section), torch.npu.current_stream(hidden.device).npu_stream)
    if key not in cache:
        factors = gather_mrope_factors(table, positions, mrope_channel_bits(rope.mrope_section), prolog=True)
        # Retain the inputs so Python cannot recycle their identities in this forward.
        cache[key] = (table, positions, factors)
    return cache[key][2]


def project(layer, hidden, factors=None):
    """Return a complete query and no separate Q_pe when Prolog applies MRoPE."""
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
        rope_mode=1 if factors is not None else 0,
        rope_cos=factors[0] if factors is not None else None,
        rope_sin=factors[1] if factors is not None else None,
        return_qr=False,
        norm_eps=state["eps"],
    )
    kv = state["cache"].reshape(-1, 576)[:n]
    if factors is not None:
        from vllm_ascend.ops.triton.hy_v4_flash.pack_attention_projections import pack_prolog_qk

        query, key = pack_prolog_qk(q, kv)
        return query, None, kv[:, :512], key
    return q[:, :, :512], q[:, :, 512:], kv[:, :512], kv[:, 512:]
