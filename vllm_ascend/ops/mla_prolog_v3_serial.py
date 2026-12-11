# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Optional, Tuple

import torch
import torch_npu

DEFAULT_CACHE_MODE = "PA_BSND"
DEFAULT_TILE_SIZE = 128
WEIGHT_QUANT_NONE = 0
WEIGHT_QUANT_INT8 = 2
KV_CACHE_QUANT_NONE = 0
KV_CACHE_QUANT_GROUPED_INT8 = 3
QUERY_QUANT_NONE = 0
SUPPORTED_QUANT_MODES = (
    (WEIGHT_QUANT_NONE, KV_CACHE_QUANT_NONE),
    (WEIGHT_QUANT_INT8, KV_CACHE_QUANT_NONE),
    (WEIGHT_QUANT_INT8, KV_CACHE_QUANT_GROUPED_INT8),
)
BATCHED_INPUT_NDIM = 3


def _validate_options(
    weight_quant_mode: int,
    kv_cache_quant_mode: int,
    query_quant_mode: int,
    ckvkr_repo_mode: int,
    quant_scale_repo_mode: int,
    actual_seq_len: Optional[torch.Tensor],
    quant_scale_ckv: Optional[torch.Tensor],
    quant_scale_ckr: Optional[torch.Tensor],
    acl_dtypes: Tuple[Optional[int], ...],
    has_rope: bool,
) -> None:
    if weight_quant_mode != WEIGHT_QUANT_NONE and has_rope:
        raise ValueError("RoPE is only supported by the non-quantized MLA Prolog path")
    quant_modes = (weight_quant_mode, kv_cache_quant_mode)
    if quant_modes not in SUPPORTED_QUANT_MODES or query_quant_mode != QUERY_QUANT_NONE:
        raise NotImplementedError("unsupported MLA Prolog quantization modes")
    repo_mode = int(kv_cache_quant_mode == KV_CACHE_QUANT_GROUPED_INT8)
    if ckvkr_repo_mode != repo_mode or quant_scale_repo_mode != repo_mode:
        raise NotImplementedError("KV mode 3 requires merged KV/KR and per-group scale storage")
    if (quant_scale_ckv is not None and quant_scale_ckv.numel() != 0) or (
        quant_scale_ckr is not None and quant_scale_ckr.numel() != 0
    ):
        raise NotImplementedError("quant_scale_ckv and quant_scale_ckr are unsupported")
    if (actual_seq_len is not None and actual_seq_len.numel() != 0) or any(
        dtype is not None for dtype in acl_dtypes
    ):
        raise NotImplementedError("actual_seq_len and explicit ACL dtypes are unsupported")


def npu_mla_prolog_v3_serial(
    token_x: torch.Tensor,
    down_weight: torch.Tensor,
    weight_uq_qr: torch.Tensor,
    weight_uk: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    kv_cache: torch.Tensor,
    kr_cache: torch.Tensor,
    *,
    rope_width: int,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    cache_index: Optional[torch.Tensor] = None,
    dequant_scale_x: Optional[torch.Tensor] = None,
    down_scale: Optional[torch.Tensor] = None,
    dequant_scale_w_uq_qr: Optional[torch.Tensor] = None,
    quant_scale_ckv: Optional[torch.Tensor] = None,
    quant_scale_ckr: Optional[torch.Tensor] = None,
    smooth_scales_cq: Optional[torch.Tensor] = None,
    actual_seq_len: Optional[torch.Tensor] = None,
    k_nope_clip_alpha: Optional[torch.Tensor] = None,
    rmsnorm_epsilon_cq: float = 1e-05,
    rmsnorm_epsilon_ckv: float = 1e-05,
    cache_mode: str = DEFAULT_CACHE_MODE,
    query_norm_flag: bool = False,
    weight_quant_mode: int = WEIGHT_QUANT_NONE,
    kv_cache_quant_mode: int = KV_CACHE_QUANT_NONE,
    query_quant_mode: int = QUERY_QUANT_NONE,
    ckvkr_repo_mode: int = 0,
    quant_scale_repo_mode: int = 0,
    tile_size: int = DEFAULT_TILE_SIZE,
    qc_qr_scale: float = 1.0,
    kc_scale: float = 1.0,
    token_x_dtype: Optional[int] = None,
    weight_dq_dtype: Optional[int] = None,
    weight_uq_qr_dtype: Optional[int] = None,
    weight_dkv_kr_dtype: Optional[int] = None,
    kv_cache_dtype: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the five-stage serial MLA Prolog with prepacked down-projection weights.

    down_weight contains [Dq, Dkv, Kr] columns. down_scale, when required, uses
    the same order. The two caches are updated in place.
    """
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401, PLC0415

    has_rope = (rope_sin is not None and rope_sin.numel() != 0) or (rope_cos is not None and rope_cos.numel() != 0)
    _validate_options(
        weight_quant_mode,
        kv_cache_quant_mode,
        query_quant_mode,
        ckvkr_repo_mode,
        quant_scale_repo_mode,
        actual_seq_len,
        quant_scale_ckv,
        quant_scale_ckr,
        (token_x_dtype, weight_dq_dtype, weight_uq_qr_dtype, weight_dkv_kr_dtype, kv_cache_dtype),
        has_rope,
    )
    heads, head_dim, _ = weight_uk.shape
    full_quant = weight_quant_mode == WEIGHT_QUANT_INT8
    if full_quant:
        if down_scale is None or dequant_scale_w_uq_qr is None or dequant_scale_x is None:
            raise ValueError("W8A8 MLA Prolog requires down_scale, dequant_scale_w_uq_qr, and dequant_scale_x")
        down_w_scale = down_scale.flatten()
        up_w_scale = dequant_scale_w_uq_qr.flatten()
    else:
        down_w_scale = None
        up_w_scale = None

    if full_quant:
        down = torch_npu.npu_quant_matmul(token_x, down_weight, down_w_scale, output_dtype=torch.int32)
    else:
        down = torch.ops._C_ascend.npu_mla_prolog_matmul_v3_serial(token_x, down_weight)

    cq, qn_int8, qn_scale = torch.ops._C_ascend.npu_mla_prolog_norm_serial(
        down,
        rmsnorm_gamma_cq,
        rmsnorm_gamma_ckv,
        rope_sin,
        rope_cos,
        cache_index,
        k_nope_clip_alpha,
        smooth_scales_cq,
        kv_cache,
        kr_cache,
        down_w_scale,
        dequant_scale_x if full_quant else None,
        weight_quant_mode,
        kv_cache_quant_mode,
        tile_size,
        rmsnorm_epsilon_cq,
        rmsnorm_epsilon_ckv,
        cache_mode,
        qc_qr_scale,
        kc_scale,
    )
    if full_quant:
        up = torch_npu.npu_quant_matmul(qn_int8, weight_uq_qr, up_w_scale, output_dtype=torch.int32)
    else:
        up = torch.ops._C_ascend.npu_mla_prolog_matmul_v3_serial(cq, weight_uq_qr)

    qc, query_rope = torch.ops._C_ascend.npu_mla_prolog_qc_qr_split_serial(
        up, rope_sin, rope_cos, up_w_scale, qn_scale if full_quant else None, heads, head_dim, rope_width
    )
    query = torch_npu.npu_transpose_batchmatmul(qc, weight_uk, perm_y=[1, 0, 2])

    query_norm = qn_int8 if full_quant else cq
    query_norm_scale_tensor = qn_scale
    if token_x.ndim == BATCHED_INPUT_NDIM:
        leading = token_x.shape[:2]
        query = query.unflatten(0, leading)
        if full_quant:
            query_rope = query_rope.unflatten(0, leading)
            if query_norm_flag:
                query_norm = query_norm.unflatten(0, leading)
                query_norm_scale_tensor = query_norm_scale_tensor.unflatten(0, leading)
    if not query_norm_flag:
        query_norm = weight_uq_qr.new_empty((0,))
    nope_scale = token_x.new_empty((0,), dtype=torch.float32)
    query_norm_scale = (
        query_norm_scale_tensor.unsqueeze(-1)
        if full_quant and query_norm_flag
        else token_x.new_empty((0,), dtype=torch.float32)
    )
    return query, query_rope, nope_scale, query_norm, query_norm_scale
