# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused Q Norm + Q RoPE + Core Attn + O RoPE + O Cast operators of FlashMLA.

Adapted from ``flash_mla/fused_norm_rope_attn_rope_cast.py`` of
https://github.com/deepseek-ai/FlashMLA for DeepSeek-V4.1. Ascend returns
scale factors packed two per int16 for DeepGEMM.
"""

import torch

from vllm_ascend.ops.third_party_ops.flash_mla import get_op


def prefill(
    enable_q_norm: bool,
    rms_norm_eps: float,
    token_positions: torch.Tensor,
    is_rope_neox_style: bool,
    rope_dim: int,
    cos_sin_cache: torch.Tensor,
    n_wv_group: int,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused kernel for Q Norm + Q RoPE + Core Attn (sparse attention) + O RoPE + O cast to FP8.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: n_wv_group during o projection
        num_per_channels: quantization granularity, must be 32
        use_tma_aligned_col_major_sf: must be True
        round_sf: must be True
        use_packed_ue8m0: must be True

    Args (Core Attn):
        q: [s_q, h_q, d_qk], bfloat16
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to < 0, or >= s_kv
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied
            by exp(lse) / (exp(lse) + exp(attn_sink)). +-inf in attn_sink will be handled normally
            (i.e., -inf has no effect, +inf will make corresponding output all zeros). This has no
            effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k
            tokens specified by indices[i, :, :topk_length[i]], ignoring later k/v tokens (even if
            provided in indices). This parameter is mainly used for variable-length topk attention
            scenarios, such as using sparse attention to simulate causal attention. In extremely
            rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~
            s_kv, and that topk index points to a k token containing NaN), operator output will
            contain NaN, so please avoid this situation.

    Returns:
        - out_fp8: [s_q, n_wv_group, wv_group_size * d_v], fp8_e4m3, quantized attention result
          (wv_group_size = h_q / n_wv_group)
        - out_sf: [s_q, n_wv_group, wv_group_size * d_v / (32*2)], int16, scaling factor. Always
          stored in the per-32 scaled format (num_per_channels is always 32)
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float
        If a q token does not attend to any k token, then max_logits is -inf, lse is +inf, out is
        all zeros.
    """
    out_fp8, out_sf, max_logits, lse = get_op("fused_norm_rope_attn_rope_cast_fwd")(
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        token_positions=token_positions,
        is_rope_neox_style=is_rope_neox_style,
        rope_dim=rope_dim,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=n_wv_group,
        num_per_channels=num_per_channels,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        round_sf=round_sf,
        use_packed_ue8m0=use_packed_ue8m0,
    )
    return out_fp8, out_sf, max_logits, lse


def decode(
    enable_q_norm: bool,
    rms_norm_eps: float,
    token_positions: torch.Tensor,
    is_rope_neox_style: bool,
    rope_dim: int,
    cos_sin_cache: torch.Tensor,
    n_wv_group: int,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices_in_kvcache: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices_in_kvcache: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused decoding kernel: Q Norm + Q RoPE + Core Attn + O RoPE + O cast to FP8.

    The batch size is always 1, and the batch dimension is not included in any tensor shape below.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: n_wv_group during o projection
        num_per_channels: quantization granularity, must be 32
        use_tma_aligned_col_major_sf: must be True
        round_sf: must be True
        use_packed_ue8m0: must be True

    Args (Core Attn):
        q: [s_q, h_q, d_qk], bfloat16
        k_cache: [num_blocks, page_block_size, h_kv, bytes_per_token], fp8_e4m3 (or int8/uint8).
            h_kv must be 1. Paged quantized KV cache. The format is detected from bytes_per_token:
            528 (V4.1 fp8) or 288 (V4.1 with fp4 e2m1 + per-16 e4m3 scales; only valid for
            `extra_k_cache`). Each token stores its raw data followed by its scales. See the
            FlashMLA repository (`tests/quant.py`) for the layouts.
        indices_in_kvcache: [s_q, topk], int32. Page-relative KV token indices
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32. Per-head attention sink bias
        topk_length: optional, [s_q], int32. Actual valid topk count of the request
        extra_k_cache: optional, [extra_num_blocks, extra_page_block_size, h_kv, bytes_per_token].
            Secondary paged KV cache; it uses the fp8_e4m3 format of `k_cache`, or the fp4 e2m1 /
            per-16 e4m3 format (288 bytes per token), which is only allowed here
        extra_indices_in_kvcache: optional, [s_q, extra_topk], int32. Indices into the extra KV cache
        extra_topk_length: optional, [s_q], int32. Actual valid extra topk count of the request

    Returns:
        - out_fp8: [s_q, n_wv_group, wv_group_size * d_v], fp8_e4m3, quantized attention result
          (wv_group_size = h_q / n_wv_group)
        - out_sf: [s_q, n_wv_group, wv_group_size * d_v / (32*2)], int16, scaling factor. Always
          stored in the per-32 scaled format (num_per_channels is always 32)
        - lse: [s_q, h_q], float
    """
    out_fp8, out_sf, lse = get_op("fused_norm_rope_attn_rope_cast_decode")(
        q=q,
        kv=k_cache,
        indices=indices_in_kvcache,
        sm_scale=sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        extra_kv=extra_k_cache,
        extra_indices=extra_indices_in_kvcache,
        extra_topk_length=extra_topk_length,
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        token_positions=token_positions,
        is_rope_neox_style=is_rope_neox_style,
        rope_dim=rope_dim,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=n_wv_group,
        num_per_channels=num_per_channels,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        round_sf=round_sf,
        use_packed_ue8m0=use_packed_ue8m0,
    )
    return out_fp8, out_sf, lse
