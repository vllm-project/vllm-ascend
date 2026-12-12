# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashMLA KV read and write helpers for the shared paged allocator."""

from functools import cache as memoize

import torch

from vllm_ascend.models.deepseek_v41.flashmla_kv.kernels import (
    cache_common,
    fused_store_tl,
    load_paged_kv_cache_tl,
    store_kv_cache_tl,
)

V41_FORMAT = cache_common.V41_FORMAT
V41_FP4_FORMAT = cache_common.V41_FP4_FORMAT
fp4_cache_kernel_kwargs = cache_common.fp4_cache_kernel_kwargs
split_kv_cache = cache_common.split_kv_cache


def idle_dp_step():
    from vllm_ascend.worker.v2.attn_utils import ring_state_update_skipped

    return ring_state_update_skipped()


def layout(cache):
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[-2] != 1:
        raise ValueError("FlashMLA cache must be [pages, rows, 1, bytes] in uint8")
    if cache.shape[-1] == V41_FORMAT.bytes_per_token:
        return V41_FORMAT
    if cache.shape[-1] == V41_FP4_FORMAT.bytes_per_token:
        return V41_FP4_FORMAT
    raise ValueError(f"Unsupported FlashMLA row width: {cache.shape[-1]}")


def write(cache, slots, values):
    if values.shape[0] == 0 or idle_dp_step():
        return
    fmt = layout(cache)
    store_kv_cache_tl(fmt, cache.shape[1])(
        values.reshape(-1, fmt.num_elements).contiguous(),
        cache[:, :, 0, :],
        slots.to(torch.int32).contiguous(),
    )


@memoize
def _norm_rope_writer(fmt, page_rows, eps, positions_dtype, return_norm, do_norm=True):
    return fused_store_tl(
        1,
        512,
        do_norm=do_norm,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=64,
        rope_offset=448,
        positions_dtype={torch.int32: "int32", torch.int64: "int64"}[positions_dtype],
        is_neox=False,
        conjugate=False,
        do_hadamard=False,
        hadamard_scale=1.0,
        cast_fmt=fmt.quantized_dtype,
        num_per_channels=fmt.elements_per_sf,
        round_sf=fmt.sf_format != "e4m3",
        sf_format=fmt.sf_format,
        return_bf16=return_norm,
        bf16_stage="norm" if return_norm else "transform",
        return_quant=False,
        cache_layout=fmt,
        block_size=page_rows,
    )


def fused_norm_rope_write(cache, slots, values, norm, positions, rope_table, *, return_norm=False):
    """Store packed cache rows and optionally retain the normalized pre-RoPE latent."""
    fmt = layout(cache)
    out = values.new_empty(values.shape) if return_norm else None
    launch = _norm_rope_writer(fmt, cache.shape[1], norm.variance_epsilon, positions.dtype, return_norm)
    launch(
        values,
        norm.weight,
        positions.contiguous(),
        rope_table,
        None,
        out,
        None,
        None,
        cache[:, :, 0, :],
        slots.to(torch.int32).contiguous(),
    )
    return out


def rope_write(cache, slots, values, positions, rope_table):
    """Rotate already normalized rows and write the packed cache."""
    if values.shape[0] == 0 or idle_dp_step():
        return
    fmt = layout(cache)
    launch = _norm_rope_writer(fmt, cache.shape[1], 0.0, positions.dtype, False, do_norm=False)
    launch(
        values,
        None,
        positions.contiguous(),
        rope_table,
        None,
        None,
        None,
        None,
        cache[:, :, 0, :],
        slots.to(torch.int32).contiguous(),
    )


def gather(cache, segments, output):
    """Each segment is (physical block, first row, exclusive end, output row)."""
    if segments.shape[0] == 0:
        return
    fmt = layout(cache)
    page_rows, parts = split_kv_cache(cache, fmt)
    kwargs = fp4_cache_kernel_kwargs(parts) if fmt is V41_FP4_FORMAT else {}
    load_paged_kv_cache_tl(fmt, page_rows, **kwargs)(
        segments,
        output,
        output,
        parts.quantized_data,
        parts.sf_data,
    )
