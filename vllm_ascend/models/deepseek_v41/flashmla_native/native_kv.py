# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Native FlashMLA KV read and write helpers for the shared paged allocator."""

import torch

from vllm_ascend.models.deepseek_v41.flashmla_native.native_vendor import (
    cache_common,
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
