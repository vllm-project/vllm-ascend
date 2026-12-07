# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent FP8 pages for the Ascend 950 QuantFlashMLA draft backend."""

import torch

from vllm_ascend.attention.attention_c8_mxfp import scatter_mxfp_pa_nz_kv_cache
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.paged_mla_cache_read import load_mla_cache_context_rows, mla_context_slots


def flashmla_cache_shape(impl, spec, component_shape, nope_dim, rope_dim, vllm_config):
    pages, block_size, heads = component_shape
    if (
        getattr(impl, "use_quant_flashmla", False)
        and is_950()
        and spec.is_draft
        and not impl.use_pcp
        and (impl.num_heads == 96 or (impl.use_dcp and impl.num_heads == 12))
        and spec.dtype == torch.float8_e4m3fn
        and (heads, nope_dim, rope_dim, block_size) == (1, 512, 64, 128)
        and vllm_config.kv_transfer_config is None
    ):
        return pages, heads, (nope_dim + rope_dim) // 32, block_size, 32
    return (*component_shape, nope_dim + rope_dim)


def load_quant_flashmla_context_rows(latent, rope, block_table, seq_lens, seq_offset, num_tokens):
    """Return stored FP8 rows in request order, reading only this chunk."""
    if latent.ndim == 4:
        rows = load_mla_cache_context_rows(
            latent.view(torch.int8), rope.view(torch.int8), block_table, seq_lens, seq_offset, num_tokens
        )
        return rows.view(latent.dtype)

    block_size, fragment = latent.shape[-2:]
    if num_tokens == 0:
        return latent.new_empty((0, (latent.size(2) + rope.size(2)) * fragment))
    slots = mla_context_slots(block_table, seq_lens, seq_offset, num_tokens, block_size)
    safe_slots = slots.clamp_min(0)
    pages, offsets = safe_slots // block_size, safe_slots % block_size
    latent_rows = latent.view(torch.int8)[pages, 0, :, offsets, :].flatten(1)
    rope_rows = rope.view(torch.int8)[pages, 0, :, offsets, :].flatten(1)
    rows = torch.cat((latent_rows, rope_rows), dim=1)
    return rows.masked_fill_((slots < 0)[:, None], 0).view(latent.dtype)


def store_quant_flashmla_rows(latent, rope, cache, slots):
    if cache[0].ndim == 5:
        scatter_mxfp_pa_nz_kv_cache(latent, rope, *cache, slots)
    else:
        DeviceOperator.reshape_and_cache(
            key=latent, value=rope, key_cache=cache[0], value_cache=cache[1], slot_mapping=slots
        )
