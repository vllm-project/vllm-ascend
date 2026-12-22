# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged token writes shared by dense and sparse MLA."""

import torch

from vllm_ascend.device.device_op import DeviceOperator


def write_paged_cache(cache: torch.Tensor, updates: torch.Tensor, slots: torch.Tensor) -> None:
    """Write flat token rows into [pages, page_size, 1, width] without copying the destination."""
    if cache.is_contiguous():
        DeviceOperator.scatter_cache(cache.view(-1, updates.shape[-1]), slots.view(-1, 1), updates)
        return

    # Only the strided path needs the Triton writer. Flattening a padded page
    # would either lose its stride or create a detached copy of the KV cache.
    from vllm_ascend.attention.dsa_attn_kv_plan import write_dsa_cache

    if cache.element_size() == updates.element_size() == 1 and cache.dtype != torch.int8:
        write_dsa_cache(cache.view(torch.int8), updates.view(torch.int8), slots)
    else:
        write_dsa_cache(cache, updates, slots)
