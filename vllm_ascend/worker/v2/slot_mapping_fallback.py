# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton-free fallback for AscendBlockTables.compute_slot_mappings.

Triton-Ascend targets Atlas A2/A3 and 950 devices (RFC #15577); on other
profiles (e.g. Ascend 310P) the _compute_slot_mappings_kernel cannot run,
and the vLLM-Omni AR worker crashes at startup when it reaches this path
(vllm-project/vllm-omni#11134, discussed in vllm-project/vllm-ascend#21381).

Math mirrors _compute_slot_mappings_kernel for the non-DCP path:
    slot = block_table[req_state_idx, pos // kv_block_size] * kv_block_size
           + pos % kv_block_size
Implemented as a single vectorized gather; rows with idx_mapping == -1
(dummy draft runs) and padding positions emit PAD_ID. Availability is
cached per process: Triton support and the hardware profile are static.
"""

from __future__ import annotations

import functools

import torch


@functools.lru_cache(maxsize=1)
def triton_unavailable() -> bool:
    try:
        from vllm.triton_utils import HAS_TRITON

        if not HAS_TRITON:
            return True
    except (ImportError, AttributeError):
        return True
    try:
        from vllm_ascend.device.hardware_profile import (
            HardwareCapability,
            get_current_hardware_profile,
        )

        profile = get_current_hardware_profile()
        if not profile.supports(HardwareCapability.TRITON_BATCH_MEMCPY):
            # Profiles without Triton-derived capabilities (e.g. 310P) use the
            # native fallback even when a Triton package is installed.
            return True
    except (ImportError, AttributeError):
        pass
    return False


def compute_slot_mappings_fallback(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    num_tokens_padded: int,
    block_tables_gpu: list[torch.Tensor],
    block_table_strides: list[int],
    block_sizes: list[int],
    slot_mappings: torch.Tensor,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    pad_id: int,
    slot_mapping_enabled: bool,
) -> torch.Tensor:
    """Vectorized torch replacement covering cp_size == 1, non-DCP groups.

    Mirrors _compute_slot_mappings_kernel for the non-DCP path:
        slot = block_table[req_state, pos // kv_block_size] * kv_block_size
               + pos % kv_block_size
    Multiple KV cache groups are handled per token via its group's
    idx_mapping row (group_id = idx_mapping value space is per-request state
    mapped groups; each token uses the group its request belongs to).
    When slot_mapping_enabled is False the mapping is filled with PAD_ID,
    matching the kernel's disabled behavior.
    """
    if cp_size != 1:
        raise NotImplementedError(f"compute_slot_mappings_fallback only supports cp_size == 1; got cp_size={cp_size}")
    num_groups = len(block_tables_gpu)
    num_reqs = idx_mapping.shape[0]
    num_tokens = positions.shape[0]
    device = positions.device

    slot_mappings.fill_(pad_id)
    if num_tokens == 0 or num_groups == 0 or not slot_mapping_enabled:
        return slot_mappings

    req_state_idx = torch.repeat_interleave(
        torch.arange(num_reqs, device=device),
        (query_start_loc[1:] - query_start_loc[:-1]).long(),
        output_size=num_tokens,
    )
    group_idx = idx_mapping[req_state_idx]
    req_state_real = idx_mapping[req_state_idx] >= 0

    pos = positions.to(torch.int64)
    kv_block_size = block_sizes[0]
    block_idx = torch.where(pos >= 0, pos // kv_block_size, torch.zeros_like(pos))
    valid = (pos >= 0) & (block_idx < block_table_strides[0]) & req_state_real
    block_idx = block_idx.clamp_max(block_table_strides[0] - 1)

    block_numbers = block_tables_gpu[0][group_idx, block_idx].to(torch.int32)
    slot_ids = block_numbers * kv_block_size + (pos % kv_block_size).to(torch.int32)
    slot_ids = torch.where(valid, slot_ids, torch.full_like(slot_ids, pad_id))
    slot_mappings[0, :num_tokens] = slot_ids
    return slot_mappings
