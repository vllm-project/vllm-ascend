# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Device-only layout helpers for capacity-sized AlltoAllV buffers.

Capacity is storage, not a token count: only the prefix described by device
counts is communicated or passed to expert GMMs. No helper reads routing values
on the host. Shape and bucket arguments are known before model execution.
"""

import torch


def receive_capacity(max_source_tokens: int, ep_size: int, top_k: int, local_experts: int) -> int:
    """Bound concentrated routing, including sources larger than this rank.

    Top-k experts are distinct. Each source token can visit at most
    min(top_k, local_experts) experts on one receiver. Reserve one row even
    for an empty bucket, since the native transport requires nonempty storage.
    """
    if max_source_tokens < 0 or min(ep_size, top_k, local_experts) < 1:
        raise ValueError("Invalid AlltoAllV capacity dimensions")
    return max(1, ep_size * max_source_tokens * min(top_k, local_experts))


def counts_and_offsets(histograms: torch.Tensor, rank: int, local_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [send counts, send offsets, receive counts, receive offsets]."""
    ep_size = histograms.shape[0]
    per_peer = histograms.reshape(ep_size, ep_size, local_experts)
    send_counts = per_peer[rank].sum(dim=1)
    local_counts = per_peer[:, rank, :].contiguous()
    recv_counts = local_counts.sum(dim=1)
    counts = torch.stack(
        (send_counts, send_counts.cumsum(0) - send_counts, recv_counts, recv_counts.cumsum(0) - recv_counts)
    )
    return counts, local_counts


def expert_permutation(local_counts: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort source-major valid rows by local expert, leaving unused rows last.

    right=True skips zero-count intervals. Invalid rows get an expert key
    outside the local range and are masked before any consumer uses them.
    """
    rows = torch.arange(capacity, dtype=torch.int64, device=local_counts.device)
    boundaries = local_counts.reshape(-1).cumsum(0)
    valid = rows < boundaries[-1]
    intervals = torch.searchsorted(boundaries, rows, right=True)
    local_experts = local_counts.shape[1]
    experts = torch.where(valid, intervals.remainder(local_experts), local_experts)
    return torch.argsort(experts, stable=True), valid


def lora_slots_to_ids(indices: torch.Tensor, slot_ids: torch.Tensor | None) -> torch.Tensor:
    """Encode native AlltoAllV metadata using a caller-owned device slot table."""
    if slot_ids is None:
        return indices
    return torch.where(indices >= 0, slot_ids[indices.clamp(min=0)], -1)


def lora_ids_to_slots(adapter_ids: torch.Tensor, slot_ids: torch.Tensor | None) -> torch.Tensor:
    """Decode native AlltoAllV metadata without changing adapter residency."""
    if slot_ids is None:
        return adapter_ids
    matches = (adapter_ids.unsqueeze(-1) == slot_ids) & (adapter_ids.unsqueeze(-1) >= 0)
    return torch.where(matches.any(dim=-1), matches.to(torch.long).argmax(dim=-1), -1)
