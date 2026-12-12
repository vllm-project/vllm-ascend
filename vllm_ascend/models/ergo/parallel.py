# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch.nn import functional as F


def split_replicated_ep_input(
    hidden_states: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, rank: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map a replicated TP batch to equal-sized, disjoint EP inputs."""
    tokens = hidden_states.shape[0]
    tokens_per_rank = (tokens + world_size - 1) // world_size
    padding = tokens_per_rank * world_size - tokens
    start = rank * tokens_per_rank
    end = start + tokens_per_rank
    return (
        F.pad(hidden_states, (0, 0, 0, padding))[start:end],
        F.pad(ids, (0, 0, 0, padding))[start:end].to(torch.int32),
        F.pad(weights, (0, 0, 0, padding))[start:end],
        torch.arange(start, end, device=ids.device) < tokens,
    )


def pack_fixed_ep_routes(
    hidden_states: torch.Tensor,
    ids: torch.Tensor,
    valid_tokens: torch.Tensor,
    world_size: int,
    local_experts: int,
) -> torch.Tensor:
    """Pack equal-sized EP send slots, with zero denoting an inactive route."""
    flat_ids = ids.flatten()
    destinations = flat_ids // local_experts
    local_ids = flat_ids.remainder(local_experts) + 1
    ranks = torch.arange(world_size, device=ids.device)[:, None]
    valid_routes = valid_tokens[:, None].expand_as(ids).flatten()
    active = (ranks == destinations) & valid_routes
    inputs = hidden_states.repeat_interleave(ids.shape[1], dim=0)
    slots = inputs.unsqueeze(0).expand(world_size, -1, -1).masked_fill(~active[:, :, None], 0)
    # The local expert id travels in one BF16-exact column with each activation.
    route_codes = torch.where(active, local_ids, 0).to(inputs.dtype)
    return torch.cat((slots, route_codes.unsqueeze(-1)), dim=-1).flatten(0, 1)


def group_fixed_ep_routes(
    received: torch.Tensor, local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    route_codes = received[:, -1].to(torch.long)
    expert_ids = torch.where(route_codes > 0, route_codes - 1, local_experts)
    grouped_ids, order = expert_ids.sort()
    experts = torch.arange(local_experts, device=received.device)
    ends = torch.searchsorted(grouped_ids, experts, right=True)
    counts = torch.diff(ends, prepend=ends.new_zeros(1))
    return (
        received.index_select(0, order)[:, :-1].contiguous(),
        grouped_ids.clamp_max(local_experts - 1),
        counts,
        order,
        grouped_ids < local_experts,
    )
