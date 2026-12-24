# SPDX-License-Identifier: Apache-2.0
"""Two-level MoE token exchange primitives for contiguous 4-rank UB domains.

Each cross-domain lane transfers quantized activations and routing metadata
once per domain, and only the intra-domain stage expands tokens by local
expert ownership.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist

UB_DOMAIN_SIZE = 4


@dataclass(frozen=True)
class DomainLaneLayout:
    """Uniform per-lane row counts across cross-domain peer ranks."""

    sizes: list[int]
    rank: int

    @property
    def local_rows(self) -> int:
        return self.sizes[self.rank]

    @property
    def num_domains(self) -> int:
        return len(self.sizes)

    def gather(self, packet: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        if packet.shape[0] != self.local_rows:
            raise RuntimeError("Unexpected change in per-lane rows inside one forward")
        out = packet.new_empty((self.num_domains * self.local_rows, packet.shape[1]))
        dist.all_to_all_single(
            out,
            packet.repeat(self.num_domains, 1),
            self.sizes,
            self.sizes,
            group=group,
        )
        return out

    def reduce(self, partial: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        parts = torch.empty_like(partial)
        dist.all_to_all_single(parts, partial.contiguous(), group=group)
        return parts.view(self.num_domains, self.local_rows, partial.shape[1]).sum(dim=0)


def pack_quantized_routes(
    activations: torch.Tensor,
    scales: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack quantized activations, scales, int32 expert IDs, and float32 weights per row."""
    rows = activations.shape[0]
    parts = [
        tensor.contiguous().view(torch.uint8).reshape(rows, -1)
        for tensor in (activations, scales, expert_ids.to(torch.int32), expert_weights.to(torch.float32))
    ]
    return torch.cat(parts, dim=1)


def extract_domain_routes(
    packet: torch.Tensor,
    domain_index: int,
    *,
    data_bytes: int,
    topk: int,
    experts_per_domain: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice packed payloads and mask expert routes outside ``domain_index``.

    Out-of-domain expert slots are mapped to sentinel ``experts_per_domain`` with
    zero routing weight so intra-domain permutation can discard them without
    re-transferring payloads.
    """
    expected_width = data_bytes + 8 * topk
    if packet.shape[1] != expected_width:
        raise ValueError(f"Expected packed route width {expected_width}, got {packet.shape[1]}")
    ids = packet[:, data_bytes : data_bytes + topk * 4].contiguous().view(torch.int32)
    weights = packet[:, data_bytes + topk * 4 :].contiguous().view(torch.float32)
    local_ids = ids - domain_index * experts_per_domain
    owned = (local_ids >= 0) & (local_ids < experts_per_domain)
    return (
        packet[:, :data_bytes].contiguous(),
        torch.where(owned, local_ids, experts_per_domain),
        torch.where(owned, weights, 0.0),
    )


def pipelined_unpermute_reduce_scatter(
    hidden_states: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    reduce_group: dist.ProcessGroup,
    splits: int,
    unpermute_fn,
) -> torch.Tensor:
    """Overlap chunked MoE token unpermute with asynchronous reduce-scatter stripes."""
    if splits <= 1:
        raise ValueError(f"splits must be > 1, got {splits}")
    total_rows, topk = topk_weights.shape
    world_size = dist.get_world_size(group=reduce_group)
    if total_rows % (splits * world_size) != 0:
        raise ValueError(f"total_rows ({total_rows}) must be divisible by splits * world_size ({splits * world_size})")
    chunk_rows = total_rows // splits
    local_chunk_rows = chunk_rows // world_size
    hidden_size = hidden_states.shape[-1]
    out = hidden_states.new_empty((total_rows // world_size, hidden_size))
    weights_cast = topk_weights.to(hidden_states.dtype)
    pending: list[dist.Work] = []
    for idx in range(splits):
        row_start = idx * chunk_rows
        row_end = row_start + chunk_rows
        unpermuted = unpermute_fn(
            permuted_tokens=hidden_states,
            sorted_indices=expanded_row_idx[row_start * topk : row_end * topk],
            probs=weights_cast[row_start:row_end],
        )
        dst = out[idx * local_chunk_rows : (idx + 1) * local_chunk_rows]
        work = dist.reduce_scatter_tensor(dst, unpermuted, group=reduce_group, async_op=True)
        if work is not None:
            pending.append(work)
    for work in pending:
        work.wait()
    return out
