# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Node-local Engram exchange with A5 recompute-decode fixed token slots.

Reuse mainline EDP ownership and row exchange. The A5 scheduler can skip DP
metadata synchronization, so hash gathering must retain its fixed-slot path.
"""

import torch
import torch.distributed as dist
from vllm.config import VllmConfig
from vllm.distributed import get_dp_group, get_engram_dp_group, get_engram_dp_size, get_pcp_group
from vllm.forward_context import get_forward_context

# Upstream #56741 normalized the V4.1 model package name.
from vllm.models.deepseek_v41.common.engram import DEAD_ID
from vllm.models.deepseek_v41.common.engram import (
    engram_head_shard_rank as engram_head_shard_rank,
)

from vllm_ascend.attention.tree_attention.common_tree import max_decode_width
from vllm_ascend.utils import is_pd_decode_recompute_scheduler_enabled


def resolve_dp_shared_memory(requested: bool) -> bool:
    """Share a TP shard when local DP or PCP peers map the same host table."""
    return requested and get_engram_dp_size() > 1


def engram_decode_slot(config: VllmConfig) -> int | None:
    """Recompute decode can skip DP coordination and replay different buckets."""
    if not is_pd_decode_recompute_scheduler_enabled(config):
        return None
    scheduler = config.scheduler_config
    return max(
        config.compilation_config.max_cudagraph_capture_size or 0,
        min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * max_decode_width(config)),
    )


def engram_gathered_num_tokens(num_tokens: int, decode_slot: int | None) -> int:
    """Per-rank token slot for the node-local Engram DP x PCP group."""
    context = get_forward_context()
    if decode_slot is not None and not context.additional_kwargs.get("in_profile_run", False):
        return decode_slot

    dp = get_dp_group()
    if dp.world_size == 1:
        # PCP partitions pad all peers to the same local length.
        return num_tokens
    if context.dp_metadata is None:
        raise RuntimeError("a DP-sharded engram table needs DP token metadata")
    group = get_engram_dp_group()
    assert group is not None
    # Engram groups slice the flattened (DP, PCP) ranks at fixed PP and TP.
    # Metadata has one count per DP rank, even when the group spans PCP peers.
    pcp = get_pcp_group()
    start = dp.rank_in_group * pcp.world_size + pcp.rank_in_group - group.rank_in_group
    first = start // pcp.world_size
    last = (start + group.world_size - 1) // pcp.world_size
    return int(context.dp_metadata.num_tokens_across_dp_cpu[first : last + 1].max())


def gather_engram_hashes(
    hash_ids: torch.Tensor, *, dp_shared_memory: bool = False, decode_slot: int | None = None
) -> torch.Tensor:
    """Collect the n-gram ids of every DP x PCP rank using one split table.

    Replicas are padded to a common token slot, including when recompute
    decode skips DP metadata synchronization and local graph sizes differ.
    """
    dp_group = get_engram_dp_group()
    if dp_group is None or dp_shared_memory:
        return hash_ids
    slot = engram_gathered_num_tokens(hash_ids.shape[0], decode_slot)
    if hash_ids.shape[0] > slot:
        raise ValueError("Engram token count exceeds the DP token slot")
    if hash_ids.shape[0] < slot:
        pad = hash_ids.new_full((slot - hash_ids.shape[0], *hash_ids.shape[1:]), DEAD_ID)
        hash_ids = torch.cat((hash_ids, pad))
    return dp_group.all_gather(hash_ids, dim=0)


def exchange_engram_rows(staged: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Send each padded DP x PCP token block directly to its owning rank.

    Input is [EDP * slot, local_heads, dim], in destination-rank order.
    Each destination receives only its token block from every head owner,
    instead of materializing every destination's block as all-gather does.
    All ranks keep the same slot, including idle ranks with zero valid tokens.
    """
    group = get_engram_dp_group()
    assert group is not None
    dp_size = group.world_size
    slot, remainder = divmod(staged.shape[0], dp_size)
    assert remainder == 0 and 0 <= num_tokens <= slot
    if dp_size == 1:
        return staged[:num_tokens]
    local_heads, dim = staged.shape[1:]
    recv = torch.empty_like(staged)
    dist.all_to_all_single(recv, staged.contiguous(), group=group.device_group)
    # Received chunks are source-rank major; heads are contiguous across EDP.
    rows = recv.view(dp_size, slot, local_heads, dim).permute(1, 0, 2, 3)
    return rows[:num_tokens].reshape(num_tokens, dp_size * local_heads, dim)
