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

from vllm_ascend.models import DEFAULT_DP_TOKEN_POLICY, DPTokenPolicy
from vllm_ascend.utils import get_potential_max_tokens, is_pd_decode_recompute_scheduler_enabled

from .common import engram_enabled


def engram_dp_token_policy(vllm_config: VllmConfig) -> DPTokenPolicy:
    """Size private exchanges from the group topology and shared scheduling limits."""
    engram = getattr(vllm_config, "engram_config", None)
    if engram is None or engram.dp_shared_memory is not False:
        return DEFAULT_DP_TOKEN_POLICY
    group_size = get_engram_dp_size()
    if group_size == 1 or not engram_enabled(vllm_config.model_config.hf_text_config):
        return DEFAULT_DP_TOKEN_POLICY

    scheduler = vllm_config.scheduler_config
    decode_slot = None
    if is_pd_decode_recompute_scheduler_enabled(vllm_config):
        spec = vllm_config.speculative_config
        query_len = 1 + spec.num_speculative_tokens if spec else 1
        decode_tokens = min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * query_len)
        decode_slot = max(get_potential_max_tokens(), decode_tokens)

    # Equal-sized Engram groups partition the (DP, PCP) ranks contiguously.
    # If any group spans DP, even idle peers must agree on oversized prefills.
    spans_dp = vllm_config.parallel_config.prefill_context_parallel_size % group_size != 0
    return DPTokenPolicy(
        requires_sync=spans_dp and (decode_slot is None or decode_slot < scheduler.max_num_batched_tokens),
        decode_slot=decode_slot,
    )


def resolve_dp_shared_memory(requested: bool) -> bool:
    """Share a TP shard when local DP or PCP peers map the same host table."""
    return requested and get_engram_dp_size() > 1


def engram_gathered_num_tokens(decode_slot_floor: int | None = None) -> int:
    """Per-rank token slot for the node-local Engram DP x PCP group."""
    context = get_forward_context()
    # Busy and idle decode ranks need a common floor. Compile warmup and
    # local prefill on the same worker can require a larger exchange.
    slot_floor = 0 if context.additional_kwargs.get("in_profile_run") else (decode_slot_floor or 0)
    dp_metadata = context.dp_metadata
    dp = get_dp_group()
    pcp = get_pcp_group()
    if dp_metadata is None:
        # PCP-only peers share the padded forward length, including idle peers.
        slot = context.additional_kwargs.get("max_tokens_across_pcp")
        if dp.world_size == 1 and pcp.world_size > 1 and slot is not None:
            return max(slot_floor, slot)
        raise RuntimeError("a sharded Engram table needs DP token metadata or a common PCP batch length")
    group = get_engram_dp_group()
    assert group is not None
    # EDP ranks are contiguous in (DP, PCP) order. The metadata has only
    # one entry per DP replica, including when EDP spans multiple PCP peers.
    first_peer = dp.rank_in_group * pcp.world_size + pcp.rank_in_group - group.rank_in_group
    first_dp = first_peer // pcp.world_size
    last_dp = (first_peer + group.world_size - 1) // pcp.world_size
    return max(slot_floor, int(dp_metadata.num_tokens_across_dp_cpu[first_dp : last_dp + 1].max()))


def gather_engram_hashes(
    hash_ids: torch.Tensor, *, dp_shared_memory: bool = False, decode_slot_floor: int | None = None
) -> torch.Tensor:
    """Collect the n-gram ids of every DP x PCP rank using one split table.

    Replicas are padded to a common token slot, including when recompute
    decode skips DP metadata synchronization and local graph sizes differ.
    """
    dp_group = get_engram_dp_group()
    if dp_group is None or dp_shared_memory:
        return hash_ids
    slot = engram_gathered_num_tokens(decode_slot_floor)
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
