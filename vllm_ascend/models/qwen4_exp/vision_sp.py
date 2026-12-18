# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel image attention for Qwen4Exp Mooncake encoders."""

from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.model_executor.models.vision import run_dp_sharded_mrope_vision_model

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


@dataclass(frozen=True)
class _QueryPlan:
    group: GroupCoordinator
    sizes: list[int]
    shard_sizes: list[int]
    cu_seqlens: torch.Tensor


# The visual transformer does not pass custom arguments through its blocks.
# Scope the plan to one forward, including when a layer raises.
_QUERY_PLAN: ContextVar[_QueryPlan | None] = ContextVar("qwen4_vision_query_plan", default=None)


class _QueryParallelAttention(nn.Module):
    """Split each image after RoPE, restore its positions before the output projection."""

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs) -> torch.Tensor:
        plan = _QUERY_PLAN.get()
        if plan is None:
            return self.attention(query=query, key=key, value=value, **kwargs)

        rank = plan.group.rank_in_group
        world_size = plan.group.world_size
        parts = [
            image.narrow(1, rank * size, size) for image, size in zip(query.split(plan.sizes, dim=1), plan.shard_sizes)
        ]
        local_query = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)).contiguous()
        # FIA scales local Q endpoints by the same KV/Q ratio (world_size) for every image.
        kwargs["cu_seqlens"] = plan.cu_seqlens
        result = self.attention(query=local_query, key=key, value=value, **kwargs)
        local = result.squeeze(0).contiguous()
        gathered = local.new_empty((world_size * local.shape[0], *local.shape[1:]))
        torch.distributed.all_gather_into_tensor(gathered, local, group=plan.group.device_group)
        if len(parts) > 1:
            # Convert rank-major [A0 B0 A1 B1 ...] to image-major [A0 A1 ... B0 B1 ...].
            by_rank = [chunk.split(plan.shard_sizes) for chunk in gathered.chunk(world_size)]
            gathered = torch.cat([part for image in zip(*by_rank) for part in image], dim=0)
        return gathered.unsqueeze(0)


def configure_vision_sp(visual: nn.Module) -> None:
    """Wrap only the parameter-free attention kernels on this encoder instance."""
    from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention

    if visual.deepstack_visual_indexes or visual.spatial_merge_unit != 4:
        raise ValueError("Vision SP requires 2x2 image merging without DeepStack")
    for block in visual.blocks:
        attention = block.attn.attn
        if not isinstance(attention, AscendMMEncoderAttention) or attention.state_dict():
            raise ValueError("Vision SP requires stateless Ascend image attention")
        block.attn.attn = _QueryParallelAttention(attention)


def run_vision_sp(
    visual: nn.Module,
    pixels: torch.Tensor,
    grids: list[list[int]],
    min_tokens: int,
    group: GroupCoordinator,
    *,
    prefer_whole_images: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Choose the same image or query partition on every rank using the global grids."""
    world_size = group.world_size
    if world_size < 1 or not 0 <= group.rank_in_group < world_size:
        raise ValueError("Invalid Vision SP encoder group")
    if not grids:
        return ()
    sizes = [math.prod(grid) for grid in grids]
    if any(t != 1 or h % 2 or w % 2 for t, h, w in grids) or sum(sizes) != pixels.shape[0]:
        raise ValueError("Expected one 2x2-aligned grid per image matching the patch sequence")
    lengths = [size // visual.spatial_merge_unit for size in sizes]
    if world_size == 1:
        return visual(pixels, grid_thw=grids).split(lengths)
    # With replicated vision weights we can gather merged embeddings once
    # instead of gathering outputs after every attention layer. Keep the
    # usual path if one image exceeds the average patch budget per rank.
    if prefer_whole_images and max(sizes) * world_size <= pixels.shape[0]:
        return run_dp_sharded_mrope_vision_model(visual, pixels, grids, rope_type="rope_3d")
    # Per-image divisibility is required even if the total patch count divides evenly.
    # Otherwise FIA would recover incorrect KV boundaries for some images.
    if min(lengths) < min_tokens or any(size % world_size for size in sizes):
        if group.rank_in_group == 0:
            output = visual(pixels, grid_thw=grids).contiguous()
        else:
            output = torch.empty((sum(lengths), visual.out_hidden_size), dtype=visual.dtype, device=pixels.device)
        torch.distributed.broadcast(output, src=group.ranks[0], group=group.device_group)
    else:
        shard_sizes = [size // world_size for size in sizes]
        offsets = torch.tensor([0, *shard_sizes], dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32)
        token = _QUERY_PLAN.set(_QueryPlan(group, sizes, shard_sizes, offsets))
        try:
            output = visual(pixels, grid_thw=grids)
        finally:
            _QUERY_PLAN.reset(token)
    return output.split(lengths)
