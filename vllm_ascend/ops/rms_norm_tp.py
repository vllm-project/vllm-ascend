# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel helpers for the FP32 RMSNormCast custom operator.

The custom AscendC operator itself is single-card.  This module provides the
framework-level TP composition used by vLLM-Ascend:

  * ``all_reduce`` (production default): local sum of squares is reduced with
    HCCL/NCCL/gloo, then the single-card tail is applied by the custom op.
  * ``replicated`` (fallback): every rank holds the full hidden dimension and
    the custom op is called directly, with no communication.
  * ``gather`` (numerical reference only): all-gather squared activations and
    reuse the full-hidden mean; bitwise equal to the single-card FP32 chain.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

MODES = ("all_reduce", "replicated", "gather")


def _group(group):
    return group if group is not None else dist.group.WORLD


def _padded_all_gather(t: torch.Tensor, sizes, group) -> torch.Tensor:
    maxlen = max(sizes)
    padded = F.pad(t, (0, maxlen - t.shape[-1]))
    buffers = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(buffers, padded, group=group)
    return torch.cat([b[..., :s] for b, s in zip(buffers, sizes)], dim=-1)


def _local_sum(x: torch.Tensor) -> torch.Tensor:
    x32 = x.float()
    return (x32 * x32).sum(-1, keepdim=True)


def rms_norm_tp(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group=None,
    mode: str = "all_reduce",
    use_custom_op: bool = True,
):
    """RMSNorm over the last dimension with tensor-parallel shards.

    ``x`` and ``weight`` contain this rank's hidden shard.  ``replicated``
    expects the full hidden dimension on every rank.  Returns the normalized
    shard in the input dtype.
    """
    if mode not in MODES:
        raise ValueError(f"unknown TP RMSNorm mode: {mode}")
    if mode == "replicated":
        if use_custom_op:
            from vllm_ascend.ops.rms_norm import rms_norm_cast_pair

            pair = rms_norm_cast_pair(x, weight, eps)
            if pair is not None:
                return pair[0]
        x32 = x.float()
        var = x32.pow(2).mean(-1, keepdim=True)
        return ((x32 * torch.rsqrt(var + eps)) * weight.float()).to(x.dtype)

    group = _group(group)
    world = dist.get_world_size(group)
    sizes = [x.shape[-1]] * world
    gathered = [torch.zeros(1, dtype=torch.float32, device=x.device) for _ in range(world)]
    mine = torch.tensor([float(x.shape[-1])], dtype=torch.float32, device=x.device)
    dist.all_gather(gathered, mine, group=group)
    sizes = [int(t.item()) for t in gathered]
    hidden = sum(sizes)

    x32 = x.float()
    sq = x32 * x32
    if mode == "gather":
        full_sq = _padded_all_gather(sq, sizes, group)
        var = full_sq.mean(-1, keepdim=True)
    else:
        local = sq.sum(-1, keepdim=True)
        dist.all_reduce(local, op=dist.ReduceOp.SUM, group=group)
        var = local * (1.0 / float(hidden))
    inv = torch.rsqrt(var + eps)
    return ((x32 * inv) * weight.float()).to(x.dtype)
