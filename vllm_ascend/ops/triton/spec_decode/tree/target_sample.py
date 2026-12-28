# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distributed target sampling for a deterministic DFlash2 candidate tree."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _tree_target_sample_kernel(
    logits,
    mapping,
    positions,
    temperatures,
    seeds,
    output,
    winners,
    stride,
    VOCAB: tl.constexpr,
    FIRST_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(mapping + row).to(tl.int32)
    temp = tl.load(temperatures + slot, mask=slot >= 0, other=0.0).to(tl.float32)
    value = tl.load(logits + row * stride + col, col < VOCAB, other=-float("inf")).to(tl.float32)
    if temp > 0:
        # Only the target samples. The input position is the logical query
        # position. A global vocabulary counter makes draws invariant to TP.
        pos = tl.load(positions + row).to(tl.int32)
        seed = tl.load(seeds + slot)
        uniform = tl.rand(tl.randint(seed, pos), col + FIRST_TOKEN)
        uniform = tl.maximum(5.960464477539063e-8, tl.minimum(uniform, 0.9999999403953552))
        value -= tl.log(-tl.log(uniform)) * temp
    # Only return one winner per tile. Avoid a second [B*16, vocab] FP32 buffer.
    score = tl.max(value, axis=0)
    winner = tl.min(tl.where(value == score, col, VOCAB), axis=0)
    offset = row * tl.cdiv(VOCAB, BLOCK) + tile
    tl.store(output + offset, score)
    tl.store(winners + offset, winner)


def tree_target_sample(
    logits: torch.Tensor,
    mapping: torch.Tensor,
    positions: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    *,
    first_token: int,
) -> torch.Tensor:
    """Return one [score, global token ID] per target row for a TP gather.

    At zero temperature take the maximum logit. Otherwise use Gumbel-max
    on the target logits alone. The candidate tree is fixed at this point.
    """
    rows, vocab = logits.shape
    if logits.stride(1) != 1 or mapping.numel() != rows or positions.numel() != rows:
        raise ValueError("Expected one mapping and logical position per vocabulary row")
    if first_token < 0 or vocab == 0 or first_token + vocab > 2**24:
        raise ValueError("Expected a nonempty shard with exactly representable FP32 token IDs")
    block = 2048
    tiles = triton.cdiv(vocab, block)
    output = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
    winners = torch.empty_like(output, dtype=torch.int32)
    _tree_target_sample_kernel[(rows, tiles)](
        logits,
        mapping.contiguous(),
        positions.contiguous(),
        temperatures,
        seeds,
        output,
        winners,
        logits.stride(0),
        vocab,
        first_token,
        block,
        enable_auto_bind_sub_block=False,
    )
    best, tile_ids = output.max(dim=-1, keepdim=True)
    tokens = winners.gather(1, tile_ids)
    return torch.cat([best, (tokens + first_token).float()], dim=1)


def merge_vocab_winners(pairs: torch.Tensor) -> torch.Tensor:
    """Resolve [ranks, rows, 2] maxima, choosing the lowest global ID on ties."""
    scores, tokens = pairs.unbind(-1)
    ties = scores == scores.amax(0, keepdim=True)
    return torch.where(ties, tokens, float("inf")).amin(0).long()
