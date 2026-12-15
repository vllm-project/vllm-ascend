# SPDX-License-Identifier: Apache-2.0
"""Greedy DSpark Markov sampling in draft vocabulary with target-ID feedback."""

import torch


def sample_dspark_block(model, logits: torch.Tensor, seed_ids: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Keep logits in draft space; the Markov embedding always consumes target IDs."""
    batch_size, block_size = logits.shape[:2]
    output = output[:batch_size, : block_size + 1]
    output[:, 0].copy_(seed_ids[:batch_size])
    map_to_target = getattr(model, "map_draft_to_target", None)
    for position in range(block_size):
        embedding = model.markov_embed(output[:, position])
        bias = model.markov_bias(embedding)
        logits[:, position].add_(bias)
        token_ids = logits[:, position].argmax(dim=-1)
        if map_to_target is not None:
            token_ids = map_to_target(token_ids)
        output[:, position + 1].copy_(token_ids)
    return output[:, 1:]
