# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend C1 candidate-block selection operators."""

import torch


def candidate_block_max(
    logits: torch.Tensor,
    visible: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aligned BF16 block scores and the valid block count per query."""
    from vllm_ascend.ops.tilelang._candidate_blocks import candidate_block_max_tl

    rows, width = logits.shape
    blocks = (width + block_size - 1) // block_size
    score_alignment = 1024 // logits.element_size()
    score_stride = (blocks + score_alignment - 1) // score_alignment * score_alignment
    scores = logits.new_empty((rows, score_stride))
    # TileLang writes the int32 count vector in groups of four.
    counts = visible.new_empty(((rows + 3) // 4 * 4,))
    candidate_block_max_tl(width, block_size)(logits, visible, scores[:, :blocks], counts)
    return scores, counts[:rows]


def candidate_compact_lengths(
    candidates: torch.Tensor,
    visible: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Count visible tokens in each row's ordered candidate blocks."""
    from vllm_ascend.ops.tilelang._candidate_blocks import get_candidate_compact_lens_tl

    compact = torch.empty_like(visible)
    get_candidate_compact_lens_tl(candidates.shape[1], block_size)(candidates, visible, compact)
    return compact


def restore_candidate_indices_(
    indices: torch.Tensor,
    candidates: torch.Tensor,
    offsets: torch.Tensor,
    block_size: int,
    *,
    has_offset: bool = False,
) -> None:
    """Rewrite compact candidate token indices to logical positions in place.

    Supply a contiguous int32 row vector for offsets. Its values are read
    only when has_offset is True.
    """
    from vllm_ascend.ops.tilelang._candidate_blocks import restore_candidate_indices_inplace_tl

    restore_candidate_indices_inplace_tl(indices.shape[1], candidates.shape[1], block_size, has_offset)(
        indices, candidates, offsets
    )
