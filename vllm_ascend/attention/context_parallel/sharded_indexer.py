# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact candidate exchange for token-sharded lightning indexer caches."""

import torch

MAX_EXACT_FLOAT32_INTEGER = 1 << 24
MAX_GATHERED_CANDIDATE_BYTES = 256 << 20
PACKED_PAIR_BYTES = 8  # INT32 global ID and FP32 score bits.
MIN_SINGLE_TILE_ROWS = 256


def use_local_topk_output(sharded_indexer: bool, dsa_cp: bool, *, turboquant: bool = False) -> bool:
    """Keep producing and shared-index layers in the same shard coordinates.

    PCP prefill selects from a complete KV view and bypasses this decode policy.
    """
    return sharded_indexer and not dsa_cp and not turboquant


def gathered_candidate_row_tile(rows: int, world_size: int, local_k: int) -> int:
    """Budget candidate exchange for long batches using shared host shapes.

    The 256-row guarantee may exceed the nominal budget for large world*K.
    Only shared host-side shapes determine collective boundaries.
    """
    if rows == 0 or local_k == 0:
        return 0
    row_bytes = world_size * local_k * PACKED_PAIR_BYTES
    return max(MIN_SINGLE_TILE_ROWS, MAX_GATHERED_CANDIDATE_BYTES // row_bytes)


def distributed_topk(
    indices, scores, group, topk: int, interleave: int, *, return_local: bool = False, visible_lengths=None
):
    from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates, pack_local_candidates

    # Exchange candidates only. Never gather an indexer's token-history cache.
    rows, local_k = indices.shape[0], indices.shape[-1]
    output = torch.empty((rows, 1, topk), dtype=torch.int32, device=indices.device)
    if rows == 0 or topk == 0:
        return output
    if local_k == 0:
        return output.fill_(-1)
    query_tile = gathered_candidate_row_tile(rows, group.world_size, local_k)
    for start in range(0, rows, query_tile):
        end = min(start + query_tile, rows)
        packed = pack_local_candidates(
            indices[start:end],
            scores[start:end],
            group.world_size,
            group.rank_in_group,
            interleave,
            sort_candidates=True,
            visible_lengths=visible_lengths[start:end] if visible_lengths is not None else None,
        )
        gathered = group.all_gather(packed, dim=0)
        merge_packed_candidates(
            gathered,
            packed.shape[0],
            group.world_size,
            topk,
            local_rank=group.rank_in_group if return_local else None,
            interleave=interleave,
            out=output[start:end],
            presorted=True,
            owner_sharded=return_local,
        )
    return output
