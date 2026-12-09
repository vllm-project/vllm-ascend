# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model opt-in and TP padded gather for prefill-row sharding of DSA indexer scoring."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import CUDAGraphMode


@dataclass(frozen=True)
class IndexerPrefillRowShardPolicy:
    """One model's measured opt-in to TP prefill-row sharding of its indexer.

    The declaring indexer projects query and weights with replicated layers
    and holds a complete K cache on every rank, so any rank can score any
    prefill row. ``min_rows_per_rank`` and ``min_cost`` are the floors below
    which the duplicate scoring being removed costs less than the TP gather
    being added; the shared DSA backend declines such batches. ``min_cost``
    counts scored compressed-key pairs over the whole batch and does not
    depend on the TP size.
    """

    min_rows_per_rank: int
    min_cost: int


# ``hf_config.model_type`` -> the policy that model's indexer declared at import.
_INDEXER_PREFILL_ROW_SHARD_POLICIES: dict[str, IndexerPrefillRowShardPolicy] = {}


def declare_indexer_prefill_row_shard(model_type: str, policy: IndexerPrefillRowShardPolicy) -> Callable[[type], type]:
    """Class decorator: an indexer publishes ``policy`` for ``model_type``."""

    def declare(indexer_cls: type) -> type:
        _INDEXER_PREFILL_ROW_SHARD_POLICIES[model_type] = policy
        return indexer_cls

    return declare


def get_indexer_prefill_row_shard_policy(model_type: str) -> IndexerPrefillRowShardPolicy | None:
    """The policy ``model_type``'s indexer declared, or None when it did not opt in."""
    return _INDEXER_PREFILL_ROW_SHARD_POLICIES.get(model_type)


# Planner skew cap: reject splits whose padded gather (tp x largest slice)
# exceeds this multiple of the batch's row count. Bounds the gather workspace
# at 2x capacity rows instead of tp x capacity, so the workspace worst case is
# (1 + 2) * capacity * width * 4B (48 MiB at TP8 / 8192 rows / 512 int32
# columns) instead of (1 + tp) * ... (144 MiB). No-op at TP2, where the
# largest possible slice already fits the bound.
PREFILL_SHARD_GATHER_MAX_SKEW = 2

# One (scratch, gather) pair per device, shared by every C4 indexer layer and
# the MTP draft layers; layers execute sequentially within a step.
_PREFILL_SHARD_EXCHANGE_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def prefill_shard_exchange_supported(parallel_config: Any, cudagraph_mode: Any) -> bool:
    """Config-level precheck: can the sharded exchange ever run here?

    The per-batch floors (row count, cumulative cost, skew) are judged at
    planning time; this deployment-shape predicate only gates the workspace
    reservation made at model-build time.
    """
    return (
        parallel_config.tensor_parallel_size > 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and cudagraph_mode != CUDAGraphMode.FULL
    )


def ensure_prefill_shard_exchange_workspace(
    device: torch.device, capacity: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single scratch/gather pair per device, shared by every indexer layer.

    Allocated once per process at builder init -- before the memory profile
    on every model runner (MRv2 profiles with skip_attn and never executes
    the exchange), so the KV-cache budget always accounts for the worst
    sharded step. Gather rows follow the planner skew cap (2x capacity)
    rather than tp x capacity.
    """
    workspace = _PREFILL_SHARD_EXCHANGE_WORKSPACE.get(device)
    if workspace is None:
        workspace = (
            torch.empty((capacity, width), dtype=torch.int32, device=device),
            torch.empty((PREFILL_SHARD_GATHER_MAX_SKEW * capacity, width), dtype=torch.int32, device=device),
        )
        _PREFILL_SHARD_EXCHANGE_WORKSPACE[device] = workspace
    assert workspace[0].shape[1] == width, "shared prefill-shard exchange workspace width mismatch"
    return workspace


def exchange_prefill_shard_topk(
    local_topk: torch.Tensor,
    shard_sizes: tuple[int, ...],
    leading_topk: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather per-rank TopK slices and restore the global row order.

    Ascend's TP communicator has no variadic all_gatherv, so every rank pads
    its slice to the largest per-rank row count; the regular
    all_gather_into_tensor then writes straight into the preallocated
    workspace and each rank trims by rank offsets. The padding rows never
    leave this exchange. ``leading_topk`` (replicated decode rows) is
    prepended locally instead of being gathered.
    """
    from vllm.distributed import get_tp_group

    world_size = len(shard_sizes)
    num_rows = local_topk.shape[0]
    max_rows = max(shard_sizes)
    assert num_rows <= max_rows, "local TopK rows exceed the prefill shard capacity"
    tail_shape = local_topk.shape[1:]
    width = 1
    for s in tail_shape:
        width *= s
    # A workspace first created here (builder init normally reserves it for
    # the maximum batch) has to hold tp x the largest slice once every rank is
    # padded to it, so its capacity does not rely on the planner's skew cap.
    scratch, gather_out = ensure_prefill_shard_exchange_workspace(
        local_topk.device, max(sum(shard_sizes), world_size * max_rows), width
    )
    assert gather_out.shape[0] >= world_size * max_rows, "exchange workspace smaller than the planned shard"
    local = scratch[:max_rows]
    local[:num_rows].copy_(local_topk.reshape(num_rows, width))
    if num_rows < max_rows:
        local[num_rows:].fill_(-1)
    gathered = gather_out[: world_size * max_rows]
    torch.distributed.all_gather_into_tensor(gathered, local, group=get_tp_group().device_group)
    chunks = []
    total_rows = 0
    if leading_topk is not None:
        chunks.append(leading_topk.reshape(leading_topk.shape[0], width))
        total_rows += leading_topk.shape[0]
    for rank, size in enumerate(shard_sizes):
        if size:
            chunks.append(gathered[rank * max_rows : rank * max_rows + size])
            total_rows += size
    return torch.cat(chunks, dim=0).reshape(total_rows, *tail_shape)
