# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP prefill-row sharding of indexer scoring, shared by the DSA and KPool backends.

A model opts in by decorating its indexer class with
``declare_indexer_prefill_row_shard``. The pieces here are the opt-in registry,
the cost-balanced planner, the per-device exchange workspace and the DSA
backend's padded gather; the backends keep their own per-batch gates, metadata
rebasing and exchange (the KPool backend gathers in row chunks, in place).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group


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


# Planner skew cap, passed by the DSA backend only (the KPool backend passes
# no cap; its chunked exchange does not need one): reject splits whose padded
# gather (tp x largest slice) exceeds this multiple of the batch's row count.
# Bounds the DSA gather workspace at 2x capacity rows instead of tp x capacity,
# so the workspace worst case is (1 + 2) * capacity * width * 4B (48 MiB at TP8 /
# 8192 rows / 512 int32 columns) instead of (1 + tp) * ... (144 MiB). No-op at
# TP2, where the largest possible slice already fits the bound.
PREFILL_SHARD_GATHER_MAX_SKEW = 2


def balanced_indexer_row_shard(
    seq_lens_cpu: torch.Tensor,
    query_lens_cpu: torch.Tensor,
    compress_ratio: int,
    tp_size: int,
    min_rows_per_rank: int,
    min_cost: int,
    max_skew: int | None = None,
) -> tuple[int, ...] | None:
    """Contiguous per-rank prefill row counts balanced by scoring work.

    Row cost is the number of compressed keys the row scores,
    ``(first visible key + row offset) // compress_ratio``, so the split
    equalizes scored-key work instead of raw rows; contiguous slices keep the
    request order intact. Declines (``None``) below ``min_rows_per_rank``,
    below the cumulative-cost floor ``min_cost``, or -- when ``max_skew`` is
    given -- when the padded gather implied by the split (``tp x largest
    slice``) exceeds ``max_skew`` times the batch's row count; declined
    batches score the whole batch on the original replicated path.
    """
    query_lens = query_lens_cpu.to(dtype=torch.int64, device="cpu")
    seq_lens = seq_lens_cpu[: query_lens.shape[0]].to(dtype=torch.int64, device="cpu")
    num_rows = int(query_lens.sum().item())
    if tp_size < 2 or num_rows < min_rows_per_rank * tp_size:
        return None

    first_key = torch.repeat_interleave(seq_lens - query_lens + 1, query_lens)
    row_in_request = torch.arange(num_rows, dtype=torch.int64, device="cpu") - torch.repeat_interleave(
        torch.cumsum(query_lens, dim=0) - query_lens,
        query_lens,
    )
    cumulative_cost = torch.cumsum((first_key + row_in_request) // compress_ratio, dim=0)
    total_cost = int(cumulative_cost[-1].item()) if cumulative_cost.numel() else 0
    if total_cost < min_cost:
        return None

    targets = torch.arange(1, tp_size, dtype=torch.int64, device="cpu") * total_cost // tp_size
    boundaries = [0, *torch.searchsorted(cumulative_cost, targets).tolist(), num_rows]
    # Keep >= 1 row per rank; this also handles repeated costs from compression.
    for index in range(1, tp_size):
        boundaries[index] = max(boundaries[index], boundaries[index - 1] + 1)
    for index in range(tp_size - 1, 0, -1):
        boundaries[index] = min(boundaries[index], boundaries[index + 1] - 1)
    sizes = tuple(boundaries[index + 1] - boundaries[index] for index in range(tp_size))
    if max_skew is not None and max(sizes) * tp_size > max_skew * num_rows:
        return None
    return sizes


# One (scratch, gather) pair per device, shared by every indexer layer and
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
    device: torch.device,
    scratch_rows: int,
    width: int,
    gather_rows: int,
    dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single scratch/gather pair per device, shared by every indexer layer.

    Allocated once per process at builder or backend init -- before the memory
    profile on every model runner (MRv2 profiles with skip_attn and never
    executes the exchange), so the KV-cache budget always accounts for the
    worst sharded step. ``scratch_rows`` and ``gather_rows`` are the row counts
    the caller reserves: the DSA backend passes the largest batch and 2x that
    many gather rows (its planner skew cap bounds the padded gather); the
    KPool backend passes ceil(capacity / tp) and tp chunks of that size and
    exchanges in chunks (#23865).
    """
    workspace = _PREFILL_SHARD_EXCHANGE_WORKSPACE.get(device)
    if workspace is None:
        workspace = (
            torch.empty((scratch_rows, width), dtype=dtype, device=device),
            torch.empty((gather_rows, width), dtype=dtype, device=device),
        )
        _PREFILL_SHARD_EXCHANGE_WORKSPACE[device] = workspace
    assert workspace[0].shape[1] == width, "shared prefill-shard exchange workspace width mismatch"
    return workspace


def gather_padded_prefill_shard(
    local_rows: torch.Tensor,
    shard_sizes: tuple[int, ...],
    *,
    capacity: int,
    gather_rows: int,
    group: Any,
) -> torch.Tensor:
    """Pad ``local_rows`` ([rows, width]) to the largest slice, all-gather every
    rank's padded slice through the per-device workspace and return the gathered
    ``[tp x largest slice, width]`` view in rank order.

    The DSA backend's exchange; the KPool backend runs the same padded
    all-gather in row chunks from its own in-place exchange. Ascend's TP
    communicator has no variadic all_gatherv, so every rank pads to the largest
    per-rank row count with -1; the padding rows never leave this exchange.
    ``capacity`` and ``gather_rows`` are the caller's workspace bounds and must
    agree on every call that shares a device.
    """
    world_size = len(shard_sizes)
    num_rows = local_rows.shape[0]
    max_rows = max(shard_sizes)
    assert num_rows <= max_rows, "local TopK rows exceed the prefill shard capacity"
    scratch, gather_out = ensure_prefill_shard_exchange_workspace(
        local_rows.device, capacity, local_rows.shape[1], gather_rows, local_rows.dtype
    )
    assert scratch.shape[0] >= max_rows, "exchange workspace smaller than the largest slice"
    assert gather_out.shape[0] >= world_size * max_rows, "exchange workspace smaller than the planned shard"
    local = scratch[:max_rows]
    local[:num_rows].copy_(local_rows)
    if num_rows < max_rows:
        local[num_rows:].fill_(-1)
    gathered = gather_out[: world_size * max_rows]
    torch.distributed.all_gather_into_tensor(gathered, local, group=group)
    return gathered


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
    world_size = len(shard_sizes)
    num_rows = local_topk.shape[0]
    max_rows = max(shard_sizes)
    tail_shape = local_topk.shape[1:]
    width = 1
    for s in tail_shape:
        width *= s
    # A workspace first created here (builder init normally reserves it for
    # the maximum batch) has to hold tp x the largest slice once every rank is
    # padded to it, so its capacity does not rely on the planner's skew cap.
    capacity = max(sum(shard_sizes), world_size * max_rows)
    gathered = gather_padded_prefill_shard(
        local_topk.reshape(num_rows, width),
        shard_sizes,
        capacity=capacity,
        gather_rows=PREFILL_SHARD_GATHER_MAX_SKEW * capacity,
        group=get_tp_group().device_group,
    )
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
