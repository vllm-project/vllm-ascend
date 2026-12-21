# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel BF16 LightningIndexerV2 for QSA prefill."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm_ascend.distributed.utils import all_gather_async

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

    from .attention_dispatch import QSARequestPlan


# Measured on A3 with TP2/4/8, including schedule preparation and the gather of
# 512 INT32 group IDs per row. Lengths are uncompressed cached-history tokens.
# A hit enables one LI-v2 call for the whole pure-prefill batch.
_MIN_QUERY_ROWS = (
    (98304, 512),
    (65536, 768),
    (32768, 1024),
    (16384, 1280),
    (8192, 2048),
    (4096, 2560),
    (0, 3584),
)


class _Span(NamedTuple):
    request: int
    start: int
    end: int
    kv_end: int


def _partition(plan: QSARequestPlan, tp: int) -> list[list[_Span]] | None:
    # Pure prefill has one contiguous Union batch. Its CPU lengths include the
    # synchronized live KV length and any cached prefix.
    if len(plan.prepared_union_batches) != 1:
        return None
    lengths = plan.prepared_union_batches[0].seq_lens_cpu.tolist()
    if len(lengths) != len(plan.requests):
        return None

    should_split = False
    for request, length in zip(plan.requests, lengths, strict=True):
        rows = request.query_end - request.query_start
        prefix = length - rows
        if rows <= 0 or prefix < 0:
            return None
        minimum = next(minimum for history, minimum in _MIN_QUERY_ROWS if prefix >= history)
        should_split |= rows >= minimum
    if not should_split:
        return None

    # Zig-zag the first and last Q chunks across TP ranks. Small requests may
    # produce fewer than 2*TP non-empty chunks. Omitting empty chunks keeps the
    # LI-v2 metadata valid while every real Q row still has one owner.
    shards: list[list[_Span]] = [[] for _ in range(tp)]
    rotation = 0
    for request, length in zip(plan.requests, lengths, strict=True):
        start, end = request.query_start, request.query_end
        size, remainder = divmod(end - start, 2 * tp)
        for part in range(2 * tp):
            rank = min(part, 2 * tp - 1 - part)
            order = (rank - rotation) % tp + (tp if part >= tp else 0)
            stop = start + size + int(order < remainder)
            if stop > start:
                shards[rank].append(_Span(request.request_index, start, stop, length - (end - stop)))
            start = stop
        rotation = (rotation + remainder) % tp

    # A qualifying request has at least 512 Q rows, so each supported TP rank
    # receives rows. This also ensures every rank invokes LI-v2 with valid
    # non-empty metadata and enters the same AllGather.
    return shards


@dataclass
class _Batch:
    rows: torch.Tensor
    kwargs: dict[str, Any]

    def select(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int) -> torch.Tensor:
        # QSA score weights are constant over all rows and heads.
        groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
            query.index_select(0, self.rows), key, weights[: self.rows.numel()], topk, **self.kwargs
        )
        return groups


def _prepare_batch(spans: list[_Span], table: torch.Tensor, heads: int, head_dim: int, topk: int, ratio: int) -> _Batch:
    device = table.device
    pin = device.type == "npu"
    offsets = list(accumulate((span.end - span.start for span in spans), initial=0))
    rows = torch.empty(offsets[-1], dtype=torch.int64, device="cpu", pin_memory=pin)
    for span, start, end in zip(spans, offsets[:-1], offsets[1:], strict=True):
        torch.arange(span.start, span.end, out=rows[start:end])
    # Each chunk is a causal suffix of its own KV view. Preserve the partially
    # filled compression group at the end of each chunk.
    inputs = torch.tensor(
        offsets
        + [span.kv_end // ratio for span in spans]
        + [span.kv_end % ratio for span in spans]
        + [span.request for span in spans],
        dtype=torch.int32,
        device="cpu",
        pin_memory=pin,
    ).to(device, non_blocking=True)
    cu_q, lengths, residuals, requests = inputs.split([len(offsets), len(spans), len(spans), len(spans)])
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_k=lengths,
        cmp_residual_k=residuals,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        heads, 1, head_dim, topk, batch_size=len(spans), **common
    )
    return _Batch(
        rows.to(device, non_blocking=True),
        dict(metadata=metadata, block_table=table.index_select(0, requests), return_value=0, **common),
    )


@dataclass
class TPIndexerPlan:
    group: GroupCoordinator
    shard: _Batch
    gather_rows: int
    restore: torch.Tensor

    def select(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int) -> torch.Tensor:
        groups = self.shard.select(query, key, weights, topk)
        if groups.shape[0] < self.gather_rows:
            groups = torch.nn.functional.pad(groups, (0, 0, 0, 0, 0, self.gather_rows - groups.shape[0]), value=-1)
        gathered, _ = all_gather_async(groups, self.group, async_op=False)
        return gathered.index_select(0, self.restore)


def prepare_tp_indexer(
    plan: QSARequestPlan,
    table: torch.Tensor,
    rows: int,
    group: GroupCoordinator,
    heads: int,
    head_dim: int,
    topk: int,
    ratio: int,
) -> TPIndexerPlan | None:
    """Build one rank's schedules once per step and share them across layers."""
    tp = group.world_size
    if (
        tp not in (2, 4, 8)
        or plan.decode_spans
        or plan.covered_rows != rows
        or rows < tp
        or (heads, head_dim, topk, ratio) != (4, 128, 512, 4)
    ):
        return None

    shards = _partition(plan, tp)
    if shards is None:
        return None

    import cann_ops_transformer  # noqa: F401

    gather_rows = (rows + tp - 1) // tp
    restore = torch.empty(rows, dtype=torch.int64, device="cpu", pin_memory=table.device.type == "npu")
    for rank, spans in enumerate(shards):
        offset = rank * gather_rows
        for span in spans:
            stop = offset + span.end - span.start
            torch.arange(offset, stop, out=restore[span.start : span.end])
            offset = stop
    return TPIndexerPlan(
        group,
        _prepare_batch(shards[group.rank_in_group], table, heads, head_dim, topk, ratio),
        gather_rows,
        restore.to(table.device, non_blocking=True),
    )
