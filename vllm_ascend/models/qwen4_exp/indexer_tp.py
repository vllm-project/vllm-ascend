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


# Measured on A3 with TP2/4/8, including schedule preparation and the
# gather of 512 INT32 group IDs per row. All lengths are uncompressed.
# Columns: minimum cached history, minimum Q, minimum Q if only one
# request can pay for a second LI-v2 launch for the local requests.
_MIN_QUERY_ROWS = (
    (98304, 512, 1024),
    (65536, 768, 1024),
    (32768, 1024, 1536),
    (16384, 1280, 2048),
    (8192, 2048, 3072),
    (4096, 2560, 4096),
    (0, 3584, 6144),
)


class _Span(NamedTuple):
    request: int
    start: int
    end: int
    kv_end: int


def _partition(plan: QSARequestPlan, tp: int) -> tuple[list[list[_Span]], list[_Span]] | None:
    # Pure prefill has a single contiguous Union batch. It has already
    # synchronized the live KV lengths, including any cached prefix.
    lengths = plan.prepared_union_batches[0].seq_lens_cpu.tolist()
    split: list[_Span] = []
    local: list[_Span] = []
    has_large_request = False
    for request, length in zip(plan.requests, lengths, strict=True):
        start, end = request.query_start, request.query_end
        rows = end - start
        prefix = length - rows
        if prefix < 0:
            return None
        _, minimum, with_local = next(entry for entry in _MIN_QUERY_ROWS if prefix >= entry[0])
        span = _Span(request.request_index, start, end, length)
        if rows >= minimum:
            split.append(span)
            has_large_request |= rows >= with_local
        else:
            local.append(span)

    if not split or (local and len(split) == 1 and not has_large_request):
        return None

    shards: list[list[_Span]] = [[] for _ in range(tp)]
    rotation = 0
    for request_index, start, end, length in split:
        # Pair the earliest and latest chunks to balance causal work.
        # Assign extra rows round-robin across requests so total shard
        # sizes differ by at most one, even for non-divisible chunks.
        size, remainder = divmod(end - start, 2 * tp)
        for part in range(2 * tp):
            rank = min(part, 2 * tp - 1 - part)
            order = (rank - rotation) % tp + (tp if part >= tp else 0)
            stop = start + size + int(order < remainder)
            shards[rank].append(_Span(request_index, start, stop, length - (end - stop)))
            start = stop
        rotation = (rotation + remainder) % tp
    return shards, local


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
    for span, start, end in zip(spans, offsets, offsets[1:]):
        torch.arange(span.start, span.end, out=rows[start:end])
    # Each chunk is a causal suffix of its own KV view. Preserve the
    # partially filled compression group at the end of *each* chunk.
    inputs = torch.tensor(
        offsets + [s.kv_end // ratio for s in spans] + [s.kv_end % ratio for s in spans] + [s.request for s in spans],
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
    local: _Batch | None
    gather_rows: int
    restore: torch.Tensor

    def select(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int) -> torch.Tensor:
        groups = self.shard.select(query, key, weights, topk)
        if groups.shape[0] < self.gather_rows:
            # Pad the *output* only. No synthetic queries reach LI-v2.
            groups = torch.nn.functional.pad(groups, (0, 0, 0, 0, 0, 1), value=-1)
        gathered, work = all_gather_async(groups, self.group, async_op=self.local is not None)
        if self.local is not None:
            # Overlap the gather with an identical local batch on every rank.
            # Mixing these queries into rank-dependent shards can change top-k ties.
            local = self.local.select(query, key, weights, topk)
            work.wait()
            gathered = torch.cat((gathered, local))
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
        or len(plan.prepared_union_batches) != 1
        or (heads, head_dim, topk, ratio) != (4, 128, 512, 4)
    ):
        return None

    partition = _partition(plan, tp)
    if partition is None:
        return None

    import cann_ops_transformer  # noqa: F401

    shards, local = partition
    sharded_rows = rows - sum(span.end - span.start for span in local)
    gather_rows = (sharded_rows + tp - 1) // tp
    restore = torch.empty(rows, dtype=torch.int64, device="cpu", pin_memory=table.device.type == "npu")
    for rank, spans in enumerate([*shards, local]):
        offset = rank * gather_rows
        for span in spans:
            stop = offset + span.end - span.start
            torch.arange(offset, stop, out=restore[span.start : span.end])
            offset = stop
    return TPIndexerPlan(
        group,
        _prepare_batch(shards[group.rank_in_group], table, heads, head_dim, topk, ratio),
        _prepare_batch(local, table, heads, head_dim, topk, ratio) if local else None,
        gather_rows,
        restore.to(table.device, non_blocking=True),
    )
