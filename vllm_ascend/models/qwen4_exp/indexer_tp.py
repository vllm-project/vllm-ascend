# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel BF16 LightningIndexerV2 for QSA prefill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_ascend.distributed.utils import all_gather_async

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

    from .attention_dispatch import QSARequestPlan


# Measured on A3 with TP2/4/8, including input preparation and the gather of
# 512 INT32 group IDs per row. Lengths are uncompressed cached-history tokens.
# A hit enables one LI-v2 call for the whole pure-prefill batch.
_MIN_QUERY_ROWS = (
    (98304, 512),
    (65536, 768),
    (32768, 1024),
    (16384, 1536),
    (8192, 2304),
    (4096, 2560),
    (0, 4096),
)


def _split_lengths(plan: QSARequestPlan) -> list[int] | None:
    # Pure prefill has one contiguous Union batch. Its CPU lengths include the
    # synchronized live KV length and any cached prefix.
    if len(plan.prepared_union_batches) != 1:
        return None
    lengths: list[int] = plan.prepared_union_batches[0].seq_lens_cpu.tolist()
    if len(lengths) != len(plan.requests):
        return None

    should_split = False
    for request, length in zip(plan.requests, lengths, strict=True):
        rows = request.query_end - request.query_start
        prefix = length - rows
        if rows <= 0 or prefix < 0:
            return None
        if not should_split:
            minimum = next(minimum for history, minimum in _MIN_QUERY_ROWS if prefix >= history)
            should_split = rows >= minimum
    return lengths if should_split else None


def _partition(
    plan: QSARequestPlan,
    lengths: list[int],
    group: GroupCoordinator,
    gather_rows: int,
    ratio: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    tp, rank = group.world_size, group.rank_in_group
    rows = plan.covered_rows
    # Distribute the remainder of each request starting at query_start % tp.
    # Across the batch only the first rows % tp ranks get one extra row.
    local_rows = (rows + tp - 1 - rank) // tp
    # Each request contributes at most two spans to the local LI-v2 call.
    max_spans = 2 * len(lengths)
    fields_start = rows + local_rows
    # One leading zero, then four INT32 fields per span alongside the row maps.
    host = torch.empty(
        fields_start + 1 + 4 * max_spans, dtype=torch.int32, device="cpu", pin_memory=device.type == "npu"
    )
    data = host.numpy()
    restore, query_rows = data[:rows], data[rows:fields_start]
    indices: np.ndarray = np.arange(gather_rows * tp, dtype=np.int32)
    cursors = [0] * tp
    offsets = [0]
    compressed: list[int] = []
    residuals: list[int] = []
    requests: list[int] = []
    for request, length in zip(plan.requests, lengths, strict=True):
        start, end = request.query_start, request.query_end
        rotation = start % tp
        size, remainder = divmod(end - start, 2 * tp)
        # Pair the first and last Q chunks, omitting empty spans of small requests.
        for part in range(2 * tp):
            owner = min(part, 2 * tp - 1 - part)
            order = (owner - rotation) % tp + (tp if part >= tp else 0)
            width = size + int(order < remainder)
            if not width:
                continue
            stop = start + width
            position = cursors[owner]
            cursors[owner] += width
            source = owner * gather_rows + position
            restore[start:stop] = indices[source : source + width]
            if owner == rank:
                query_rows[position : position + width] = indices[start:stop]
                # Expose only the causal KV prefix ending at this span.
                kv_end = length - (end - stop)
                offsets.append(position + width)
                compressed.append(kv_end // ratio)
                residuals.append(kv_end % ratio)
                requests.append(request.request_index)
            start = stop

    count = len(requests)
    used = fields_start + 1 + 4 * count
    data[fields_start:used] = offsets + compressed + residuals + requests
    # Copy the populated prefix once. All layers in this step share its views.
    sizes = [rows, local_rows, count + 1, count, count, count]
    return host[:used].to(device, non_blocking=True).split(sizes)


@dataclass
class TPIndexerPlan:
    group: GroupCoordinator
    rows: torch.Tensor
    kwargs: dict[str, Any]
    gather_rows: int
    restore: torch.Tensor

    def select_local(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int) -> torch.Tensor:
        # QSA score weights are constant over all rows and heads.
        groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
            query.index_select(0, self.rows), key, weights[: self.rows.numel()], topk, **self.kwargs
        )
        return groups

    def select(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int) -> torch.Tensor:
        groups = self.select_local(query, key, weights, topk)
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
    """Prepare one rank's query rows and causal KV views once per prefill step."""
    tp = group.world_size
    if (
        tp not in (2, 4, 8)
        or plan.decode_spans
        or plan.covered_rows != rows
        or rows < tp
        or (heads, head_dim, topk, ratio) != (4, 128, 512, 4)
    ):
        return None

    seq_lens = _split_lengths(plan)
    if seq_lens is None:
        return None

    gather_rows = (rows + tp - 1) // tp
    restore, row_ids, cu_q, lengths, residuals, requests = _partition(
        plan, seq_lens, group, gather_rows, ratio, table.device
    )
    # The A3 four-head BF16 kernel partitions work on device. Its optional
    # precomputed schedule only applies to the fast path with at least 8 heads.
    kwargs = dict(
        cu_seqlens_q=cu_q,
        seqused_k=lengths,
        cmp_residual_k=residuals,
        block_table=table.index_select(0, requests),
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
        return_value=0,
    )
    return TPIndexerPlan(group, row_ids, kwargs, gather_rows, restore)
