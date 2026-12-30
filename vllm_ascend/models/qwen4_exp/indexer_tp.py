# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel BF16 and INT8 LightningIndexerV2 for QSA prefill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_ascend.distributed.utils import all_gather_async

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

    from .attention_dispatch import QSARequestPlan


# Both formats gather 512 INT32 group IDs per row. Use the longest request
# so a batch of short requests does not trigger the gather on row count alone.
_MIN_QUERY_LEN = 4096


def _split_lengths(plan: QSARequestPlan, min_query_len: int) -> list[int] | None:
    # Pure prefill has one contiguous Union batch. Its CPU lengths include the
    # synchronized live KV length and any cached prefix.
    if len(plan.prepared_union_batches) != 1:
        return None
    lengths: list[int] = plan.prepared_union_batches[0].seq_lens_cpu.tolist()
    if len(lengths) != len(plan.requests):
        return None

    max_query_len = 0
    for request, length in zip(plan.requests, lengths, strict=True):
        rows = request.query_end - request.query_start
        prefix = length - rows
        if rows <= 0 or prefix < 0:
            return None
        max_query_len = max(max_query_len, rows)
    return lengths if max_query_len >= min_query_len else None


def _partition(
    plan: QSARequestPlan,
    lengths: list[int],
    group: GroupCoordinator,
    gather_rows: int,
    ratio: int,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], int]:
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
    max_seqlen_q = 0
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
                max_seqlen_q = max(max_seqlen_q, width)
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
    return host[:used].to(device, non_blocking=True).split(sizes), max_seqlen_q


@dataclass
class TPIndexerPlan:
    group: GroupCoordinator
    rows: torch.Tensor
    kwargs: dict[str, Any]
    gather_rows: int
    restore: torch.Tensor
    max_seqlen_q: int
    qli_metadata: torch.Tensor | None = None

    @property
    def qli_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the same causal boundaries for the QLI schedule and kernel."""
        return self.kwargs["cu_seqlens_q"], self.kwargs["seqused_k"], self.kwargs["cmp_residual_k"]

    def select_local(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int) -> torch.Tensor:
        # QSA score weights are constant over all rows and heads.
        groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
            query.index_select(0, self.rows), key, weights[: self.rows.numel()], topk, **self.kwargs
        )
        return groups

    def gather(self, groups: torch.Tensor) -> torch.Tensor:
        """Restore the original batch order from one rank's INT32 group IDs per row."""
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
    min_query_len: int = _MIN_QUERY_LEN,
) -> TPIndexerPlan | None:
    """Prepare one rank's query rows and causal KV views once per prefill step."""
    tp = group.world_size
    if (
        tp not in (2, 4)
        or plan.decode_spans
        or plan.covered_rows != rows
        or rows < tp
        or (heads, head_dim, topk, ratio) != (4, 128, 512, 4)
    ):
        return None

    seq_lens = _split_lengths(plan, min_query_len)
    if seq_lens is None:
        return None

    gather_rows = (rows + tp - 1) // tp
    fields, max_seqlen_q = _partition(plan, seq_lens, group, gather_rows, ratio, table.device)
    restore, row_ids, cu_q, lengths, residuals, requests = fields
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
    return TPIndexerPlan(group, row_ids, kwargs, gather_rows, restore, max_seqlen_q)
