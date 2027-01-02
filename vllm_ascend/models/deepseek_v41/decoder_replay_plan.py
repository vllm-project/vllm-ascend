# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan compact decoder replay layouts and row exchanges across PCP and TP ranks."""

from bisect import bisect_right
from dataclasses import dataclass
from operator import itemgetter

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.pcp_manager import PCPManager


@dataclass(frozen=True, slots=True)
class RankSegment:
    global_batch_req_idx: int
    global_batch_slice: slice
    rank_local_batch_slice: slice

    @property
    def num_tokens(self) -> int:
        return self.global_batch_slice.stop - self.global_batch_slice.start


def _normalize_rank_segments(rank_segments, query_offsets: np.ndarray) -> list[RankSegment]:
    if not rank_segments:
        return []
    first = rank_segments[0]
    if hasattr(first, "global_batch_slice"):
        return [
            RankSegment(segment.global_batch_req_idx, segment.global_batch_slice, segment.rank_local_batch_slice)
            for segment in rank_segments
        ]
    rows = []
    local_start = 0
    for segment in rank_segments:
        start = int(query_offsets[segment.request_index]) + segment.offset
        rows.append(
            RankSegment(
                segment.request_index,
                slice(start, start + segment.length),
                slice(local_start, local_start + segment.length),
            )
        )
        local_start += segment.length
    return rows


def _get_rank_segments(
    manager: PCPManager, rank: int, lengths: np.ndarray, prefill: np.ndarray, query_offsets: np.ndarray
) -> list[RankSegment]:
    if hasattr(manager, "_get_rank_segments"):
        segments = manager._get_rank_segments(rank, lengths, prefill, query_offsets)
    else:
        segments = manager._partition_queries(lengths, prefill)[rank]
    return _normalize_rank_segments(segments, query_offsets)


@dataclass(frozen=True)
class ReplayExchangePlan:
    """Indices in wire order, grouped by peer. Swapping the two sides restores the original layout."""

    send_rows: torch.Tensor
    recv_rows: torch.Tensor | slice
    send_counts: list[int]
    recv_counts: list[int]
    source_width: int
    target_width: int
    group: dist.ProcessGroup | None
    pcp_size: int


@dataclass
class PCPReplayLayout:
    kept: np.ndarray
    offsets: np.ndarray  # request boundaries in the compact global batch
    tail_starts: np.ndarray  # corresponding starts in the original global batch
    segments: list[list[RankSegment]]  # target segments, in compact global coordinates
    width: int  # padded execution width per PCP rank
    original_segments: list[list[RankSegment]]
    prefill: np.ndarray
    keeps_source_owners: bool = False

    @classmethod
    def build(
        cls, manager: PCPManager, query_offsets: np.ndarray, kept: np.ndarray, prefill: np.ndarray, tp_size: int
    ) -> "PCPReplayLayout":
        offsets = np.insert(np.cumsum(kept, dtype=np.int32), 0, 0)
        segments = [_get_rank_segments(manager, p, kept, prefill, offsets) for p in range(manager.pcp_world_size)]
        width = max(sum(s.num_tokens for s in local) for local in segments)
        lengths = np.diff(query_offsets)
        original = [
            _get_rank_segments(manager, p, lengths, prefill, query_offsets) for p in range(manager.pcp_world_size)
        ]
        return cls(kept, offsets, query_offsets[1:] - kept, segments, round_up(width, tp_size), original, prefill)

    def retain_source_owners(self, source_width: int) -> None:
        """Keep each suffix on its original PCP rank when repartitioning would widen a lane."""
        segments = []
        for source in self.original_segments:
            local = []
            width = 0
            for segment in source:
                req = segment.global_batch_req_idx
                tail = int(self.tail_starts[req])
                start = max(segment.global_batch_slice.start, tail)
                length = segment.global_batch_slice.stop - start
                if length > 0:
                    dst = int(self.offsets[req]) + start - tail
                    local.append(RankSegment(req, slice(dst, dst + length), slice(width, width + length)))
                    width += length
            segments.append(local)
        self.segments = segments
        self.width = source_width
        self.keeps_source_owners = True

    def global_rows(self) -> np.ndarray:
        return np.concatenate(
            [np.arange(start, start + n, dtype=np.int64) for start, n in zip(self.tail_starts, self.kept)]
        )

    def gathered_layout(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compact global row for each PCP lane, its canonical writer, and the inverse gather."""
        gather: npt.NDArray[np.int64] = np.zeros(len(self.segments) * self.width, dtype=np.int64)
        writers = np.zeros_like(gather, dtype=np.bool_)
        restore: npt.NDArray[np.int64] = np.empty(int(self.offsets[-1]), dtype=np.int64)
        for rank, segments in reversed(list(enumerate(self.segments))):
            for segment in segments:
                local = segment.rank_local_batch_slice
                start = rank * self.width + local.start
                end = rank * self.width + local.stop
                gather[start:end] = np.arange(segment.global_batch_slice.start, segment.global_batch_slice.stop)
                # Iterating backwards leaves rank zero as canonical for replicated decode.
                restore[segment.global_batch_slice] = np.arange(start, end)
        writers[restore] = True
        return gather, writers, restore


def build_replay_exchange_plans(
    query_offsets: np.ndarray,
    compact_offsets: np.ndarray,
    original_tokens: int,
    replay_tokens: int,
    shards: int,
    rank: int,
    rows: torch.Tensor,
    tp_group: dist.ProcessGroup | None,
    layout: PCPReplayLayout | None = None,
    pcp_group: dist.ProcessGroup | None = None,
) -> tuple[ReplayExchangePlan, ...]:
    """Intersect source and target token intervals. Route each span via (target PCP, source TP)."""
    source_width, target_width = cdiv(original_tokens, shards), replay_tokens // shards
    pcp_size = len(layout.segments) if layout else 1
    pcp_rank, lane = divmod(rank, shards)
    two_hops = pcp_size > 1 and shards > 1

    def shard_spans(offsets, segments, shift, width):
        if segments is None:
            intervals = (slice(start, end) for start, end in zip(offsets, offsets[1:]))
            segments = [[RankSegment(i, span, span) for i, span in enumerate(intervals) if span.start < span.stop]]
        for pcp, local_segments in enumerate(segments):
            for seg in local_segments:
                req = seg.global_batch_req_idx
                if layout and not layout.prefill[req] and pcp != pcp_rank:
                    continue  # Replicated decode keeps its copy on the same PCP.
                local = seg.rank_local_batch_slice
                start = seg.global_batch_slice.start + int(shift[req])
                for shard in range(local.start // width, cdiv(local.stop, width)):
                    origin = start - local.start + shard * width
                    yield req, pcp, shard, max(start, origin), min(start + seg.num_tokens, origin + width), origin

    # Express both layouts in the original batch's token coordinates.
    dropped = query_offsets[1:] - compact_offsets[1:]
    targets: list[list[tuple[int, int, int, int, int]]] = [[] for _ in compact_offsets[1:]]
    for req, pcp, shard, lo, hi, origin in shard_spans(
        compact_offsets, layout.segments if layout else None, dropped, target_width
    ):
        targets[req].append((lo, hi, pcp, shard, origin))
    for spans in targets:
        spans.sort()  # Target intervals for one request are disjoint in token order.

    send: list[list[range]] = [[] for _ in range(pcp_size if layout else shards)]
    recv: list[list[range]] = [[] for _ in range(shards if shards > 1 else pcp_size)]
    mid_send: list[list[range]] = [[] for _ in range(shards)]
    mid_recv_counts = [0] * pcp_size
    mid_width = 0
    # PCP-major source order matches the first all-to-all's receive order. Each
    # intermediate can assign its offsets even for rows it neither owns nor keeps.
    for req, src_p, src_s, start, end, src_origin in shard_spans(
        query_offsets, layout.original_segments if layout else None, np.zeros_like(dropped), source_width
    ):
        spans = targets[req]
        first_target = bisect_right(spans, start, key=itemgetter(1))
        for i in range(first_target, len(spans)):
            dst_start, dst_end, dst_p, dst_s, dst_origin = spans[i]
            if dst_start >= end:
                break
            lo, hi = max(start, dst_start), min(end, dst_end)
            if (src_p, src_s) == (pcp_rank, lane):
                send[dst_p if layout else dst_s].append(range(lo - src_origin, hi - src_origin))
            if two_hops and (dst_p, src_s) == (pcp_rank, lane):
                length = hi - lo
                mid_send[dst_s].append(range(mid_width, mid_width + length))
                mid_recv_counts[src_p] += length
                mid_width += length
            if (dst_p, dst_s) == (pcp_rank, lane):
                recv[src_s if shards > 1 else src_p].append(range(lo - dst_origin, hi - dst_origin))

    send_counts = [sum(map(len, spans)) for spans in send]
    recv_counts = [sum(map(len, spans)) for spans in recv]
    if layout is None:
        # Adaptive verification redistributes a fixed draft budget among the
        # leading verification requests. Replay keeps that entire prefix, so
        # its end and all following prefill boundaries agree on host and device.
        # Thus the host shard counts slice the device rows in the same order.
        kept = np.diff(compact_offsets)
        first = int(np.clip(rank * source_width - (query_offsets[1:] - kept), 0, kept).sum())
        send_rows = rows[first : first + sum(send_counts)]
        if rank and send_rows.numel():
            send_rows = send_rows - rank * source_width
        recv_rows: torch.Tensor | slice = slice(0, sum(recv_counts))
        group = tp_group if shards > 1 and compact_offsets[-1] else None
    else:
        # Upload all local indices together. PCP receives into a contiguous
        # intermediate when a TP hop follows.
        parts: list[npt.NDArray[np.int64]] = [
            np.arange(r.start, r.stop, dtype=np.int64)
            for peers in (send, mid_send, recv)
            for spans in peers
            for r in spans
        ]
        indices = async_tensor_h2d(np.concatenate(parts) if parts else np.empty(0, dtype=np.int64), device=rows.device)
        send_rows, mid_rows, recv_rows = indices.split((sum(send_counts), mid_width, sum(recv_counts)))
        group = None if layout.keeps_source_owners else pcp_group
        if two_hops:
            mid_send_counts = [sum(map(len, spans)) for spans in mid_send]
            pcp_plan = ReplayExchangePlan(
                send_rows,
                slice(0, mid_width),
                send_counts,
                mid_recv_counts,
                source_width,
                mid_width,
                group,
                pcp_size,
            )
            tp_plan = ReplayExchangePlan(
                mid_rows, recv_rows, mid_send_counts, recv_counts, mid_width, target_width, tp_group, pcp_size
            )
            return pcp_plan, tp_plan

    return (
        ReplayExchangePlan(send_rows, recv_rows, send_counts, recv_counts, source_width, target_width, group, pcp_size),
    )
