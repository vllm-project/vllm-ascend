# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interleaved MXFP8 hot rows backed by a shared Host-UVA Engram table."""

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch

_SAMPLE_TOKENS = 2048
_MAX_REPLACEMENTS = 2048
_MAX_FILLS = 16384


@dataclass(frozen=True)
class HotRowShard:
    """Disjoint hash-head buckets, with global IDs into the shared Host-UVA table."""

    peers: int
    rank: int
    ranges: tuple[tuple[int, int], ...]

    @property
    def heads(self) -> int:
        return len(self.ranges)

    def owns(self, ids: np.ndarray) -> np.ndarray:
        # Validate before narrowing so large or negative IDs cannot alias a row.
        mask = np.zeros(ids.shape, dtype=np.bool_)
        for lo, hi in self.ranges:
            mask |= (ids >= lo) & (ids < hi)
        return mask

    @classmethod
    def for_rank(cls, sizes: tuple[int, ...], peers: int, rank: int) -> "HotRowShard":
        if peers < 2 or not 0 <= rank < peers or not sizes or len(sizes) % peers or min(sizes) <= 0:
            raise ValueError("Engram hot shards require equal nonempty head groups and a valid DP rank")
        offset = 0
        ranges = []
        for head, size in enumerate(sizes):
            if head % peers == rank:
                ranges.append((offset, offset + size))
            offset += size
        return cls(peers, rank, tuple(ranges))


def _winners(tags: np.ndarray, rows: np.ndarray, counts: np.ndarray, allowed: np.ndarray | None) -> np.ndarray:
    """Filter impossible admissions before random tag reads. Keep all rows for incumbent scores."""
    candidates = counts >= 2
    if allowed is not None:
        candidates &= allowed
    ids = np.flatnonzero(candidates)
    if not ids.size:
        return rows[:0]
    keys = rows[ids]
    slots = keys & (tags.size - 1)
    residents = tags[slots]
    votes = counts[ids]
    keep = np.flatnonzero((keys != residents) & ((residents < 0) | (votes >= 4)))
    if not keep.size:
        return rows[:0]
    old = residents[keep]
    gains = votes[keep]
    occupied = np.flatnonzero(old >= 0)
    if occupied.size:
        search = old[occupied]
        pos = np.searchsorted(rows, search).clip(max=rows.size - 1)
        gains[occupied] -= np.where(rows[pos] == search, counts[pos], 0)
    eligible = np.flatnonzero(gains >= 2)
    # keys are ordered by global ID. Stable sort preserves the previous tie break.
    ranked = keep[eligible[np.argsort(-gains[eligible], kind="stable")]]
    _, first = np.unique(slots[ranked], return_index=True)
    return keys[ranked[np.sort(first)[:_MAX_REPLACEMENTS]]]


class _RecentRows:
    """Serial CPU voting. Only the stream owner commits winners to the tag mirror."""

    def __init__(self, tags: np.ndarray, shard: HotRowShard) -> None:
        self.tags = tags.copy()
        # Reuse a CPU-only index array to avoid sorting all sampled slots.
        self.last_position = np.empty(tags.size, dtype=np.int32)
        self.shard = shard
        self.prev_rows = np.empty(0, dtype=np.int32)
        self.prev_freq = np.empty(0, dtype=np.int32)
        self.keep_fast = False
        self.occupied = int(np.count_nonzero(tags >= 0))
        self.cold = True
        self.burst = self.cooldown = self.poor = self.drop = 0
        self.reference: float | None = None
        self.last_rate: float | None = None
        self.quiet = 0
        self.skipped_last = False

    @property
    def learning(self) -> bool:
        return self.cold or self.burst > 0

    def _observe(self, rate: float, fills: int) -> None:
        """Accelerate empty-slot fills only after a sustained hit-rate drop."""
        self.occupied += fills
        if self.reference is None:
            self.reference = rate
        nearly_full = self.occupied >= 0.98 * self.tags.size
        if self.learning:
            self.poor = self.poor + 1 if fills < 128 else 0
            if self.cold:
                if self.occupied >= 0.80 * self.tags.size or self.poor >= 8:
                    self.cold = False
                    self.poor = 0
            else:
                self.burst -= 1
                if self.poor >= 5 or nearly_full:
                    self.burst = 0
                if not self.burst:
                    self.cooldown = 12
                    self.poor = 0
        elif self.cooldown:
            self.cooldown -= 1
        elif not nearly_full and self.reference - rate >= 0.12:
            # Freeze the moving average until we can discriminate a shift from noise.
            self.drop += 1
            if self.drop == 3:
                self.burst = 24
                self.drop = 0
                self.reference = rate
            return
        else:
            self.drop = 0
        self.reference += (rate - self.reference) / 8

    def _count(self, current: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # One even marker per distinct previous row, one odd entry per current
        # observation. Sorting unsigned preserves all 31 bits of a valid row ID.
        n = self.prev_rows.size
        packed = np.empty(n + current.size, dtype=np.uint32)
        packed[:n] = self.prev_rows
        packed[n:] = current
        packed <<= 1
        packed[n:] |= 1
        packed.sort()
        ids = packed >> 1
        starts = np.empty(ids.size, dtype=np.bool_)
        starts[0] = True
        np.not_equal(ids[1:], ids[:-1], out=starts[1:])
        at = np.flatnonzero(starts)
        rows = ids[at].view(np.int32)
        previous = (packed[at] & 1) == 0
        now = np.diff(at, append=ids.size).astype(np.int32)
        now -= previous
        last = np.zeros_like(now)
        last[previous] = self.prev_freq
        active = now != 0
        self.prev_rows, self.prev_freq = rows[active], now[active]
        return rows, last, now

    def _vote(self, current: np.ndarray, rate: float) -> np.ndarray:
        # Skip at most one stable vote. Always probe the next sample for drift.
        stable = rate >= 0.50 and self.last_rate is not None and abs(rate - self.last_rate) <= 0.03
        if stable and self.quiet >= 2 and not self.skipped_last:
            self.skipped_last = True
            return current[:0]
        self.skipped_last = False
        rows, last, now = self._count(current)
        # Require confirmation across windows for weak candidates in low-reuse traffic.
        fast = rate >= 0.4 or now[now >= 4].sum() >= 0.4 * current.size or self.keep_fast
        self.keep_fast = bool(np.count_nonzero((last >= 3) & (now >= 3)) >= 128)
        allowed = None if fast else ((last > 0) & (now > 0)) | (now >= 8)
        chosen = _winners(self.tags, rows, last + now, allowed)
        self.quiet = self.quiet + 1 if stable and chosen.size < 128 else 0
        self.last_rate = rate
        return chosen

    def select(self, sample: np.ndarray, slow: bool = True) -> np.ndarray:
        current = sample[self.shard.owns(sample)].astype(np.int32, copy=False)
        if not current.size:
            return current
        mask = self.tags.size - 1
        slots = current & mask
        residents = self.tags[slots]
        rate = np.count_nonzero(residents == current) / current.size
        chosen = self._vote(current, rate) if slow else current[:0]
        evicted = np.count_nonzero(self.tags[chosen & mask] >= 0)
        if self.learning:
            # Reserve slow winners first. For other empty slots keep the last
            # sampled occurrence, with exactly one writer per slot.
            empty = np.flatnonzero(residents < 0)
            keys = slots[empty]
            self.last_position[keys] = -1
            np.maximum.at(self.last_position, keys, empty.astype(np.int32, copy=False))
            self.last_position[chosen & mask] = -1
            extra = empty[self.last_position[keys] == empty]
            room = _MAX_FILLS - chosen.size
            if extra.size > room:
                extra = extra[np.linspace(0, extra.size - 1, room, dtype=np.intp)]
            chosen = np.concatenate((chosen, current[extra]))
        self._observe(rate, chosen.size - evicted)
        return chosen


@dataclass
class _RefreshClock:
    """Fast fills never reset the slow vote budget or its sampling offset."""

    steps: int = 0
    tokens: int = 0
    vote_steps: int = 0
    vote_tokens: int = 0
    offset: int = 0
    vote_offset: int = 0

    def advance(self, slot: int) -> None:
        if slot > 0:
            self.steps += 1
            self.tokens += slot
            self.vote_steps += 1
            self.vote_tokens += slot

    def take(self, slot: int, learning: bool) -> tuple[bool, slice] | None:
        slow = self.vote_steps >= 8 and self.vote_tokens >= 32768
        fill = learning and self.steps >= 2 and self.tokens >= 8192
        if not slot or not (slow or fill):
            return None
        self.steps = self.tokens = 0
        start = self.vote_offset if slow else self.offset
        if start >= slot:
            start = 0
        stop = min(slot, start + _SAMPLE_TOKENS)
        if slow:
            self.vote_steps = self.vote_tokens = 0
            self.vote_offset = stop % slot
        else:
            self.offset = stop % slot
        return slow, slice(start, stop)


class _Refresh:
    """Pipeline one pinned sample, a CPU vote and a bounded on-stream refill."""

    def __init__(self, tags: np.ndarray, device: torch.device, shard: HotRowShard) -> None:
        self.policy = _RecentRows(tags, shard)
        self.shard = shard
        self.clock = _RefreshClock()
        self.sample_slow = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram-rows")
        self.pending: Future[np.ndarray] | None = None
        self.sample_buffer: torch.Tensor | None = None
        self.sample: torch.Tensor | None = None
        self.lock = Lock()
        self.closed = False
        self.copied = torch.npu.Event()
        self.stream = torch.npu.current_stream(device)

    def close(self) -> None:
        # Reload/teardown only. The CPU worker never holds a weight pointer.
        with self.lock:
            if not self.closed:
                self.stream.synchronize()
                self.worker.shutdown(wait=True)
                self.sample = self.sample_buffer = None
                self.closed = True

    def _poll(self, ids: torch.Tensor, stream) -> np.ndarray | None:
        peers = self.shard.peers
        slot, remainder = divmod(ids.shape[0], peers)
        if remainder or ids.shape[1] != self.shard.heads:
            raise ValueError("Invalid Engram owner sample shape")
        self.clock.advance(slot)
        if self.sample is not None:
            if not self.copied.query():
                return None
            self.pending = self.worker.submit(self.policy.select, self.sample.numpy(), self.sample_slow)
            self.sample = None
        result = None
        if self.pending is not None:
            if not self.pending.done():
                return None
            result = self.pending.result()
            self.pending = None
        window = self.clock.take(slot, self.policy.learning)
        if window is not None:
            self.sample_slow, span = window
            # Sample every source equally. The CPU filters padded IDs.
            view = ids.unflatten(0, (peers, slot))[:, span].contiguous()
            # The previous copy and CPU vote have both finished. A flat prefix
            # keeps short windows contiguous across all source ranks.
            if self.sample_buffer is None or self.sample_buffer.dtype != ids.dtype:
                self.sample_buffer = torch.empty(
                    peers * _SAMPLE_TOKENS * self.shard.heads, dtype=ids.dtype, device="cpu", pin_memory=True
                )
            self.sample = self.sample_buffer[: view.numel()].view_as(view)
            self.sample.copy_(view, non_blocking=True)
            self.copied.record(stream)
        return result

    @contextmanager
    def access(
        self, hot: "EngramHotRows", ids: torch.Tensor, code_ptrs: torch.Tensor, scale_ptrs: torch.Tensor, chunk: int
    ) -> Iterator[None]:
        from vllm_ascend.ops.triton.engram_lookup import _engram_refill_hot_rows_kernel

        # Serialize host submissions. Only a change of stream needs a fence
        # between the previous gather and the next refill.
        with self.lock:
            if self.closed:
                raise RuntimeError("Engram hot rows were invalidated")
            stream = torch.npu.current_stream(ids.device)
            if stream != self.stream:
                stream.wait_stream(self.stream)
                self.stream = stream
            selected = self._poll(ids, stream)
            if selected is not None and selected.size:
                updates = torch.from_numpy(selected).pin_memory().to(ids.device, non_blocking=True)
                _engram_refill_hot_rows_kernel[(selected.size,)](
                    code_ptrs,
                    scale_ptrs,
                    updates,
                    hot.tags,
                    hot.codes,
                    hot.scales,
                    CHUNK=chunk,
                    WIDTH=hot.codes.shape[1],
                    SLOTS=hot.tags.numel(),
                    num_warps=4,
                )
                self.policy.tags[selected & (hot.tags.numel() - 1)] = selected
            yield


class EngramHotRows:
    """Own the tags and both payloads for the lifetime of their device pointers."""

    def __init__(
        self,
        slots: int,
        codes: torch.Tensor,
        scales: torch.Tensor,
        device: torch.device,
        *,
        shard: HotRowShard,
    ) -> None:
        if (
            codes.device.type != "cpu"
            or scales.device.type != "cpu"
            or codes.dtype != torch.float8_e4m3fn
            or scales.dtype != torch.uint8
            or codes.ndim != 2
            or not codes.numel()
            or codes.shape[1] % 32
            or scales.shape != (codes.shape[0], codes.shape[1] // 32)
        ):
            raise ValueError("Engram hot rows require CPU MXFP8 codes and one E8M0 scale per 32 values")

        if codes.shape[0] > 2**31 or codes.shape[1] & (codes.shape[1] - 1):
            raise ValueError("Dynamic Engram requires int32 row IDs and a power-of-two row width")
        if any(not 0 <= lo < hi <= codes.shape[0] for lo, hi in shard.ranges):
            raise ValueError("Sharded Engram requires a valid owner range")
        if type(slots) is not int or slots <= 0 or slots & (slots - 1) or slots > 2**31 // codes.shape[1]:
            raise ValueError("Engram hot row count must be a power of two within the device indexing range")
        tags = np.full(slots, -1, dtype=np.int32)
        self.tags = torch.from_numpy(tags).to(device)
        self.codes = torch.empty((slots, codes.shape[1]), dtype=torch.uint8, device=device)
        self.scales = torch.empty((slots, scales.shape[1]), dtype=torch.uint8, device=device)
        self.ptrs = torch.tensor([self.codes.data_ptr(), self.scales.data_ptr()], dtype=torch.int64, device=device)
        self.refresh = _Refresh(tags, device, shard)

    def close(self) -> None:
        self.refresh.close()
