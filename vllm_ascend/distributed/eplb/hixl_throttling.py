# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bandwidth throttling and wave pacing for asynchronous HIXL EPLB transfers."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FabricArbiterPolicy:
    """Admission and QoS pacing policy for background EPLB HIXL transfers.

    Allows operators to smooth background expert weight migration across waves
    so HIXL transfers do not contend aggressively with foreground MoE all-to-all
    or disaggregated P->D KV transfers on UB/HBM links.
    """

    qos_priority: int = 1
    max_transfers_per_rank_per_wave: int | None = None
    chunk_bytes_cap: int | None = None
    burst_layers: int | None = None
    min_wave_interval_ms: float = 0.0
    require_moe_quiesce_zero: bool = True
    max_p1_queue_depth: int = 0
    max_p2_queue_depth: int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.qos_priority <= 7):
            raise ValueError("qos_priority must be in [0, 7]")
        if self.max_transfers_per_rank_per_wave is not None and self.max_transfers_per_rank_per_wave < 1:
            raise ValueError("max_transfers_per_rank_per_wave must be >= 1")
        if self.chunk_bytes_cap is not None and self.chunk_bytes_cap < 1:
            raise ValueError("chunk_bytes_cap must be >= 1")
        if self.burst_layers is not None and self.burst_layers < 1:
            raise ValueError("burst_layers must be >= 1")
        if self.min_wave_interval_ms < 0:
            raise ValueError("min_wave_interval_ms must be >= 0")
        if self.max_p1_queue_depth < 0 or self.max_p2_queue_depth < 0:
            raise ValueError("queue watermarks must be >= 0")

    @property
    def enabled(self) -> bool:
        return self.max_transfers_per_rank_per_wave is not None or self.chunk_bytes_cap is not None

    def is_wave_admitted(
        self,
        *,
        moe_quiesce: int = 0,
        p1_queue_depth: int = 0,
        p2_queue_depth: int = 0,
    ) -> bool:
        """Return whether background HIXL migration may issue the next wave."""
        if self.require_moe_quiesce_zero and moe_quiesce != 0:
            return False
        if p1_queue_depth > self.max_p1_queue_depth:
            return False
        if p2_queue_depth > self.max_p2_queue_depth:
            return False
        return True


def slice_transfer_descriptors(
    reads: dict[int, list[tuple[int, int, int]]],
    *,
    chunk_bytes_cap: int | None = None,
    max_transfers_per_wave: int | None = None,
) -> list[dict[int, list[tuple[int, int, int]]]]:
    """Split HIXL READ descriptors into byte-capped, wave-paced batches.

    Preserves exact address continuity and total byte coverage across all
    ``(local_addr, remote_addr, length)`` entries.
    """
    if not reads:
        return []
    if chunk_bytes_cap is None and max_transfers_per_wave is None:
        return [reads]

    flat_chunks: list[tuple[int, tuple[int, int, int]]] = []
    for src_rank, descriptors in reads.items():
        for local_addr, remote_addr, length in descriptors:
            if length <= 0:
                continue
            if chunk_bytes_cap is None or length <= chunk_bytes_cap:
                flat_chunks.append((src_rank, (local_addr, remote_addr, length)))
                continue
            offset = 0
            while offset < length:
                step = min(chunk_bytes_cap, length - offset)
                flat_chunks.append((src_rank, (local_addr + offset, remote_addr + offset, step)))
                offset += step

    if not flat_chunks:
        return []

    cap = max_transfers_per_wave if max_transfers_per_wave is not None else len(flat_chunks)
    waves: list[dict[int, list[tuple[int, int, int]]]] = []
    for idx in range(0, len(flat_chunks), cap):
        wave: dict[int, list[tuple[int, int, int]]] = {}
        for src_rank, desc in flat_chunks[idx : idx + cap]:
            wave.setdefault(src_rank, []).append(desc)
        waves.append(wave)
    return waves


class HixlTransferPacer:
    """Coordinate chunked wave dispatch and optional inter-wave pacing for HIXL."""

    def __init__(self, policy: FabricArbiterPolicy | None = None) -> None:
        self.policy = policy or FabricArbiterPolicy()

    def iter_waves(
        self,
        reads: dict[int, list[tuple[int, int, int]]],
    ) -> list[dict[int, list[tuple[int, int, int]]]]:
        return slice_transfer_descriptors(
            reads,
            chunk_bytes_cap=self.policy.chunk_bytes_cap,
            max_transfers_per_wave=self.policy.max_transfers_per_rank_per_wave,
        )

    def pace_after_wave(self, wave_idx: int, total_waves: int) -> None:
        if wave_idx + 1 < total_waves and self.policy.min_wave_interval_ms > 0:
            time.sleep(self.policy.min_wave_interval_ms / 1000.0)
