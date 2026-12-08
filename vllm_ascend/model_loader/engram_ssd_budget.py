# SPDX-License-Identifier: Apache-2.0
"""Host allocations for one shared Engram cache and its DP × PCP participants."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


DEFAULT_SHARED_HOST_BYTES = 20_000_000_000
SHARDS = 2 * 32
MAX_WINDOW_ROWS = 24_624
_INT32_MAX = (1 << 31) - 1


def pcp_chunk(tokens, pcp):
    """Maximum rank-local tokens in one zigzag PCP chunk."""
    return min(tokens, 2 * ((tokens + 2 * pcp - 1) // (2 * pcp)))


def shared_bank_rows(config, hash_columns, prefill_lookahead=None):
    """Match the model's two pinned input banks, including graph capture padding."""
    pc = config.parallel_config
    tp = pc.tensor_parallel_size
    tokens = max(
        config.scheduler_config.max_num_batched_tokens, config.compilation_config.max_cudagraph_capture_size or 0
    )
    cols = hash_columns // tp
    next_tokens = 0
    if tp == 1 and prefill_lookahead is not False:
        next_tokens = pcp_chunk(tokens, pc.prefill_context_parallel_size)
    return tokens * cols, next_tokens * cols


@lru_cache(maxsize=1)
def _host_geometry():
    # Linux AIO applies a floor based on possible CPUs, irrespective of affinity.
    try:
        ranges = Path("/sys/devices/system/cpu/possible").read_text().strip().split(",")
        possible = sum(int(r.split("-")[-1]) - int(r.split("-")[0]) + 1 for r in ranges)
    except FileNotFoundError:
        possible = os.sysconf("SC_NPROCESSORS_CONF")
    return os.sysconf("SC_PAGE_SIZE"), possible


def _pages(size, page):
    return (size + page - 1) // page * page


def _directory_page_tables(size, page):
    """Upper bound per mapping for Linux base pages and eight-byte page-table entries."""
    entries = page // 8
    pages = size // page  # directory size is rounded to whole base pages
    coverage = entries
    tables = 0
    # At each level an unaligned mapping may start in the last slot of a table.
    # Count subordinate tables up to a 64-bit address space. Folded levels and
    # existing page tables or huge-page mappings can reduce the actual charge.
    while coverage * page < 1 << 64:
        last = coverage - 1 + pages - 1
        tables += 1 + last // coverage
        coverage *= entries
    return tables * page


def _pinned(size, page):
    # ATen's caching host allocator rounds each separate tensor storage to a power of two.
    return _pages(1 << (size - 1).bit_length(), page) if size else 0


def _reader_bytes(cfg, page, possible_cpus, io):
    depth = io.get("queue_depth", cfg.queue_depth)
    # ssd_fill.c allocates aligned read buffers, iocbs, iocb pointers, completion
    # events, free slot IDs and 64-bit row indices separately for each pthread.
    requests = sum(_pages(depth * width, page) for width in (8192, 64, 8, 32, 4, 8))
    # Linux io_setup sizes its mapped ring for twice max(nr_events, 4*nr_possible_cpus),
    # plus two entries and the 32-byte ring header.
    ring_entries = 2 * max(io.get("io_setup_events", cfg.io_setup_events), 4 * possible_cpus) + 2
    ring = _pages(32 + ring_entries * 32, page)
    disks = len(cfg.table_paths) or 1  # The path launcher packs one file.
    # Handle, Worker, pthread_t and startup arguments fit within these per-object pages.
    return disks * (page + io.get("threads_per_disk", cfg.threads_per_disk) * (requests + ring + page))


@dataclass(frozen=True)
class SharedCacheLayout:
    participants: int
    banks: int
    window_rows: int
    regular_slots: int
    capacity: int
    resident_bytes: int
    scratch_bytes: int
    plane_padding_bytes: int
    directory_bytes: int
    directory_page_table_bytes: int
    pinned_bytes: int
    planner_bytes: int
    merged_bytes: int
    io_bytes: int

    @property
    def peak_bytes(self):
        return (
            self.resident_bytes
            + self.scratch_bytes
            + self.plane_padding_bytes
            + self.directory_bytes
            + self.directory_page_table_bytes
            + self.pinned_bytes
            + self.planner_bytes
            + self.merged_bytes
            + self.io_bytes
        )


def shared_cache_layout(cfg, row_bytes, *, participants, rank_query_rows, prefetch_query_rows, io=None):
    """Fill the per-TP budget with resident slots after reserving a bounded planning window."""
    if (
        row_bytes not in (264, 288)
        or participants < 1
        or not 0 <= prefetch_query_rows <= rank_query_rows
        or rank_query_rows < 1
    ):
        raise ValueError("invalid shared Engram SSD row or bank dimensions")
    banks = 1 + bool(prefetch_query_rows)
    page, possible_cpus = _host_geometry()
    io_bytes = _reader_bytes(cfg, page, possible_cpus, io or {})
    pinned_rows = participants * (_pinned(8 * rank_query_rows, page) + _pinned(8 * prefetch_query_rows, page))

    def layout(regular, window):
        lanes = 2 * banks * participants
        scratch = lanes * window
        capacity = regular + scratch
        # Each regular slot has two 8-byte index buckets and a 12-byte row/ref/state.
        # Header, shard controls, participant publications and miss payload share one mmap.
        directory = _pages(128 + SHARDS * 128 + lanes * (64 + 8 * window) + 28 * regular, page)
        planes = _pages(256 * capacity, page) + _pages((row_bytes - 256) * capacity, page)
        pinned = pinned_rows + participants * banks * _pinned(8 * window, page)
        # Native per-layer/bank work includes dedup, plans, inverse/order and read pairs.
        # Full reads reuse the same read pairs and rank's scratch range.
        # The five independently allocated vectors can each have backing-page
        # rounding and a malloc header. Reserve an additional page for the Work and View objects.
        planner = lanes * (page + sum(_pages(window * width + 16, page) for width in (8, 4, 4, 20, 8)))
        # The native owner passes one layer directly to its reader on either storage layout.
        merged = sum(_pages(width * participants * window + 16, page) for width in (8, 4))
        return SharedCacheLayout(
            participants,
            banks,
            window,
            regular,
            capacity,
            regular * row_bytes,
            scratch * row_bytes,
            planes - capacity * row_bytes,
            directory,
            participants * _directory_page_tables(directory, page),
            pinned,
            planner,
            merged,
            io_bytes,
        )

    def fits(result):
        return (
            result.capacity <= _INT32_MAX
            and result.peak_bytes <= cfg.total_host_budget_bytes
            and (cfg.cache_payload_bytes is None or result.capacity * row_bytes <= cfg.cache_payload_bytes)
        )

    window = min(MAX_WINDOW_ROWS, rank_query_rows)
    # On a small budget subdivide the input into more windows. Keep at least one
    # resident per shard even when all participants need scratch at the same time.
    while not fits(layout(SHARDS, window)):
        if window == 1:
            minimum = layout(SHARDS, window)
            raise ValueError(
                f"shared Engram SSD needs at least {minimum.peak_bytes} bytes per TP group "
                f"and {minimum.capacity} payload slots; configured {cfg.total_host_budget_bytes} bytes"
            )
        window = (window + 1) // 2
    low = 1
    high = min(_INT32_MAX, cfg.total_host_budget_bytes // (row_bytes + 28)) // SHARDS
    while low < high:
        mid = (low + high + 1) // 2
        if fits(layout(mid * SHARDS, window)):
            low = mid
        else:
            high = mid - 1
    return layout(low * SHARDS, window)
