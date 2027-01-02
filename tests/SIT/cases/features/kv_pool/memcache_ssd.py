# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Memcache SSD tier-3 gates for the A3 single-node nightly cases."""

from __future__ import annotations

import os
import random
import time
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from tests.e2e.pull_request.kv_pool_watch import (
    POOL_MAX_TOKENS,
    POOL_PROMPT_TOKEN_BASE,
    POOL_PROMPT_TOKEN_SPAN,
    WatchSetupError,
    assert_distinct_prompts,
    assert_hit_tokens_at_least,
    extract_pool_answer,
    reset_local_prefix_cache,
    snapshot_metrics,
)


def _read_memcache_metrics(metrics_url: str) -> dict[str, float]:
    """Read MetaService Prometheus metrics, summing labeled samples per metric name."""
    with urllib.request.urlopen(f"{metrics_url}/metrics", timeout=30) as response:
        text = response.read().decode("utf-8", errors="replace")
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sample, _, value = line.rpartition(" ")
        name = sample.split("{", 1)[0].strip()
        try:
            numeric = float(value)
        except ValueError:
            continue
        metrics[name] = metrics.get(name, 0.0) + numeric
    return metrics


def _ssd_directory_files(root: str) -> tuple[int, int]:
    """Return file count and total bytes the UnderFS tier persisted under root."""
    file_count = 0
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            try:
                total_bytes += os.path.getsize(os.path.join(dirpath, filename))
            except OSError:
                continue
            file_count += 1
    return file_count, total_bytes


def _metric(metrics: dict[str, float], name: str) -> float:
    return metrics.get(name, 0.0)


def _delta(metrics_before: dict[str, float], metrics_after: dict[str, float], name: str) -> float:
    return _metric(metrics_after, name) - _metric(metrics_before, name)


def build_ssd_pressure_prompt(token_count: int, index: int, tag: str) -> list[int]:
    rng = random.Random(f"{tag}-ssd-pressure-{index}")
    return [POOL_PROMPT_TOKEN_BASE + rng.randrange(POOL_PROMPT_TOKEN_SPAN) for _ in range(token_count)]


def assert_memcache_ssd_tier3(
    runner: Any,
    *,
    metrics_url: str,
    underfs_root: str,
    prompt_tokens: int,
    readback_prompt_ids: Sequence[int],
    expected_hit_tokens: int,
    replicas: int = 1,
    reset_local_cache: bool = False,
    answer_secret: str | None = None,
    max_tokens: int = POOL_MAX_TOKENS,
    max_pressure_prompts: int = 32,
    pressure_batch: int = 4,
    pressure_timeout_seconds: float = 600.0,
    flush_timeout_seconds: float = 120.0,
    settle_seconds: float = 10.0,
    poll_seconds: float = 5.0,
    tag: str = "",
) -> None:
    """Validate memcache tier-3 eviction, SSD flush, and read-back.

    Pressure prompts must overflow DRAM and readback must hit while flush,
    UnderFS data, and SSD->DRAM rewarm advance. Missing spill/rewarm is
    ``TEST_DEFECT``; missing hits or wrong answers are pool assertions.
    """

    start_metrics = _read_memcache_metrics(metrics_url)
    evict_before = _metric(start_metrics, "memcache_evict_operations_total")
    flush_before = _metric(start_metrics, "memcache_flush_bytes_total")
    disk_used_before = _metric(start_metrics, "memcache_ubs_io_disk_used_bytes")
    print(
        f"[kv_pool_tier3] {tag} start evict={evict_before:.0f} flush_bytes={flush_before:.0f} "
        f"disk_used={disk_used_before:.0f}",
        flush=True,
    )

    metrics = start_metrics
    pressure_prompts: list[list[int]] = []
    sent = 0
    evicted = 0.0
    deadline = time.monotonic() + pressure_timeout_seconds
    while sent < max_pressure_prompts and time.monotonic() < deadline:
        for _ in range(pressure_batch):
            if sent >= max_pressure_prompts:
                break
            count = min(replicas, max_pressure_prompts - sent)
            prompts = [build_ssd_pressure_prompt(prompt_tokens, sent + index, tag) for index in range(count)]
            pressure_prompts.extend(prompts)
            runner.generate_greedy(prompts, 1)
            sent += count
        settle_until = min(deadline, time.monotonic() + settle_seconds)
        while True:
            metrics = _read_memcache_metrics(metrics_url)
            evicted = _metric(metrics, "memcache_evict_operations_total") - evict_before
            if evicted > 0 or time.monotonic() >= settle_until:
                break
            time.sleep(poll_seconds)
        print(f"[kv_pool_tier3] {tag} pressure prompts={sent} evict_delta={evicted:.0f}", flush=True)
        if evicted > 0:
            break
    assert_distinct_prompts(readback_prompt_ids, pressure_prompts, tag=tag)
    if evicted <= 0:
        raise WatchSetupError(
            f"[{tag}] tier-3 did not spill after {sent} pressure prompts "
            f"(evict_operations={_metric(metrics, 'memcache_evict_operations_total'):.0f}); "
            "the working set never crossed the DRAM eviction watermark"
        )

    flush_deadline = time.monotonic() + flush_timeout_seconds
    file_count, bytes_on_disk = _ssd_directory_files(underfs_root)
    while True:
        flushed = _delta(start_metrics, metrics, "memcache_flush_bytes_total")
        evict_running = _metric(metrics, "memcache_evict_running")
        if flushed > 0 and bytes_on_disk > 0 and evict_running == 0:
            break
        if time.monotonic() >= flush_deadline:
            break
        time.sleep(poll_seconds)
        metrics = _read_memcache_metrics(metrics_url)
        file_count, bytes_on_disk = _ssd_directory_files(underfs_root)
    flushed = _delta(start_metrics, metrics, "memcache_flush_bytes_total")
    if flushed <= 0:
        raise WatchSetupError(
            f"[{tag}] tier-3 evicted {evicted:.0f} times but flushed no SSD bytes "
            f"(flush_bytes={_metric(metrics, 'memcache_flush_bytes_total'):.0f})"
        )
    if bytes_on_disk <= 0:
        raise WatchSetupError(
            f"[{tag}] tier-3 UnderFS directory {underfs_root} has no flushed data: "
            f"files={file_count}, bytes={bytes_on_disk}"
        )
    if _metric(metrics, "memcache_evict_running") != 0:
        raise WatchSetupError(
            f"[{tag}] tier-3 eviction still running before readback; "
            "the readback could observe a partially spilled prefix"
        )
    disk_used = _metric(metrics, "memcache_ubs_io_disk_used_bytes")
    disk_status = metrics.get("memcache_ubs_io_disk_status")
    if disk_status is not None:
        assert disk_status == 0, f"[{tag}] tier-3 SSD disk status is {disk_status:.0f}, expected 0"
    print(
        f"[kv_pool_tier3] {tag} write confirmed flush_bytes+{flushed:.0f} files={file_count} "
        f"bytes={bytes_on_disk} disk_used={disk_used:.0f} disk_status={disk_status}",
        flush=True,
    )

    before_metrics = _read_memcache_metrics(metrics_url)
    if reset_local_cache:
        reset_local_prefix_cache(runner)
    before_pool = snapshot_metrics(runner)
    outputs = runner.generate_greedy([list(readback_prompt_ids)] * replicas, max_tokens)
    after_pool = snapshot_metrics(runner)
    after_metrics = _read_memcache_metrics(metrics_url)
    hits = assert_hit_tokens_at_least(
        before_pool,
        after_pool,
        minimum=expected_hit_tokens * replicas,
        tag=f"{tag} tier3-readback",
    )
    if answer_secret is not None:
        answers = [extract_pool_answer(text) for _, text in outputs]
        assert all(answer == answer_secret for answer in answers), (
            f"[{tag}] tier-3 readback answer mismatch: {answers} != {answer_secret!r}"
        )
    rewarm_bytes = _delta(before_metrics, after_metrics, "memcache_rewarm_bytes_total")
    rewarm_ops = _delta(before_metrics, after_metrics, "memcache_rewarm_total")
    rewarm_failed = _delta(before_metrics, after_metrics, "memcache_rewarm_failed_total")
    ssd_hits = _delta(before_metrics, after_metrics, "memcache_get_hits_ssd_total")
    stored_keys = _metric(after_metrics, "memcache_stored_keys")
    stored_keys_empty = "memcache_stored_keys" in after_metrics and stored_keys == 0 and hits > 0
    print(
        f"[kv_pool_tier3] {tag} readback hits={hits:.0f} answer={answer_secret} "
        f"rewarm+{rewarm_ops:.0f} rewarm_bytes+{rewarm_bytes:.0f} "
        f"rewarm_fail+{rewarm_failed:.0f} ssd_hits+{ssd_hits:.0f} stored_keys={stored_keys:.0f}",
        flush=True,
    )
    if rewarm_bytes <= 0 and ssd_hits <= 0 and not stored_keys_empty:
        raise WatchSetupError(
            f"[{tag}] tier-3 readback hit {hits:.0f} tokens but rewarm_bytes_total and SSD hits did not grow; "
            "the readback was not served from the SSD tier"
        )


def make_memcache_ssd_hit_probe(
    runner: Any,
    metrics_url: str,
    underfs_root: str,
    *,
    pressure_batches: list[list[list[int]]] | None = None,
    pressure_settle_seconds: float = 0.0,
    reset_local_cache: bool = False,
    reference_prompt_ids: Sequence[int] | None = None,
    tag: str = "",
    timeout_seconds: float = 120.0,
    poll_seconds: float = 5.0,
    drain_poll_seconds: float = 1.0,
) -> Callable[[str], None]:
    """Gate memcache SSD write and read across R1-R3 via a ``storage_probe``.

    When ``pressure_batches`` is set, the ``before_r2`` stage sends each batch
    (one distinct prompt per replica) and waits ``pressure_settle_seconds``
    before gating. Record the baseline after R1, require eviction/flush/UnderFS
    data and drained eviction before R2, and require SSD->DRAM reads after R3.
    Missing storage activity is a watch setup failure, not a pool assertion.
    """
    window: dict[str, Any] = {}

    def probe(stage: str) -> None:
        if stage == "after_r1":
            window["after_r1"] = _read_memcache_metrics(metrics_url)
            return
        if stage == "before_r2":
            baseline = window.get("after_r1")
            if baseline is None:
                raise WatchSetupError(f"[{tag}] tier-3 probe saw R2 without an R1 baseline")
            if pressure_batches:
                if reference_prompt_ids is None:
                    raise WatchSetupError(f"[{tag}] tier-3 pressure needs the R1 prompt for isolation")
                pressure_samples = [prompt for batch in pressure_batches for prompt in batch]
                assert_distinct_prompts(reference_prompt_ids, pressure_samples, tag=tag)
                for index, batch in enumerate(pressure_batches):
                    if reset_local_cache:
                        reset_local_prefix_cache(runner)
                    runner.generate_greedy(batch, 1)
                    print(
                        f"[kv_pool_pressure] {tag} {index + 1}/{len(pressure_batches)} "
                        f"prompts={len(batch)} tokens={len(batch[0])}",
                        flush=True,
                    )
                if pressure_settle_seconds > 0:
                    time.sleep(pressure_settle_seconds)
            deadline = time.monotonic() + timeout_seconds
            metrics = baseline
            evict_delta = 0.0
            flush_delta = 0.0
            file_count = 0
            bytes_on_disk = 0
            while True:
                metrics = _read_memcache_metrics(metrics_url)
                evict_delta = _delta(baseline, metrics, "memcache_evict_operations_total")
                flush_delta = _delta(baseline, metrics, "memcache_flush_bytes_total")
                file_count, bytes_on_disk = _ssd_directory_files(underfs_root)
                if evict_delta > 0 and flush_delta > 0 and bytes_on_disk > 0:
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(poll_seconds)
            if evict_delta <= 0:
                raise WatchSetupError(
                    f"[{tag}] tier-3 hit pressure did not evict DRAM blocks: "
                    f"evict_delta={evict_delta:.0f}; increase the pressure prompts or adjust the DRAM tier"
                )
            if flush_delta <= 0 or bytes_on_disk <= 0:
                raise WatchSetupError(
                    f"[{tag}] tier-3 hit pressure did not flush to UnderFS: "
                    f"flush_delta={flush_delta:.0f}, files={file_count}, bytes={bytes_on_disk}"
                )
            while time.monotonic() < deadline:
                metrics = _read_memcache_metrics(metrics_url)
                if _metric(metrics, "memcache_evict_running") == 0:
                    break
                time.sleep(drain_poll_seconds)
            if _metric(metrics, "memcache_evict_running") != 0:
                raise WatchSetupError(
                    f"[{tag}] tier-3 eviction still running before R2; "
                    "the hit rounds could observe a partially spilled prefix"
                )
            window["before_r2"] = metrics
            window["before_pool"] = snapshot_metrics(runner)
            print(
                f"[kv_pool_tier3] {tag} hit write confirmed evict+{evict_delta:.0f} "
                f"flush+{flush_delta:.0f} files={file_count} bytes={bytes_on_disk}",
                flush=True,
            )
            return
        if stage == "after_r3":
            baseline = window.get("before_r2")
            baseline_pool = window.get("before_pool")
            if baseline is None or baseline_pool is None:
                raise WatchSetupError(f"[{tag}] tier-3 probe saw R3 without an R2 window")
            metrics = _read_memcache_metrics(metrics_url)
            rewarm_ops = _delta(baseline, metrics, "memcache_rewarm_total")
            rewarm_bytes = _delta(baseline, metrics, "memcache_rewarm_bytes_total")
            rewarm_failed = _delta(baseline, metrics, "memcache_rewarm_failed_total")
            ssd_hits = _delta(baseline, metrics, "memcache_get_hits_ssd_total")
            hits = baseline_pool.delta_hits(snapshot_metrics(runner))
            stored_keys = _metric(metrics, "memcache_stored_keys")
            stored_keys_empty = "memcache_stored_keys" in metrics and stored_keys == 0 and hits > 0
            print(
                f"[kv_pool_tier3] {tag} hit readback hits={hits:.0f} rewarm+{rewarm_ops:.0f} "
                f"rewarm_bytes+{rewarm_bytes:.0f} rewarm_fail+{rewarm_failed:.0f} "
                f"ssd_hits+{ssd_hits:.0f} stored_keys={stored_keys:.0f}",
                flush=True,
            )
            if rewarm_bytes <= 0 and ssd_hits <= 0 and not stored_keys_empty:
                raise WatchSetupError(
                    f"[{tag}] hit rounds hit {hits:.0f} tokens but rewarm_bytes_total and SSD hits did not grow; "
                    "the hits were not served from the SSD tier"
                )
            return

    return probe
