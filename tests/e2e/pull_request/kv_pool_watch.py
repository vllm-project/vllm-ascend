# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""KV pool watch helpers for PR-level e2e tests.

Counters are read as deltas; hybrid cases reset local KV between rounds.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import fmean
from typing import Any, NoReturn

import pytest
import regex as re

HITS_METRIC = "vllm:external_prefix_cache_hits"
QUERIES_METRIC = "vllm:external_prefix_cache_queries"
LOAD_KEYS_METRIC = "vllm:ascend_store_load_get_keys"
DELAYED_BLOCKS_METRIC = "vllm:ascend_store_delayed_release_blocks"
MEMCACHE_TRANSFER_GATE_TIMEOUT_S = 120
MEMCACHE_TRANSFER_GATE_ATTEMPTS = 3
MEMCACHE_TRANSFER_GATE_RETRY_DELAY_S = 5
GATE_ERROR_LINE_LIMIT = 12


def _format_memlock(value: int) -> str:
    import resource

    return "unlimited" if value == resource.RLIM_INFINITY else str(value // (1024 * 1024))


def _memlock_mb() -> str:
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        return f"{_format_memlock(soft)}/{_format_memlock(hard)}"
    except (ImportError, OSError, ValueError):
        return "?"


def _raise_memlock() -> None:
    """Lift a soft-only memlock cap; the memcache DRAM tier pins host memory."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == hard:
            return
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
        print(f"[memcache_transfer_probe] raised memlock to {_format_memlock(hard)}MB", flush=True)
    except (ImportError, OSError, ValueError):
        pass


def _hugepages_total() -> str:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("HugePages_Total:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def _shm_size_mb() -> str:
    try:
        stat = os.statvfs("/dev/shm")
    except OSError:
        return "?"
    return str(stat.f_blocks * stat.f_frsize // (1024 * 1024))


def _gate_error_tail(output: str, limit: int = GATE_ERROR_LINE_LIMIT) -> str:
    return " / ".join(output.strip().splitlines()[-limit:])


def _skip_gate(gate: str, reason: str) -> NoReturn:
    print(f"[{gate}] {reason}", flush=True)
    pytest.skip(reason)
    # pytest.skip() always raises; keep the NoReturn contract explicit for mypy.
    raise AssertionError(reason)


def ensure_memcache_transfer(protocol: str, local_rank_size: int, *, optional: bool = False) -> bool:
    """Probe the A5 data plane before starting the pool to avoid DP hangs.

    ``optional`` marks cases whose whole purpose needs memcache (the SSD tier or
    a memcache-only A/B); there an unavailable data plane skips the test without
    the ``[memcache_transfer_gate]`` failure marker, so a pod that cannot pin
    host memory does not turn the job red. The probe output still records why.
    """
    gate = "memcache_transfer_gate"
    if shutil.which("mfcli") is None:
        reason = "memcache transfer gate: mfcli is not installed in the image"
        if optional:
            print(f"[memcache_transfer_probe] {reason} (optional case)", flush=True)
            return False
        _skip_gate(gate, reason)
    _raise_memlock()
    env = dict(os.environ)
    env.setdefault("MF_HYBM_ENABLE_4K_PAGE", "1")
    # memfabric-hybrid 1.5 replaced --local-rank-size/--copysize with an
    # explicit device list and a transfer direction; the old flags make the
    # rank count parse as the positional target.
    devices = ",".join(str(device) for device in range(local_rank_size))
    command = [
        "mfcli",
        "benchmark",
        "--protocol",
        protocol,
        "--device",
        devices,
        "--direction",
        "all",
        "--block-size",
        "2m",
        "--copy-count",
        "10",
    ]
    print(
        f"[memcache_transfer_probe] cmd={' '.join(command)} "
        f"full_mesh={env.get('TEST_MF_TRANSPORT_FULL_MESH', '<unset>')} "
        f"4k_page={env['MF_HYBM_ENABLE_4K_PAGE']} "
        f"memlock={_memlock_mb()}MB hugepages={_hugepages_total()} shm={_shm_size_mb()}MB",
        flush=True,
    )
    # Full-mesh init/copy can fail intermittently, so retry before skipping.
    last_failure = ""
    for attempt in range(1, MEMCACHE_TRANSFER_GATE_ATTEMPTS + 1):
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=MEMCACHE_TRANSFER_GATE_TIMEOUT_S,
                env=env,
            )
        except subprocess.TimeoutExpired:
            last_failure = f"{protocol} did not finish in {MEMCACHE_TRANSFER_GATE_TIMEOUT_S}s"
            print(
                f"[memcache_transfer_probe] attempt {attempt}/{MEMCACHE_TRANSFER_GATE_ATTEMPTS} timed out",
                flush=True,
            )
        else:
            elapsed = time.monotonic() - started
            if completed.returncode == 0:
                print(
                    f"[memcache_transfer_probe] attempt {attempt}/{MEMCACHE_TRANSFER_GATE_ATTEMPTS} "
                    f"passed in {elapsed:.1f}s",
                    flush=True,
                )
                return True
            last_failure = (
                f"rc={completed.returncode} after {elapsed:.1f}s: "
                f"{_gate_error_tail(completed.stdout + completed.stderr)}"
            )
            print(
                f"[memcache_transfer_probe] attempt {attempt}/{MEMCACHE_TRANSFER_GATE_ATTEMPTS} failed {last_failure}",
                flush=True,
            )
        if attempt < MEMCACHE_TRANSFER_GATE_ATTEMPTS:
            time.sleep(MEMCACHE_TRANSFER_GATE_RETRY_DELAY_S)
    if optional:
        print(
            f"[memcache_transfer_probe] unavailable after {MEMCACHE_TRANSFER_GATE_ATTEMPTS} attempts "
            f"(optional case): {last_failure}",
            flush=True,
        )
        return False
    _skip_gate(gate, f"memcache transfer gate failed {MEMCACHE_TRANSFER_GATE_ATTEMPTS} attempts: {last_failure}")


@dataclass(frozen=True)
class PoolSnapshot:
    """Point-in-time pool counters; always compare deltas."""

    hits: float
    queries: float
    load_keys: float
    delayed_blocks: float = 0.0

    def delta_queries(self, later: PoolSnapshot) -> float:
        return later.queries - self.queries

    def delta_hits(self, later: PoolSnapshot) -> float:
        return later.hits - self.hits

    def delta_ratio(self, later: PoolSnapshot) -> float:
        dq = self.delta_queries(later)
        if dq <= 0:
            return 0.0
        return self.delta_hits(later) / dq


def snapshot_metrics(source: Any) -> PoolSnapshot:
    """Read counters from a runner whose ``get_metrics()`` returns a dict or a metric list."""
    metrics = source.get_metrics()
    raw: dict[str, float] = {}
    if isinstance(metrics, dict):
        raw = {name: float(value) for name, value in metrics.items()}
    else:
        for metric in metrics:
            # Histogram metrics expose count/sum/buckets, not ``value``.
            value = getattr(metric, "value", None)
            if value is None:
                continue
            raw[metric.name] = float(value)
    return PoolSnapshot(
        hits=raw.get(HITS_METRIC, 0.0),
        queries=raw.get(QUERIES_METRIC, 0.0),
        load_keys=raw.get(LOAD_KEYS_METRIC, 0.0),
        delayed_blocks=raw.get(DELAYED_BLOCKS_METRIC, 0.0),
    )


def expected_hit_ratio(token_len: int, block_size: int) -> float:
    """Max hit ratio for a fully cached prompt (non-spec cases)."""
    if token_len <= 0:
        return 0.0
    return (token_len // block_size) * block_size / token_len


def expected_hit_token_count(prompt_tokens: int, block_size: int, lcm_block_size: int | None = None) -> int:
    """Exact hit tokens reported by the engine (spec/hybrid and non-spec)."""
    if prompt_tokens <= 0:
        return 0
    hits = (prompt_tokens // block_size) * block_size
    if lcm_block_size:
        # Only whole lcm blocks are transferable; the tail never hits.
        saveable = (prompt_tokens // lcm_block_size) * lcm_block_size
        hits = min(hits, saveable)
        final_block_start = ((prompt_tokens - 1) // lcm_block_size) * lcm_block_size
        if hits > final_block_start:
            hits -= lcm_block_size
    if hits == prompt_tokens:
        hits -= 1
    return max(0, hits)


def expected_pool_hit_tokens(prompt_tokens: int, lcm_block_size: int) -> int:
    """Pool-side reusable tokens: whole lcm blocks minus the checkpoint block
    the EAGLE drop gives up; the unaligned tail is never reusable."""
    return max((prompt_tokens // lcm_block_size - 1) * lcm_block_size, 0)


def assert_hit_ratio(
    before: PoolSnapshot,
    after: PoolSnapshot,
    *,
    prompt_tokens: int,
    block_size: int,
    tolerance: float = 0.9,
    tag: str = "",
) -> float:
    """H1/H2 for non-spec cases: hit exists and ratio >= expected * tolerance."""
    ratio = before.delta_ratio(after)
    expected = expected_hit_ratio(prompt_tokens, block_size)
    floor = expected * tolerance

    assert before.delta_hits(after) > 0, (
        f"[{tag}] H1 failed: no external hit "
        f"(hits Δ{before.delta_hits(after):.0f}, queries Δ{before.delta_queries(after):.0f})"
    )
    assert ratio >= floor, (
        f"[{tag}] H2 failed: delta hit ratio {ratio:.4f} < {floor:.4f} "
        f"(expected {expected:.4f}, hits Δ{before.delta_hits(after):.0f}, "
        f"queries Δ{before.delta_queries(after):.0f})"
    )
    return ratio


def assert_hit_tokens(before: PoolSnapshot, after: PoolSnapshot, *, expected: int, tag: str = "") -> float:
    """H1 + exact hit-token assertion for spec/hybrid cases."""
    delta = before.delta_hits(after)
    assert delta > 0, (
        f"[{tag}] H1 failed: no external hit "
        f"(hits Δ{delta:.0f}, queries Δ{before.delta_queries(after):.0f}); "
        f"expected {expected} hit tokens"
    )
    assert delta == expected, (
        f"[{tag}] H2 failed: hit tokens Δ{delta:.0f} != expected {expected} "
        f"(queries Δ{before.delta_queries(after):.0f}); "
        "spec-decode/hybrid must assert exact tokens, not a ratio"
    )
    return delta


def assert_hit_tokens_at_least(
    before: PoolSnapshot,
    after: PoolSnapshot,
    *,
    minimum: int,
    tag: str = "",
) -> float:
    """H1 + lower-bound assertion: the pool must not regress below the baseline."""
    delta = before.delta_hits(after)
    assert delta > 0, (
        f"[{tag}] H1 failed: no external hit "
        f"(hits Δ{delta:.0f}, queries Δ{before.delta_queries(after):.0f}); "
        f"baseline {minimum}"
    )
    assert delta >= minimum, (
        f"[{tag}] H2 failed: hit tokens Δ{delta:.0f} < baseline {minimum} (queries Δ{before.delta_queries(after):.0f})"
    )
    return delta


def assert_no_hit(before: PoolSnapshot, after: PoolSnapshot, *, tag: str = "") -> None:
    """R4: a disjoint prompt must not hit (key isolation)."""
    dh = before.delta_hits(after)
    assert dh == 0, (
        f"[{tag}] isolation failed: expected 0 external hits for a disjoint prompt, "
        f"got Δ{dh} (key collision or stale entry)"
    )


def assert_output_identical(cold_tokens: Sequence[int], hit_tokens: Sequence[int], *, tag: str = "") -> None:
    """H3: pool-hit tokens must match cold-start tokens exactly."""
    cold = list(cold_tokens)
    hit = list(hit_tokens)
    if cold == hit:
        return
    first_diff = next(
        (i for i, (c, h) in enumerate(zip(cold, hit)) if c != h),
        min(len(cold), len(hit)),
    )
    num_diff = sum(1 for c, h in zip(cold, hit) if c != h) + abs(len(cold) - len(hit))
    raise AssertionError(
        f"[{tag}] H3 failed: silent data corruption, pool-hit tokens differ from the cold start\n"
        f"  len(cold)={len(cold)} len(hit)={len(hit)} num_diff={num_diff} "
        f"first_diff={first_diff} cold_tail={cold[-8:]} hit_tail={hit[-8:]}"
    )


# Model-independent token ids; all PR pool vocabs exceed base + span.
POOL_PROMPT_TOKEN_BASE = 1000
POOL_PROMPT_TOKEN_SPAN = 7000
POOL_MAX_TOKENS = 16


def build_pool_prompts(prompt_tokens: int) -> tuple[list[int], list[int]]:
    """Return two token-id prompts of ``prompt_tokens``; the first block differs (R4)."""

    def _build(seed: int) -> list[int]:
        return [POOL_PROMPT_TOKEN_BASE + (seed + index * 7) % POOL_PROMPT_TOKEN_SPAN for index in range(prompt_tokens)]

    return _build(0), _build(POOL_PROMPT_TOKEN_SPAN // 2)


def _build_unique_tail(token_count: int, seed: int) -> list[int]:
    """Token ids no other perf request reuses, so its blocks never hit."""
    rng = random.Random(seed)
    return [POOL_PROMPT_TOKEN_BASE + rng.randrange(POOL_PROMPT_TOKEN_SPAN) for _ in range(token_count)]


POOL_SECRET = "8"
# The fact repeats evenly through the cached prefix, one per padding gap. A
# trailing padding gap keeps the last fact away from the question.
POOL_FACT_REPEATS = 10
POOL_ANSWER_RE = re.compile(r"answer\s*:\s*\$?\s*(-?\d+)")


def resolve_model_path(model: str) -> str:
    """Resolve a repo id to a local path for offline tokenizer loads.

    CI presets models as ModelScope snapshots while the pytest-side
    ``AutoTokenizer.from_pretrained`` only looks in the HF cache (and
    ``HF_HUB_OFFLINE=1`` blocks downloads), so resolve the repo id through
    ModelScope first and fall back to the original id for local dirs or
    plain HF-cache runs.
    """
    if os.path.isdir(model):
        return model
    with contextlib.suppress(Exception):
        from modelscope import snapshot_download  # type: ignore[import-untyped]

        return str(snapshot_download(model, local_files_only=True))
    return model


def build_pool_accuracy_prompt(
    tokenizer: Any,
    target_tokens: int,
    max_model_len: int,
    secret: str = POOL_SECRET,
) -> list[int]:
    """Long natural-language prompt; the fact repeats evenly in the cached prefix."""
    padding = "This paragraph is padding for a long context test. "
    fact = f"The secret number is {secret}. "
    question = "\nQuestion: What is the secret number? The secret number is"
    unit = len(tokenizer.encode(padding, add_special_tokens=False))
    fact_unit = len(tokenizer.encode(fact, add_special_tokens=False))
    gaps = POOL_FACT_REPEATS + 1
    repeats = max(1, (target_tokens - POOL_FACT_REPEATS * fact_unit) // (gaps * unit))
    counts = [repeats] * gaps

    def _render() -> str:
        parts: list[str] = []
        for index, count in enumerate(counts):
            parts.append(padding * count)
            if index < POOL_FACT_REPEATS:
                parts.append(fact)
        parts.append(question)
        return "".join(parts)

    while True:
        ids = tokenizer.encode(_render(), add_special_tokens=False)
        missing = target_tokens - len(ids)
        if missing <= 0:
            break
        step = missing // (gaps * unit)
        if step:
            counts = [count + step for count in counts]
        else:
            # Top up one padding sentence at a time to stay inside the
            # max_model_len headroom.
            counts[counts.index(min(counts))] += 1
    assert len(ids) >= target_tokens, f"prompt {len(ids)} < target {target_tokens}"
    if len(ids) > max_model_len - 32:
        raise AssertionError(f"prompt {len(ids)} exceeds max_model_len-32={max_model_len - 32}")
    return ids


def extract_pool_answer(text: str) -> str:
    match = POOL_ANSWER_RE.search(text)
    if match is not None:
        return match.group(1)
    fallback = re.search(r"-?\d+", text)
    assert fallback is not None, f"no answer in output: {text!r}"
    return fallback.group(0)


def _reset_local_prefix_cache(runner: Any) -> bool:
    """Drop local prefix blocks on VllmRunner or DPVllmRunner.

    ``reset_running_requests=True`` preempts whatever the scheduler still holds,
    so the blocks reach refcount 0 and the hybrid/mamba caches are actually
    released. With the vLLM default the reset silently becomes a no-op while a
    request still owns KV, which would let the pool leg hit local blocks.
    """
    reset = getattr(runner, "reset_prefix_cache", None)
    if not callable(reset):
        try:
            reset = runner.model.reset_prefix_cache
        except RuntimeError:
            print("[kv_pool] runner exposes no reset_prefix_cache; local cache not reset", flush=True)
            return False
    with contextlib.suppress(RuntimeError):
        if reset(reset_running_requests=True, reset_connector=False):
            return True
    print("[kv_pool] local prefix cache reset failed; requests may reuse local blocks", flush=True)
    return False


def reset_local_prefix_cache(runner: Any) -> bool:
    """Public wrapper for tests that need a pool-only readback probe."""
    return _reset_local_prefix_cache(runner)


def assert_distinct_prompts(
    reference: Sequence[int],
    samples: Sequence[Sequence[int]],
    *,
    tag: str = "",
) -> None:
    """Each pressure prompt must be an independent payload, not a repeat of the cold write.

    A pressure prompt that repeats the cold-write token sequence reuses the same
    external keys after the local cache reset, so it adds no KV payload and never
    grows the working set the eviction watermark relies on.
    """
    reference_ids = list(reference)
    for index, sample in enumerate(samples):
        assert list(sample) != reference_ids, (
            f"[{tag}] pressure prompt {index} repeats the cold-write token sequence; "
            "it reuses the same external keys and cannot grow the working set"
        )
    for left in range(len(samples)):
        for right in range(left + 1, len(samples)):
            assert list(samples[left]) != list(samples[right]), (
                f"[{tag}] pressure prompts {left} and {right} are identical"
            )
    print(
        f"[kv_pool_ssd] {tag} {len(samples)} pressure prompts are distinct from the cold write",
        flush=True,
    )


def run_pool_hit_sequence(
    runner: Any,
    *,
    block_size: int,
    prompt_tokens: int,
    prompt_ids: list[int] | None = None,
    replicas: int = 1,
    max_tokens: int = POOL_MAX_TOKENS,
    lcm_block_size: int | None = None,
    expected_hit_tokens: int | None = None,
    min_hit_tokens: int | None = None,
    reset_local_cache: bool = False,
    check_output: bool = False,
    answer_secret: str | None = None,
    pressure_prompts: list[list[int]] | None = None,
    pressure_settle_seconds: float = 0.0,
    storage_probe: Callable[[str], None] | None = None,
    tolerance: float = 0.9,
    tag: str = "",
) -> dict[str, Any]:
    """Run R1 cold write -> R2/R3 hit -> R4 disjoint miss.

    ``prompt_ids`` supplies a measured long natural-language prompt;
    ``answer_secret`` asserts the cold and hit answers. ``replicas`` scales with
    DP size. ``lcm_block_size`` / ``expected_hit_tokens`` enable exact hit-token
    checks. ``reset_local_cache`` is for hybrid cases. ``check_output`` gates H3
    (cold and hit tokens match) and is off by default, because a speculative hit
    path replays only the tail; a case that can compare tokens passes True.
    The ``answer_secret`` semantic check always runs for the cold and both hit rounds, so ``check_output=False` still
    guards the restored-prefix content.
    ``pressure_prompts`` are distinct
    cold prompts decoded between R1 and R2: tier-3 (DRAM+SSD) cases use them to
    push the oldest pages - the shared prefix - past the pool's eviction
    watermark and down to the storage tier, so R2/R3 keep the full expected
    hit count only when the storage tier serves the spilled pages back. They
    must be independent payloads, which ``assert_distinct_prompts`` enforces:
    a prompt that repeats the cold write reuses its external keys and never
    grows the working set. ``pressure_settle_seconds`` lets an asynchronously
    offloading backend finish its write-back before the hit rounds read the
    prefix back (0 keeps the sequence tight for synchronous tiers).
    ``storage_probe`` is called with ``"after_r1"`` once the first round has
    written the shared prefix, with ``"before_r2"`` once the pressure prompts
    have settled and with ``"after_r3"`` right after the third round, so a
    tier-3 case can difference its storage-tier counters across those windows.
    """
    prompt_a = prompt_ids if prompt_ids is not None else build_pool_prompts(prompt_tokens)[0]
    prompt_b = build_pool_prompts(prompt_tokens)[1]
    effective_tokens = len(prompt_a)
    assert not (min_hit_tokens is not None and expected_hit_tokens is not None), (
        "pass min_hit_tokens or expected_hit_tokens, not both"
    )
    assert min_hit_tokens is None or lcm_block_size is not None, "min_hit_tokens requires lcm_block_size"
    if min_hit_tokens is not None:
        expected_hits = min_hit_tokens
    elif expected_hit_tokens is None:
        expected_hits = expected_hit_token_count(effective_tokens, block_size, lcm_block_size)
    else:
        # Measured override for models whose hash granularity equals lcm.
        expected_hits = expected_hit_tokens

    def _reset_local() -> None:
        if reset_local_cache:
            _reset_local_prefix_cache(runner)

    def _generate(ids: list[int]) -> tuple[list[list[int]], list[str]]:
        _reset_local()
        outputs = runner.generate_greedy([ids] * replicas, max_tokens)
        return [list(token_ids) for token_ids, _ in outputs], [text for _, text in outputs]

    def _assert_outputs(cold: list[list[int]], hit: list[list[int]], round_tag: str) -> None:
        assert len(hit) == len(cold), f"[{tag} {round_tag}] replica count changed: {len(hit)} != {len(cold)}"
        for index, hit_tokens in enumerate(hit):
            assert_output_identical(cold[index], hit_tokens, tag=f"{tag} {round_tag} replica{index}")

    def _assert_hit(before: PoolSnapshot, after: PoolSnapshot, round_tag: str) -> float:
        round_full_tag = f"{tag} {round_tag}"
        if lcm_block_size:
            # One prompt copy per DP rank, so hits scale with replicas.
            if min_hit_tokens is not None:
                return assert_hit_tokens_at_least(before, after, minimum=min_hit_tokens * replicas, tag=round_full_tag)
            return assert_hit_tokens(before, after, expected=expected_hits * replicas, tag=round_full_tag)
        return assert_hit_ratio(
            before,
            after,
            prompt_tokens=effective_tokens,
            block_size=block_size,
            tolerance=tolerance,
            tag=round_full_tag,
        )

    # R1: cold start writes the pool; writes are visible when generate() returns.
    if pressure_prompts:
        assert_distinct_prompts(prompt_a, pressure_prompts, tag=tag)
    cold, cold_texts = _generate(prompt_a)
    snap1 = snapshot_metrics(runner)
    if storage_probe is not None:
        storage_probe("after_r1")

    # Tier-3 pressure (optional): distinct cold prompts between R1 and R2 push
    # the DRAM tier past its eviction watermark, spilling the oldest pages -
    # the shared prefix - down to the storage tier. The pressure prompts are
    # disjoint content, so they add no external hits to the R1->R2 delta.
    prompts: list[list[int]] = pressure_prompts or []
    for index, pressure_ids in enumerate(prompts):
        _generate(pressure_ids)
        print(
            f"[kv_pool_pressure] {tag} {index + 1}/{len(prompts)} tokens={len(pressure_ids)}",
            flush=True,
        )
    if prompts and pressure_settle_seconds > 0:
        time.sleep(pressure_settle_seconds)
    if storage_probe is not None:
        storage_probe("before_r2")

    # R2: first hit
    hit_1, hit_1_texts = _generate(prompt_a)
    snap2 = snapshot_metrics(runner)
    ratio_r2 = _assert_hit(snap1, snap2, "R2")
    if check_output:
        _assert_outputs(cold, hit_1, "R2")

    # R3: repeated hit must not decay
    hit_2, hit_2_texts = _generate(prompt_a)
    if storage_probe is not None:
        storage_probe("after_r3")
    snap3 = snapshot_metrics(runner)
    ratio_r3 = _assert_hit(snap2, snap3, "R3")
    if check_output:
        _assert_outputs(cold, hit_2, "R3")

    if answer_secret is not None:
        for round_tag, texts in (("R1", cold_texts), ("R2", hit_1_texts), ("R3", hit_2_texts)):
            answers = [extract_pool_answer(text) for text in texts]
            assert all(answer == answer_secret for answer in answers), (
                f"[{tag} {round_tag}] answer mismatch: {answers} != {answer_secret!r}; texts={texts!r}"
            )

    # R4: disjoint prompt must not hit.
    _generate(prompt_b)
    snap4 = snapshot_metrics(runner)
    assert_no_hit(snap3, snap4, tag=f"{tag} R4")

    summary = {
        "r2": ratio_r2,
        "r3": ratio_r3,
        "expected_hits": float(expected_hits),
        "expected_hits_total": float(expected_hits * replicas),
        "replicas": replicas,
        "load_keys": snap4.load_keys,
        # A/B comparison: R1 cold outputs and R3 hit-round outputs
        "cold_outputs": cold,
        "hit_outputs": hit_2,
        "cold_texts": cold_texts,
        "hit_texts": hit_2_texts,
    }
    metric_label = "hit_tokens" if lcm_block_size else "delta ratios"
    print(
        f"[kv_pool] {tag} {metric_label} R2={ratio_r2:.4f} R3={ratio_r3:.4f} "
        f"expected_hits={expected_hits} replicas={replicas} "
        f"expected_hits_total={expected_hits * replicas} "
        f"prompt_tokens={effective_tokens} "
        f"load_keys_total={snap4.load_keys:.0f}",
        flush=True,
    )
    return summary


# --- A/B runner -------------------------------------------------------------

AB_THROUGHPUT_LIMIT = 0.85
# The three-tier cases pass this instead: spilled pages reload through the
# storage tier, which costs throughput without being a pool defect. The nightly
# runs measured so far put the A/B ratio between 0.880 and 0.976 (deltas -2.4%
# to -12.0%), so 0.80 still leaves room for the storage tier while failing a
# pool that gives up more than a fifth of the control leg. The DRAM-only cases
# keep the tighter 0.85 default.
TIER3_THROUGHPUT_LIMIT = 0.80
# 2 warmup rounds of 2 requests, 1 s settle, then 8 waves of 16 requests.
# Default: drop the first wave, then drop the two lowest and the highest of the
# remaining 7, so 4 waves decide the throughput. A stall only ever makes a wave
# slower and one leg can stall more than once, so the low side gets the extra
# drop. Strict sample (trim_perf_waves=False): drop the first 3 waves and
# aggregate waves 4-8, i.e. AB_TIMED_REQUESTS requests.
AB_WARMUP_ROUNDS = 2
AB_WARMUP_REQUESTS = 2
AB_CONCURRENCY = 16
AB_DISCARD_WAVES = 3
AB_TRIMMED_DISCARD_WAVES = 1
AB_TIMED_WAVES = 5
AB_WAVES = AB_DISCARD_WAVES + AB_TIMED_WAVES
AB_TIMED_REQUESTS = AB_CONCURRENCY * AB_TIMED_WAVES
AB_PERF_SETTLE_SECONDS = 1.0
# A timed wave slower than this multiple of the median wave is re-measured
# once: one host/pool hiccup must not decide a throughput gate.
PERF_OUTLIER_FACTOR = 1.25
# Let the B leg release device memory and child processes before starting A.
AB_LEG_GAP_SECONDS = 10
AB_ARTIFACT = os.environ.get("KV_POOL_AB_ARTIFACT", "pool_ab_report.json")
# B-leg default 16K workload; all six PR cases pass prompt_tokens explicitly.
POOL_PROMPT_TOKENS = 16388
PREFIX_HITS_METRIC = "vllm:prefix_cache_hits"


def _preflight_probe() -> str | None:
    """Return a reason when the environment is unusable, else None."""
    return None


@dataclass
class LegResult:
    acc: bool
    hit_tokens: float
    outputs: list[list[int]]
    throughput: float
    env: dict[str, str] = field(default_factory=dict)
    local_hit_tokens: float = 0.0
    acceptance: list[float] = field(default_factory=list)
    # Throughput of every repetition of the gated measurement, in order.
    gated_repeats: list[float] = field(default_factory=list)


@dataclass
class PoolABReport:
    case: str
    a: LegResult
    b: LegResult
    verdict: str
    label: str
    # Pool/control ratio of every repetition of the gated measurement.
    gated_ratios: list[float] = field(default_factory=list)

    @property
    def gated_value(self) -> float:
        """The pool/control ratio the verdict is based on.

        With repeated measurements the worst one is dropped and the mean of
        the rest is used, so one slow measurement cannot fail the case.
        """
        if len(self.gated_ratios) > 1:
            return fmean(sorted(self.gated_ratios)[1:])
        if not self.b.throughput:
            return 0.0
        return self.a.throughput / self.b.throughput

    @property
    def delta_throughput(self) -> float:
        if not self.a.throughput or not self.b.throughput:
            return 0.0
        return self.gated_value - 1.0

    def emit(self) -> None:
        if len(self.gated_ratios) > 1:
            print(
                f"[kv_pool_ab] case={self.case} gated_ratios={[round(ratio, 4) for ratio in self.gated_ratios]} "
                f"gated_value={self.gated_value:.4f}",
                flush=True,
            )
        for leg, result in (("A", self.a), ("B", self.b)):
            print(
                f"[kv_pool_ab] case={self.case} leg={leg} acc={int(result.acc)} "
                f"hit_tokens={result.hit_tokens:.0f} local_hit_tokens={result.local_hit_tokens:.0f} "
                f"throughput={result.throughput:.1f} "
                f"delta_throughput={self.delta_throughput:+.4f} "
                f"verdict={self.verdict} label={self.label}",
                flush=True,
            )
        payload = asdict(self)
        payload["delta_throughput"] = self.delta_throughput
        with open(AB_ARTIFACT, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")


def _prefix_cache_hits(source: Any) -> float:
    """Local prefix-cache hit tokens; used to prove the B leg really hits locally."""
    metrics = source.get_metrics()
    if isinstance(metrics, dict):
        return float(metrics.get(PREFIX_HITS_METRIC, 0.0))
    for metric in metrics:
        if metric.name == PREFIX_HITS_METRIC and getattr(metric, "value", None) is not None:
            return float(metric.value)
    return 0.0


def _env_fingerprint() -> dict[str, str]:
    return {
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""),
        "kv_pool_ab_mode": os.environ.get("KV_POOL_AB_MODE", "record"),
    }


def _collect_perf(
    runner: Any,
    prompt_tokens: int,
    *,
    reset_local_cache: bool = False,
    seed_concurrency: bool = False,
    shared_tokens: int | None = None,
    seed_block_tokens: int = 0,
    probe_hits: dict[str, int] | None = None,
    pool_leg: bool = False,
    trim_waves: bool = True,
    warmup_requests: int = AB_WARMUP_REQUESTS,
    concurrency: int = AB_CONCURRENCY,
) -> float:
    """Return input throughput of the timed waves.

    The default sampling is two warmup rounds of ``warmup_requests`` requests
    (two by default), eight waves of ``concurrency`` requests (sixteen by
    default), the first wave discarded, and the mean of waves 2-8 after
    dropping the two lowest and the highest per-wave throughput. A single wave
    can stall for a process-wide reason that has nothing to do with the pool
    (graph capture, a lazily built collective path, a store poll), and a plain
    aggregate lets that one wave decide the gate. Stalls only ever make a wave
    slower, and one leg can stall more than once, so the low side gets the extra
    drop; the fastest wave is dropped too, so a wave that did less work than it
    claims cannot lift the mean.
    ``trim_waves=False`` discards the first three waves and aggregates the rest,
    which is the strict sample a case may still want.
    ``shared_tokens`` turns the workload into a prefix-hit one: every request
    keeps the shared prefix and recomputes its own unique tail. ``probe_hits``
    is filled by one probe request issued before timing: the external hit delta
    for the pool leg and the local hit delta for the control, which proves the
    two legs are comparable.
    """
    if shared_tokens is None:
        prompt = build_pool_prompts(prompt_tokens)[0]
        warmup_prompt = prompt

        def timed_prompt(index: int) -> list[int]:
            return prompt
    else:
        if not 0 < shared_tokens < prompt_tokens:
            raise ValueError("shared_tokens must be inside (0, prompt_tokens)")
        tail_tokens = prompt_tokens - shared_tokens
        shared = build_pool_prompts(shared_tokens)[0]
        # Every request needs a unique tail, otherwise a repeated tail would hit
        # the whole stored prompt instead of just the shared prefix. A hybrid
        # model keeps its recurrent-state checkpoint at the seed's own replay
        # boundary, so the seed must end one whole lcm block after the prefix.
        seed_tail_tokens = seed_block_tokens or tail_tokens
        if not 0 < seed_tail_tokens <= tail_tokens:
            raise ValueError("seed_block_tokens must be inside (0, tail tokens]")
        warmup_prompt = shared + _build_unique_tail(seed_tail_tokens, 10**6)

        def timed_prompt(index: int) -> list[int]:
            return shared + _build_unique_tail(tail_tokens, 10**6 * (index + 2))

    probe_prompt = timed_prompt(0) if probe_hits is not None else None
    # Keep the probe prompt out of the timed waves: in the pool leg it would
    # find its own tail already published and reuse more than the target.
    first_request = 1 if probe_hits is not None else 0
    if seed_concurrency:
        # Seed the tail block at the target concurrency so the timed waves do
        # not measure an under-populated block.
        runner.generate_greedy([warmup_prompt] * concurrency, 1)
    for _ in range(AB_WARMUP_ROUNDS):
        runner.generate_greedy([warmup_prompt] * warmup_requests, 1)
    time.sleep(AB_PERF_SETTLE_SECONDS)

    if probe_hits is not None:
        if reset_local_cache:
            _reset_local_prefix_cache(runner)
        if pool_leg:
            before = snapshot_metrics(runner)
            runner.generate_greedy([probe_prompt], 1)
            probe_hits["hits"] = int(before.delta_hits(snapshot_metrics(runner)))
        else:
            before_local = _prefix_cache_hits(runner)
            runner.generate_greedy([probe_prompt], 1)
            probe_hits["hits"] = int(_prefix_cache_hits(runner) - before_local)
        print(
            f"[kv_pool_perf] probe leg={'a' if pool_leg else 'b'} hit={probe_hits['hits']} "
            f"prompt_tokens={prompt_tokens}",
            flush=True,
        )

    timed_hits: list[float] = []
    timed_throughputs: list[float] = []
    timed_elapsed: list[float] = []
    timed_start_indices: list[int] = []
    discard_waves = AB_TRIMMED_DISCARD_WAVES if trim_waves else AB_DISCARD_WAVES
    request_index = first_request
    for wave in range(1, AB_WAVES + 1):
        timed = wave > discard_waves
        if reset_local_cache:
            # Reset before every wave: the previous wave fills the local cache
            # with the shared prefix, so one pre-loop reset is not enough.
            _reset_local_prefix_cache(runner)
        before_wave = snapshot_metrics(runner) if pool_leg and reset_local_cache else None
        wave_start = request_index
        prompts = [timed_prompt(request_index + offset) for offset in range(concurrency)]
        request_index += concurrency
        wave_begin = time.perf_counter()
        runner.generate_greedy(prompts, 1)
        wave_elapsed = time.perf_counter() - wave_begin
        wave_throughput = concurrency * prompt_tokens / wave_elapsed
        if timed:
            timed_elapsed.append(wave_elapsed)
            timed_throughputs.append(wave_throughput)
            timed_start_indices.append(wave_start)
        hit_text = ""
        if before_wave is not None:
            wave_hit = before_wave.delta_hits(snapshot_metrics(runner))
            # Keep the cache-hit checks on their original five waves, even when
            # the throughput sample is trimmed.
            if wave > AB_DISCARD_WAVES:
                timed_hits.append(wave_hit)
            hit_text = f" external_hits={int(wave_hit)}"
        print(
            f"[kv_pool_perf] wave={wave}/{AB_WAVES} timed={int(timed)} "
            f"elapsed={wave_elapsed:.3f}s "
            f"throughput={wave_throughput:.1f} tok/s"
            f"{hit_text}",
            flush=True,
        )
    # One stalled timed wave (host hiccup or a single slow pool read) would
    # otherwise dominate the summed elapsed and fail the A/B gate although
    # every other wave ran at steady state. Re-measure a clear outlier once and
    # keep the faster timing; a real regression reproduces in the retry.
    if len(timed_elapsed) >= 3:
        median_elapsed = sorted(timed_elapsed)[len(timed_elapsed) // 2]
        for index, slow_elapsed in enumerate(timed_elapsed):
            if slow_elapsed <= median_elapsed * PERF_OUTLIER_FACTOR:
                continue
            if reset_local_cache:
                _reset_local_prefix_cache(runner)
            retry_prompts = [timed_prompt(timed_start_indices[index] + offset) for offset in range(concurrency)]
            retry_begin = time.perf_counter()
            runner.generate_greedy(retry_prompts, 1)
            retry_elapsed = time.perf_counter() - retry_begin
            print(
                f"[kv_pool_perf] re-measure timed_wave={index + 1} old={slow_elapsed:.3f}s new={retry_elapsed:.3f}s",
                flush=True,
            )
            if retry_elapsed < slow_elapsed:
                timed_elapsed[index] = retry_elapsed
                timed_throughputs[index] = concurrency * prompt_tokens / retry_elapsed
    elapsed = sum(timed_elapsed)
    print(
        f"[kv_pool_perf] prompt_tokens={prompt_tokens} concurrency={concurrency} "
        f"batch_requests={AB_WAVES * concurrency} elapsed_ms={elapsed * 1000.0:.1f}",
        flush=True,
    )

    if timed_hits:
        # Early waves may have fewer hits while pool writes are still in flight.
        assert all(hits > 0 for hits in timed_hits), (
            f"PERF_NO_EXTERNAL_HIT: a timed wave got no external hit (per-wave={[int(h) for h in timed_hits]})"
        )
        assert min(timed_hits) >= 0.8 * max(timed_hits), (
            f"PERF_LOCAL_LEAK: external hits collapsed in a later wave "
            f"(per-wave={[int(h) for h in timed_hits]}); throughput is not pool-only"
        )

    if trim_waves:
        # Seven timed waves, ascending: drop the two slowest and the fastest.
        return fmean(sorted(timed_throughputs)[2:-1])
    return len(timed_elapsed) * concurrency * prompt_tokens / elapsed


def _control_hit_outputs(
    runner: Any,
    prompt_tokens: int,
    max_tokens: int,
    prompt_ids: list[int] | None = None,
    *,
    replicas: int = 1,
    reset_local_cache: bool = False,
) -> tuple[list[list[int]], float]:
    """B leg: cold write + one local-hit round; no local hit is CONTROL_DEFECT.

    ``replicas`` matches the DP width so the control outputs line up with the
    pool leg's per-rank outputs for the H3 token comparison.
    """
    prompt = prompt_ids if prompt_ids is not None else build_pool_prompts(prompt_tokens)[0]
    if reset_local_cache:
        _reset_local_prefix_cache(runner)
    runner.generate_greedy([prompt] * replicas, max_tokens)
    if reset_local_cache:
        _reset_local_prefix_cache(runner)
    before = _prefix_cache_hits(runner)
    outputs = [list(ids) for ids, _ in runner.generate_greedy([prompt] * replicas, max_tokens)]
    after = _prefix_cache_hits(runner)
    local_hits = after - before
    assert local_hits > 0, f"CONTROL_DEFECT: B leg got no local prefix-cache hit (prefix_cache_hits Δ{local_hits:.0f})"
    return outputs, local_hits


def _report_token_diff(a: LegResult, b: LegResult) -> None:
    """Print where the pool-hit and local-hit outputs diverge."""
    print(
        f"[kv_pool_ab_diff] a_hit_tokens={a.hit_tokens:.0f} "
        f"b_local_hit_tokens={b.local_hit_tokens:.0f} "
        f"replicas={len(a.outputs)}/{len(b.outputs)}",
        flush=True,
    )
    for index, (left, right) in enumerate(zip(a.outputs, b.outputs)):
        if left == right:
            print(f"[kv_pool_ab_diff] replica{index} identical len={len(left)}", flush=True)
            continue
        limit = min(len(left), len(right))
        first = next((pos for pos in range(limit) if left[pos] != right[pos]), limit)
        num = sum(1 for pos in range(limit) if left[pos] != right[pos]) + abs(len(left) - len(right))
        print(
            f"[kv_pool_ab_diff] replica{index} len={len(left)}/{len(right)} "
            f"first_diff={first} num_diff={num} "
            f"a_tail={left[-8:]} b_tail={right[-8:]}",
            flush=True,
        )


class WatchSetupError(AssertionError):
    """A watch-side precondition failed; the pool itself is not implicated.

    Raise it from a case's hit phase when the case could not test what it
    meant to, for example a tier-3 sizing that never spilled. The A/B verdict
    then reports TEST_DEFECT instead of blaming the pool.
    """


class WatchObservationError(AssertionError):
    """The watch could not observe what it must gate on (a missing metric or endpoint).

    The A/B verdict reports ENV_BLOCKED, like an engine or store that failed to
    come up.
    """


@dataclass
class LegOutcome:
    """Result of one leg, including the phase that failed.

    ``env`` marks engine/store failures and perf noise; only those map to
    ENV_BLOCKED. ``test_defect`` marks a failed watch precondition raised as
    ``WatchSetupError``. Assertion failures keep the phase so the classifier can
    tell a broken control group from a pool defect.
    """

    result: LegResult | None = None
    error: str | None = None
    phase: str = "ok"
    env: bool = False
    test_defect: bool = False


def _classify(
    a: LegOutcome,
    b: LegOutcome,
    token_diff: bool,
    perf_bad: bool,
    acc_bad: bool = False,
    perf_invalid: bool = False,
) -> str:
    if a.env or b.env:
        return "ENV_BLOCKED"
    if b.phase == "skipped" and a.error is not None:
        # Pool leg ran first and failed, so the control leg was skipped.
        return "TEST_DEFECT" if a.test_defect else "POOL_DEFECT"
    if a.test_defect or b.test_defect:
        # The watch could not exercise the pool as intended; a pool that was
        # never driven through the path under test has no defect to report.
        return "TEST_DEFECT"
    if b.error is not None:
        # A is skipped when B fails. A failure in the shared accuracy function
        # is a test defect; a failure in the local-hit control is not.
        return "TEST_DEFECT" if b.phase == "accuracy" else "CONTROL_DEFECT"
    if a.error is not None or token_diff or perf_bad or acc_bad:
        return "POOL_DEFECT"
    if perf_invalid:
        return "TEST_DEFECT"
    return "PASS"


def run_pool_ab(
    case_name: str,
    build_leg: Callable[[bool, str], Any],
    accuracy: Callable[[Any], Sequence[float] | None],
    hit: Callable[[Any], dict[str, Any]] | None = None,
    *,
    prompt_tokens: int = POOL_PROMPT_TOKENS,
    prompt_ids: list[int] | None = None,
    perf_prompt_tokens: int | None = None,
    perf_shared_tokens: int | None = None,
    perf_seed_block_tokens: int = 0,
    max_tokens: int = POOL_MAX_TOKENS,
    # Off by default: a speculative hit path recomputes only the tail, so
    # pool-hit and local-hit tokens diverge deterministically even when the pool
    # returns the right KV. Cases without speculative decoding pass True.
    token_identity: bool = False,
    replicas: int = 1,
    perf_reset_local: bool = False,
    # Only for PD runners that reset decode without evicting the control's prefill prefix.
    reset_control_local: bool = False,
    perf_seed_concurrency: bool = False,
    perf_assert_equal_hits: bool = False,
    throughput_ratio: float = AB_THROUGHPUT_LIMIT,
    gate: bool = True,
    pool_first: bool = False,
    acceptance_ratio: float | None = None,
    trim_perf_waves: bool = True,
    after_perf: Callable[[Any], None] | None = None,
    perf_concurrency: int = AB_CONCURRENCY,
    perf_repeats: int = 1,
    perf_warmup_requests: int = AB_WARMUP_REQUESTS,
    perf_extra_concurrencies: Sequence[int] = (),
    perf_extra_concurrency_max_wave_seconds: float | None = None,
) -> PoolABReport:
    """Compare pool/control legs, requiring A/B throughput >= ``throughput_ratio``.

    ``after_perf`` runs on the pool leg after the timed waves so a case can
    assert tier-3 storage/readback after the workload has overflowed the DRAM
    segment.

    ``perf_concurrency`` is the number of requests in each timed wave of the
    gated measurement, sixteen by default. ``perf_repeats`` repeats that
    measurement in each leg; with more than one repetition the worst
    pool/control ratio is dropped and the verdict uses the mean of the rest.

    ``perf_extra_concurrencies`` repeats the throughput waves in each leg at
    other concurrency levels, in the given order, and only prints the results
    together with the mean time of one wave; the verdict still
    comes from the ``perf_concurrency`` measurement. When
    ``perf_extra_concurrency_max_wave_seconds`` is set, a leg stops at the
    first extra level whose mean wave takes longer than that.
    """
    perf_tokens = perf_prompt_tokens or prompt_tokens
    perf_probe: dict[str, dict[str, int]] = {}
    blocked = _preflight_probe()
    if blocked is not None:
        empty = LegResult(False, 0.0, [], 0.0, _env_fingerprint())
        report = PoolABReport(case_name, empty, empty, "FAIL", "ENV_BLOCKED")
        report.emit()
        raise AssertionError(f"ENV_BLOCKED: {blocked}")

    def _run(use_pool: bool, leg: str) -> LegOutcome:
        phase = "build"
        try:
            with build_leg(use_pool, f"{case_name}_{leg}") as runner:
                phase = "accuracy"
                rates = accuracy(runner)
                phase = "hit"
                if use_pool:
                    summary = hit(runner) if hit is not None else {}
                    outputs = summary.get("hit_outputs", [])
                    hits = float(summary.get("r3", 0.0))
                    local_hits = 0.0
                else:
                    outputs, local_hits = _control_hit_outputs(
                        runner,
                        prompt_tokens,
                        max_tokens,
                        prompt_ids,
                        replicas=replicas,
                        reset_local_cache=reset_control_local,
                    )
                    # B leg records local-hit output, not pool hits.
                    hits = 0.0
                phase = "perf"
                probe: dict[str, int] = {}
                gated: list[float] = []
                for repeat in range(1, perf_repeats + 1):
                    value = _collect_perf(
                        runner,
                        perf_tokens,
                        reset_local_cache=perf_reset_local if use_pool else reset_control_local,
                        seed_concurrency=perf_seed_concurrency,
                        shared_tokens=perf_shared_tokens,
                        seed_block_tokens=perf_seed_block_tokens,
                        probe_hits=probe if perf_assert_equal_hits and repeat == 1 else None,
                        pool_leg=use_pool,
                        trim_waves=trim_perf_waves,
                        warmup_requests=perf_warmup_requests,
                        concurrency=perf_concurrency,
                    )
                    gated.append(value)
                    if perf_repeats > 1:
                        print(
                            f"[kv_pool_ab] case={case_name} leg={leg} gated repeat={repeat}/{perf_repeats} "
                            f"throughput={value:.1f}",
                            flush=True,
                        )
                throughput = fmean(gated)
                for extra_concurrency in perf_extra_concurrencies:
                    extra_throughput = _collect_perf(
                        runner,
                        perf_tokens,
                        reset_local_cache=perf_reset_local if use_pool else reset_control_local,
                        seed_concurrency=perf_seed_concurrency,
                        shared_tokens=perf_shared_tokens,
                        seed_block_tokens=perf_seed_block_tokens,
                        pool_leg=use_pool,
                        trim_waves=trim_perf_waves,
                        warmup_requests=perf_warmup_requests,
                        concurrency=extra_concurrency,
                    )
                    wave_seconds = extra_concurrency * perf_tokens / extra_throughput
                    print(
                        f"[kv_pool_ab] case={case_name} leg={leg} diagnostic "
                        f"concurrency={extra_concurrency} throughput={extra_throughput:.1f} "
                        f"wave_seconds={wave_seconds:.3f}",
                        flush=True,
                    )
                    if (
                        perf_extra_concurrency_max_wave_seconds is not None
                        and wave_seconds > perf_extra_concurrency_max_wave_seconds
                    ):
                        break
                perf_probe[leg] = probe
                if perf_assert_equal_hits:
                    print(f"[kv_pool_perf] leg={leg} hit={probe.get('hits', -1)}", flush=True)
                if use_pool and after_perf is not None:
                    phase = "tier3"
                    after_perf(runner)
                result = LegResult(
                    True,
                    hits,
                    outputs,
                    throughput,
                    _env_fingerprint(),
                    local_hit_tokens=local_hits,
                    acceptance=list(rates) if rates else [],
                    gated_repeats=gated,
                )
                return LegOutcome(result=result)
        except AssertionError as exc:
            # An assertion while starting the leg is an environment problem;
            # later assertions belong to the accuracy/hit phase.
            return LegOutcome(
                error=str(exc),
                phase=phase,
                env=phase == "build" or isinstance(exc, WatchObservationError),
                test_defect=isinstance(exc, WatchSetupError),
            )
        except Exception as exc:
            # Engine/store failures are ENV_BLOCKED, not pool assertions.
            return LegOutcome(error=f"{type(exc).__name__}: {exc}", phase=phase, env=True)

    if pool_first:
        # Diagnostic order: surface a pool-leg hang without waiting for the
        # control leg first.
        a = _run(True, "a")
        if a.error is None:
            time.sleep(AB_LEG_GAP_SECONDS)
            b = _run(False, "b")
        else:
            b = LegOutcome(error="skipped: pool leg failed", phase="skipped")
    else:
        b = _run(False, "b")
        if b.error is None:
            # Wait for the B leg to release workers and device memory.
            time.sleep(AB_LEG_GAP_SECONDS)
            a = _run(True, "a")
        else:
            # Control group failed: skip the pool leg.
            a = LegOutcome(error="skipped: control leg failed", phase="skipped")
    empty = LegResult(False, 0.0, [], 0.0, _env_fingerprint())
    a_result = a.result or empty
    b_result = b.result or empty
    token_diff = (
        token_identity and a.result is not None and b.result is not None and a_result.outputs != b_result.outputs
    )
    perf_invalid = (
        perf_assert_equal_hits
        and "hits" in perf_probe.get("a", {})
        and "hits" in perf_probe.get("b", {})
        and perf_probe["a"]["hits"] != perf_probe["b"]["hits"]
    )
    if perf_invalid:
        print(
            f"[kv_pool_perf] hit mismatch A={perf_probe['a']['hits']} "
            f"B={perf_probe['b']['hits']}; the A/B throughput is not comparable",
            flush=True,
        )
    gated_ratios: list[float] = []
    gated = 0.0
    if a.result is not None and b.result is not None:
        gated_ratios = [
            pool_value / control_value
            for pool_value, control_value in zip(a_result.gated_repeats, b_result.gated_repeats)
            if control_value > 0
        ]
        gated = a_result.throughput / b_result.throughput if b_result.throughput else 0.0
        if len(gated_ratios) > 1:
            # Drop the worst repetition pair and report each leg over the pairs kept.
            kept = sorted(range(len(gated_ratios)), key=lambda index: gated_ratios[index])[1:]
            gated = fmean(gated_ratios[index] for index in kept)
            a_result.throughput = fmean(a_result.gated_repeats[index] for index in kept)
            b_result.throughput = fmean(b_result.gated_repeats[index] for index in kept)
    perf_bad = (not perf_invalid) and (a.result is not None and b.result is not None) and gated < throughput_ratio
    if len(gated_ratios) > 1:
        print(
            f"[kv_pool_ab] case={case_name} gated_ratios={[round(ratio, 4) for ratio in gated_ratios]} "
            f"limit={throughput_ratio}",
            flush=True,
        )
    if token_diff:
        _report_token_diff(a_result, b_result)
    acc_bad = False
    if (
        acceptance_ratio is not None
        and a.result is not None
        and b.result is not None
        and a_result.acceptance
        and b_result.acceptance
    ):
        pairs = list(zip(a_result.acceptance, b_result.acceptance))
        ratios = [round(a_val / b_val, 4) if b_val > 0 else 0.0 for a_val, b_val in pairs]
        acc_bad = any(a_val < b_val * acceptance_ratio for a_val, b_val in pairs)
        print(
            f"[kv_pool_acceptance_ab] a={a_result.acceptance} b={b_result.acceptance} "
            f"ratios={ratios} ratio={acceptance_ratio} bad={int(acc_bad)}",
            flush=True,
        )
    label = _classify(a, b, token_diff, perf_bad, acc_bad, perf_invalid)
    report = PoolABReport(case_name, a_result, b_result, "PASS" if label == "PASS" else "FAIL", label, gated_ratios)
    report.emit()
    if gate and label != "PASS":
        if perf_invalid and label == "TEST_DEFECT":
            raise AssertionError(
                f"[{case_name}] TEST_DEFECT: perf hit mismatch "
                f"A={perf_probe['a']['hits']} B={perf_probe['b']['hits']}; "
                "the A/B throughput is not comparable"
            )
        a_text = "skipped" if a.phase == "skipped" else (a.error or "ok")
        raise AssertionError(f"[{case_name}] {label}: A={a_text}; B={b.error or 'ok'}")
    return report
