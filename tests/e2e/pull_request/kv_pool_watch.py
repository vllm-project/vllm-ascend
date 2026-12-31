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
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import fmean
from typing import Any

import regex as re

HITS_METRIC = "vllm:external_prefix_cache_hits"
QUERIES_METRIC = "vllm:external_prefix_cache_queries"
LOAD_KEYS_METRIC = "vllm:ascend_store_load_get_keys"
DELAYED_BLOCKS_METRIC = "vllm:ascend_store_delayed_release_blocks"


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
    # Batch pressure prompts for DP cases whose replicas need distinct
    # content: each batch is sent in one call, one prompt per replica.
    pressure_batches: list[list[list[int]]] | None = None,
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
    ``pressure_batches`` is an alternative for DP cases that need a distinct
    pressure prompt per replica; every batch is sent as one request group.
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

    if pressure_prompts and pressure_batches:
        raise ValueError("pass pressure_prompts or pressure_batches, not both")
    pressure_samples = list(pressure_prompts or [])
    for batch in pressure_batches or []:
        pressure_samples.extend(batch)

    # R1: cold start writes the pool; writes are visible when generate() returns.
    if pressure_samples:
        assert_distinct_prompts(prompt_a, pressure_samples, tag=tag)
    cold, cold_texts = _generate(prompt_a)
    snap1 = snapshot_metrics(runner)
    if storage_probe is not None:
        storage_probe("after_r1")

    # Tier-3 pressure (optional): distinct cold prompts between R1 and R2 push
    # the DRAM tier past its eviction watermark, spilling the oldest pages -
    # the shared prefix - down to the storage tier. The pressure prompts are
    # disjoint content, so they add no external hits to the R1->R2 delta.
    for index, batch in enumerate(pressure_batches or []):
        _reset_local()
        runner.generate_greedy(batch, 1)
        print(
            f"[kv_pool_pressure] {tag} {index + 1}/{len(pressure_batches or [])} "
            f"prompts={len(batch)} tokens={len(batch[0])}",
            flush=True,
        )

    prompts: list[list[int]] = pressure_prompts or []
    for index, pressure_ids in enumerate(prompts):
        _generate(pressure_ids)
        print(
            f"[kv_pool_pressure] {tag} {index + 1}/{len(prompts)} tokens={len(pressure_ids)}",
            flush=True,
        )
    if (prompts or pressure_batches) and pressure_settle_seconds > 0:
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


@dataclass
class PoolABReport:
    case: str
    a: LegResult
    b: LegResult
    verdict: str
    label: str

    @property
    def delta_throughput(self) -> float:
        if not self.a.throughput or not self.b.throughput:
            return 0.0
        return self.a.throughput / self.b.throughput - 1.0

    def emit(self) -> None:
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
    wave_hits: bool = False,
    seed_concurrency: bool = False,
    shared_tokens: int | None = None,
    seed_block_tokens: int = 0,
    probe_hits: dict[str, int] | None = None,
    pool_leg: bool = False,
    trim_waves: bool = True,
) -> float:
    """Return input throughput of the timed waves.

    The default sampling is two warmup rounds of two requests, eight waves of
    sixteen requests, the first wave discarded, and the mean of waves 2-8 after
    dropping the two lowest and the highest per-wave throughput. A single wave
    can stall for a process-wide reason that has nothing to do with the pool
    (graph capture, a lazily built collective path, a store poll), and a plain
    aggregate lets that one wave decide the gate. Stalls only ever make a wave
    slower, and one leg can stall more than once, so the low side gets the extra
    drop; the fastest wave is dropped too, so a wave that did less work than it
    claims cannot lift the mean.
    ``trim_waves=False`` discards the first three waves and aggregates the rest,
    which is the strict sample a case may still want.
    ``wave_hits`` records the external pool hits of every wave on the pool leg
    and gates on them, independent of whether a local cache reset is needed.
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
        runner.generate_greedy([warmup_prompt] * AB_CONCURRENCY, 1)
    for _ in range(AB_WARMUP_ROUNDS):
        runner.generate_greedy([warmup_prompt] * AB_WARMUP_REQUESTS, 1)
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
    elapsed = 0.0
    discard_waves = AB_TRIMMED_DISCARD_WAVES if trim_waves else AB_DISCARD_WAVES
    request_index = first_request
    for wave in range(1, AB_WAVES + 1):
        timed = wave > discard_waves
        if reset_local_cache:
            # Reset before every wave: the previous wave fills the local cache
            # with the shared prefix, so one pre-loop reset is not enough.
            _reset_local_prefix_cache(runner)
        # A local-cache reset on the pool leg already implies per-wave hit
        # checks; `wave_hits` adds the same checks to legs that need no reset.
        before_wave = snapshot_metrics(runner) if pool_leg and (wave_hits or reset_local_cache) else None
        prompts = [timed_prompt(request_index + offset) for offset in range(AB_CONCURRENCY)]
        request_index += AB_CONCURRENCY
        wave_begin = time.perf_counter()
        runner.generate_greedy(prompts, 1)
        wave_elapsed = time.perf_counter() - wave_begin
        wave_throughput = AB_CONCURRENCY * prompt_tokens / wave_elapsed
        if timed:
            elapsed += wave_elapsed
            timed_throughputs.append(wave_throughput)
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
    print(
        f"[kv_pool_perf] prompt_tokens={prompt_tokens} concurrency={AB_CONCURRENCY} "
        f"batch_requests={AB_WAVES * AB_CONCURRENCY} elapsed_ms={elapsed * 1000.0:.1f}",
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
    return AB_TIMED_REQUESTS * prompt_tokens / elapsed


def _control_hit_outputs(
    runner: Any,
    prompt_tokens: int,
    max_tokens: int,
    prompt_ids: list[int] | None = None,
    *,
    reset_local_cache: bool = False,
) -> tuple[list[list[int]], float]:
    """B leg: cold write + one local-hit round; no local hit is CONTROL_DEFECT."""
    prompt = prompt_ids if prompt_ids is not None else build_pool_prompts(prompt_tokens)[0]
    if reset_local_cache:
        _reset_local_prefix_cache(runner)
    runner.generate_greedy([prompt], max_tokens)
    if reset_local_cache:
        _reset_local_prefix_cache(runner)
    before = _prefix_cache_hits(runner)
    outputs = [list(ids) for ids, _ in runner.generate_greedy([prompt], max_tokens)]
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
    """Prove the memcache tier-3 path with eviction, SSD flush and read-back.

    Distinct pressure prompts overflow the DRAM tier; the readback prompt must
    then hit from the pool while the MetaService flush, the UnderFS files and
    the SSD->DRAM rewarm counters all advance. A run that never spills or never
    rewarms is a watch precondition failure (``TEST_DEFECT``), not a pool defect;
    a missing hit or a wrong readback answer stays a pool assertion.
    """

    def _metric(metrics: dict[str, float], name: str) -> float:
        return metrics.get(name, 0.0)

    def _delta(metrics_before: dict[str, float], metrics_after: dict[str, float], name: str) -> float:
        return _metric(metrics_after, name) - _metric(metrics_before, name)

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
    tag: str = "",
    timeout_seconds: float = 120.0,
    poll_seconds: float = 5.0,
    drain_poll_seconds: float = 1.0,
) -> Callable[[str], None]:
    """Return a ``storage_probe`` that gates memcache SSD write and read in R1-R3.

    ``after_r1`` records the eviction/flush baseline. ``before_r2`` requires
    DRAM eviction, SSD flush and UnderFS data after the pressure prompts, then
    waits for eviction to drain. ``after_r3`` requires SSD->DRAM read evidence
    for the R2/R3 hits. Missing storage activity is a watch setup failure, not
    a pool assertion.
    """
    window: dict[str, Any] = {}

    def _metric(metrics: dict[str, float], name: str) -> float:
        return metrics.get(name, 0.0)

    def _delta(before: dict[str, float], after: dict[str, float], name: str) -> float:
        return _metric(after, name) - _metric(before, name)

    def probe(stage: str) -> None:
        if stage == "after_r1":
            window["after_r1"] = _read_memcache_metrics(metrics_url)
            return
        if stage == "before_r2":
            baseline = window.get("after_r1")
            if baseline is None:
                raise WatchSetupError(f"[{tag}] tier-3 probe saw R2 without an R1 baseline")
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
                if evict_delta > 0 and flush_delta > 0 and file_count > 0 and bytes_on_disk > 0:
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(poll_seconds)
            if evict_delta <= 0:
                raise WatchSetupError(
                    f"[{tag}] tier-3 hit pressure did not evict DRAM blocks: "
                    f"evict_delta={evict_delta:.0f}; increase the pressure prompts or adjust the DRAM tier"
                )
            if flush_delta <= 0 or file_count <= 0 or bytes_on_disk <= 0:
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
    perf_reset_local: bool = False,
    wave_hits: bool = False,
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
) -> PoolABReport:
    """Compare pool/control legs, requiring A/B throughput >= ``throughput_ratio``.

    ``after_perf`` runs on the pool leg after the timed waves so a case can
    assert tier-3 storage/readback after the workload has overflowed the DRAM
    segment.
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
                        runner, prompt_tokens, max_tokens, prompt_ids, reset_local_cache=reset_control_local
                    )
                    # B leg records local-hit output, not pool hits.
                    hits = 0.0
                phase = "perf"
                probe: dict[str, int] = {}
                throughput = _collect_perf(
                    runner,
                    perf_tokens,
                    reset_local_cache=perf_reset_local if use_pool else reset_control_local,
                    wave_hits=wave_hits,
                    seed_concurrency=perf_seed_concurrency,
                    shared_tokens=perf_shared_tokens,
                    seed_block_tokens=perf_seed_block_tokens,
                    probe_hits=probe if perf_assert_equal_hits else None,
                    pool_leg=use_pool,
                    trim_waves=trim_perf_waves,
                )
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
    perf_bad = (not perf_invalid) and (
        a.result is not None and b.result is not None and a_result.throughput < b_result.throughput * throughput_ratio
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
    report = PoolABReport(case_name, a_result, b_result, "PASS" if label == "PASS" else "FAIL", label)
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
