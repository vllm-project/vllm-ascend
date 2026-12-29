"""Request-rate auto-tuning for vllm bench cases (``request_rate: tune_max``).

A perf test case may leave the load uncapped and instead ask veriflow
to find the **maximum request rate** (``vllm bench serve --request-rate``)
whose run still satisfies ALL of the case's acceptance criteria. The
tuning happens after the server is up and before the case's real test, in
three phases (the scale discipline is the point: the rate the final test
runs at must have been CONFIRMED at the final test's own prompt count —
a rate that only passes with 64 probes can still fail the real 100-prompt
test, because a longer open-loop run accumulates a deeper queue):

  1. **Bracket** (small probes, ``PROBE_NUM_PROMPTS``): probe at
     ``DEFAULT_REQUEST_RATE``; fail → halve, pass → double, until a
     passing/failing bracket [lo, hi] exists; then bisect coarsely while
     the bracket gap is still >= ``FULL_SCALE_INTERVAL_THRESHOLD``.
  2. **Full-scale confirm** (only when the case's real prompt count is
     larger than a probe): re-probe at ``lo`` with the REAL prompt count.
     If it fails, the failure is fed back into the bracket (``hi = lo``)
     and the search continues DOWNWARD at full scale until a full-scale
     passing rate exists.
  3. **Fine bisect** at the real prompt count until the bracket gap is
     smaller than ``RATE_INTERVAL_THRESHOLD``.

The result is ``lo`` — a rate that was actually probed and PASSED at the
final test's scale — and the case's real test runs at that rate. (When the
real count is <= ``PROBE_NUM_PROMPTS`` the probe is already the harder
test, so phases 2-3 keep using probe-scale runs and the behaviour is the
classic two-phase search.)

**Adaptive probe sizing** (``PROBE_DURATION_FACTOR``, default 3): a fixed
``PROBE_NUM_PROMPTS`` probe passes trivially at ANY rate on a
high-capacity server — the same N requests front-load in a shrinking
window and the queue never sustains long enough to expose latency
degradation, so the bracket keeps doubling past the real saturation
point. Instead each "small" probe's prompt count is sized so the probe
sustains the load for ~``PROBE_DURATION_FACTOR`` × mean E2EL (Little:
steady-state in-flight ≈ rate × E2EL) — long enough for the queue to
reach equilibrium and the latency to reflect sustained load. The count is
floored at ``PROBE_NUM_PROMPTS`` (statistical minimum + the first probe,
which has no prior E2EL) and capped at ``PROBE_MAX_NUM_PROMPTS`` (an
absolute cost guard — NOT the case's real count: capping at the real
count would re-introduce the short-probe bug at rates high enough that
FACTOR×rate×E2EL exceeds it). Falls back to ``PROBE_NUM_PROMPTS`` when
E2EL is unavailable (add ``e2el`` to ``percentile_metrics`` to enable
it). The full-scale confirm + fine-bisect phases keep using the real
prompt count (the confirmation discipline is orthogonal to probe sizing —
the probe finds the saturation rate; the confirm validates the chosen
rate at the real count, so the probe is free to exceed that count when
finding saturation demands it).

Before every probe the server is given a chance to drain
(:func:`veriflow.metrics.wait_for_quiescence`): a timed-out or failed
probe can leave its requests queued server-side, and a probe that starts
while they drain inherits their queue — the confirmation loop would then
measure residue, not the server.

Tuning results are cached by :func:`tune_cache_key` (identical serve
config + workload + criteria ⇒ identical problem), so consecutive cases
with the same setup reuse the tuned rate instead of re-probing.

All knobs are plain module-level variables below — edit them here to
change the search behaviour.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from veriflow.criteria import evaluate_criteria
from veriflow.metrics import extract_metrics, wait_for_quiescence, wait_for_quiescence_many
from veriflow.runners.base import bench_arg

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Tuning knobs — edit these variables to change the search behaviour.
# --------------------------------------------------------------------------- #
# Where the search starts (requests / second).
DEFAULT_REQUEST_RATE = 8.0
# Stop when the bracket [best-passing, worst-failing] is narrower than this
# (requests / second) — the FINAL bisect resolution.
RATE_INTERVAL_THRESHOLD = 0.2
# How many prompts each probe run sends.
PROBE_NUM_PROMPTS = 64
# Adaptive probe sizing: size each "small" probe's prompt count so the
# probe sustains the load for ~PROBE_DURATION_FACTOR × the workload's
# steady-state service time (Little: in-flight ≈ rate × service_time) —
# long enough for the queue to reach steady state and the latency to
# reflect sustained load, not a 64-prompt burst that passes trivially at
# any rate on a high-capacity server. The service time is taken as the
# MINIMUM mean E2EL observed across probes (the least-queued sample) —
# NOT the most-recent E2EL, which under overload is queue-delay-inflated
# and would explode the next probe's count to PROBE_MAX_NUM_PROMPTS.
# 0 disables (fixed PROBE_NUM_PROMPTS — the pre-adaptive behavior).
# The count is floored at PROBE_NUM_PROMPTS and capped at
# PROBE_MAX_NUM_PROMPTS (an absolute cost guard, NOT the case's real count
# — capping at the real count would re-introduce the short-probe bug at
# rates high enough that FACTOR×rate×E2EL exceeds it); falls back to
# PROBE_NUM_PROMPTS when no prior E2EL is available (first probe, or `e2el`
# not in percentile_metrics).
PROBE_DURATION_FACTOR = 3.0
# Hard ceiling on a probe's prompt count — purely a cost guard so a
# runaway high-rate probe doesn't run forever. High enough that for any
# realistic service time the adaptive count reaches ~FACTOR×E2EL of
# sustained load before hitting it (a real server saturates well below
# the rates where this cap would bite). Edit up if your probes saturate
# only at very high rates with long E2ELs.
PROBE_MAX_NUM_PROMPTS = 2000
# Once the bracket gap is narrower than this, probes switch from
# PROBE_NUM_PROMPTS to the case's REAL prompt count (the final test's
# scale). A rate confirmed only at 64 prompts can still fail the real
# (e.g. 100-prompt) test — longer open-loop runs accumulate deeper queues
# — so the confirmation and final refinement happen at full scale.
FULL_SCALE_INTERVAL_THRESHOLD = 2.0
# Give up (case FAIL) if no rate down to this floor satisfies the criteria.
MIN_REQUEST_RATE = 0.05
# Hard cap on probe runs — each probe is a full bench, so a pathological
# criteria/function pair must not probe forever.
MAX_PROBES = 16

# bench args the tuner itself controls during probes; excluded from the
# cache key (and re-set for the final test) so they don't break reuse.
# num_prompts is excluded as a PROBE knob, but the final test's count still
# enters the key — via the confirmation scale in tune_cache_key (a rate
# confirmed only at probe scale must not be reused for a bigger-scale case).
_TUNED_ARG_KEYS = ("request_rate", "request-rate",
                   "num_prompts", "num-prompts",
                   "max_concurrency", "max-concurrency")


@dataclass
class TuneResult:
    """Outcome of one tuning run (or a cache hit)."""

    best_rate: Optional[float] = None    # highest rate that PASSED (None = none did)
    history: list = field(default_factory=list)  # [{rate, num_prompts, passed, ...}]
    num_probes: int = 0
    reused: bool = False                 # served from the tuning cache
    # best_rate was confirmed by a probe run at the case's REAL prompt
    # count (phases 2-3 ran); False when the real count is probe-scale
    # (nothing to confirm — the probe IS the final test's scale) or the
    # probe budget ran out before confirmation.
    confirmed_full_scale: bool = False
    error: Optional[str] = None          # set when no rate satisfies the criteria

    @property
    def ok(self) -> bool:
        return self.best_rate is not None


def final_num_prompts(case) -> int:
    """The prompt count the case's REAL test will send — the scale a
    full-scale probe must replicate (the final test runs at the tuned rate
    with this many requests).

    For prefix_repeat this delegates to ``runners/prefix_repeat.
    effective_main_count`` — the single source of truth that also fixes the
    generated main file's row count (explicit ``num_prompts`` in the merged
    bench args > the case's ``limit`` > the mirrored vllm bench default,
    ``VLLM_BENCH_DEFAULT_NUM_PROMPTS`` — prefix_repeat is the one tool whose
    final scale veriflow always knows, because it generates the corpus
    itself). Other tools mirror the vllm_bench mapping here: explicit bench
    arg > ``limit``. Returns 0 when nothing pins a count (the tool's own
    default then applies, which veriflow cannot know — full-scale
    confirmation is skipped).
    """
    if case.test_tool == "prefix_repeat":
        # Deferred import: runners/prefix_repeat imports PROBE_NUM_PROMPTS
        # from this module, so a top-level import would be circular.
        from veriflow.runners.prefix_repeat import effective_main_count
        return effective_main_count(case, case.vllm_bench_args)
    explicit = bench_arg(case.vllm_bench_args, "num_prompts")
    if explicit:
        return int(explicit)
    if case.limit:
        return int(case.limit)
    return 0


# Canonical metric name (from veriflow.metrics.METRIC_ALIASES) for the
# mean end-to-end latency a probe produces. The MINIMUM E2EL observed
# across probes is the steady-state service time used to size each small
# probe's prompt count (Little's law: in-flight ≈ rate × service_time).
# Not the most-recent E2EL — that is queue-delay-inflated under overload
# and would explode the next probe's count to PROBE_MAX_NUM_PROMPTS.
_E2EL_METRIC = "mean_e2e_latency_ms"


def _adaptive_probe_count(rate: float, min_e2el_ms) -> int:
    """Prompt count for a "small" probe that sustains ``rate`` for
    ~``PROBE_DURATION_FACTOR`` × the workload's steady-state service time.

    A fixed ``PROBE_NUM_PROMPTS`` probe passes trivially at ANY rate on a
    high-capacity server — the same N requests front-load in a shrinking
    window and the queue never sustains, so the bracket keeps doubling past
    the real saturation point. Sizing the count to ``FACTOR × rate ×
    service_time`` holds each probe open for ~``FACTOR`` × service_time
    regardless of rate, long enough for the queue to reach steady state and
    the latency to reflect sustained load. This is what lets the bracket
    actually FIND a failing rate (the upper bound ``hi``) — the full-scale
    confirm (phase 2) is a separate discipline that validates the chosen
    rate at the case's real count, so the probe is free to exceed that
    count when finding the saturation point demands it.

    ``min_e2el_ms`` is the MINIMUM mean E2EL observed across probes so far
    — the least-queued sample, i.e. the closest measurement to the workload's
    true no-queue service time (the service time is a property of the
    input/output lengths, roughly constant across rates). Using the
    most-recent E2EL instead is a trap: under overload a FAILING probe's
    E2EL is dominated by queue delay (latency explodes under saturation),
    and feeding that forward would make the next (downward-bisect) probe's
    count explode to ``PROBE_MAX_NUM_PROMPTS`` for no reason — the queue
    delay is a symptom of the rate being too high, not a property of the
    workload. Anchoring to the min keeps probe duration ~FACTOR ×
    service_time regardless of where the bracket is, so the queue builds
    naturally inside the probe when rate exceeds capacity (and E2EL rises
    and FAILs the criterion) rather than being baked into the probe size.

    Floored at ``PROBE_NUM_PROMPTS`` (statistical minimum; also the
    first-probe fallback when no prior E2EL exists). Capped at
    ``PROBE_MAX_NUM_PROMPTS`` (an absolute cost guard — NOT the case's
    real count: capping at the real count would re-introduce the
    short-probe bug at rates high enough that ``FACTOR × rate × E2EL``
    exceeds it). Returns ``PROBE_NUM_PROMPTS`` when adaptive sizing is
    disabled (``FACTOR == 0``) or no prior E2EL is available.
    """
    if not PROBE_DURATION_FACTOR:
        return PROBE_NUM_PROMPTS
    if min_e2el_ms is None or min_e2el_ms <= 0:
        return PROBE_NUM_PROMPTS
    n = PROBE_DURATION_FACTOR * rate * (float(min_e2el_ms) / 1000.0)
    n = max(n, float(PROBE_NUM_PROMPTS))
    n = min(n, float(PROBE_MAX_NUM_PROMPTS))
    return int(round(n))


def tune_cache_key(case, serve_key: tuple) -> tuple:
    """Identity of a tuning problem, for result reuse.

    Two cases share a tuned rate only when the SERVER is the same (the
    ``serve_key`` — the exact ``vllm serve`` command, or the external
    server's URL), the WORKLOAD is the same (the tool — a prefix_repeat
    case probes over its generated prefix corpus — plus the dataset, the
    case-level ``prefix:`` overrides that reshape that corpus (a 21k-input
    case and a 128k case referencing the SAME dataset entry are different
    problems), and the bench args that shape the load: input/output
    lengths, ignore_eos, ...; the knobs the tuner overrides are excluded),
    the CRITERIA are the same, and the CONFIRMATION SCALE is the same —
    the final test's prompt count bucketed to at least probe scale. Skipping
    the workload would reuse a rate tuned at 512/128 for a 4k/1k case;
    skipping the scale would reuse a rate confirmed only at probe scale
    (64 prompts) for a case whose real test runs orders of magnitude longer
    — a longer open-loop run accumulates a deeper queue and the rate may
    not hold.
    """
    workload = tuple(sorted(
        (str(k).lstrip("-").replace("-", "_"), str(v))
        for k, v in (case.vllm_bench_args or {}).items()
        if str(k).lstrip("-").replace("-", "_") not in
        {kk.lstrip("-").replace("-", "_") for kk in _TUNED_ARG_KEYS}
    ))
    prefix_overrides = tuple(sorted(
        (str(k), str(v))
        for k, v in (getattr(case, "prefix", None) or {}).items()))
    criteria = tuple(
        (c.metric, c.op, float(c.value)) for c in case.criteria)
    # The scale the tuning result is confirmed at: counts at or below probe
    # scale all bucket to probe scale (reuse between them is safe in both
    # directions — a probe-scale run has already seen the load); anything
    # bigger keys on its own value, so a big-scale case can never reuse a
    # rate confirmed only at probe scale. When the probe budget (MAX_PROBES)
    # runs out before confirmation the result is still keyed at this scale —
    # acceptable (an under-confirmed rate is at least workload-identical),
    # and loudly reported as such by tune().
    confirm_scale = max(final_num_prompts(case), PROBE_NUM_PROMPTS)
    return ("rate-tune", serve_key, case.test_tool, case.dataset,
            prefix_overrides, workload, criteria, confirm_scale)


class RequestRateTuner:
    """Search the maximum request rate that satisfies all criteria, with
    the final refinement and confirmation at the case's real prompt
    count (the scale the final test itself runs at)."""

    def __init__(self, runner, metrics_endpoints=None):
        """``runner``: a ``VLLMBenchRunner`` bound to the target server.

        ``metrics_endpoints``: optional ``[(host, port), ...]`` of prefiller
        engine ``/metrics`` endpoints for a PD-disaggregation external server
        — when set, the between-probe quiesce polls each prefiller engine
        (the bench target is a proxy with no vLLM gauges). None/empty →
        quiesce the single ``base_url`` (the pre-PD behavior)."""
        self.runner = runner
        # Quiesce before each probe when the runner knows the server URL (a
        # real VLLMBenchRunner does; test fakes without the attribute skip).
        self.base_url = getattr(runner, "base_url", None)
        self.metrics_endpoints = metrics_endpoints or []

    # ------------------------------------------------------------------ #
    def tune(self, case, model_config, dataset_config, spec_method,
             output_dir: str) -> TuneResult:
        result = TuneResult()
        probe_idx = 0
        final_count = final_num_prompts(case)
        # Full-scale confirmation only pays off when the real test sends MORE
        # prompts than a probe: a longer open-loop run accumulates a deeper
        # queue, so it is the harder test. At <= PROBE_NUM_PROMPTS the probe
        # already covers the final test's scale.
        full_scale = final_count > PROBE_NUM_PROMPTS
        # Adaptive probe sizing anchor: the SMALLEST mean E2EL seen across
        # probes so far — the least-queued measurement, i.e. the closest
        # sample to the workload's true no-queue service time. Little's law
        # needs the SERVICE time (rate × service_time = steady-state
        # in-flight), NOT a queue-delay-inflated latency. Using the most-recent
        # E2EL instead would let an overloaded FAILING probe's exploded E2EL
        # (queue delay dominates under saturation) inflate the next probe's
        # count and explode it to PROBE_MAX_NUM_PROMPTS for no reason — the
        # queue delay is a symptom of the rate being too high, not a property
        # of the workload. Anchoring to the min keeps each probe ~FACTOR ×
        # service_time long regardless of where the bracket is. None until
        # the first probe runs (the first probe uses PROBE_NUM_PROMPTS).
        min_e2el_ms: Optional[float] = None

        def probe(rate: float, num_prompts: int) -> bool:
            nonlocal probe_idx, min_e2el_ms
            probe_idx += 1
            passed, summary = self._probe_once(
                rate, num_prompts, probe_idx, case, model_config,
                dataset_config, spec_method, output_dir)
            result.history.append({"rate": round(rate, 6),
                                   "num_prompts": num_prompts, **summary})
            result.num_probes = probe_idx
            # Track the minimum E2EL across probes — the next small probe
            # is sized off this steady-state service time, not off this
            # probe's (possibly queue-inflated) latency.
            e2el = summary.get(_E2EL_METRIC)
            if e2el is not None and e2el > 0:
                e2el = float(e2el)
                min_e2el_ms = e2el if min_e2el_ms is None else min(min_e2el_ms, e2el)
            return passed

        def small_probe(rate: float) -> bool:
            """A "small" (probe-scale) run: prompt count sized adaptively
            so the probe sustains `rate` for ~PROBE_DURATION_FACTOR × the
            workload's steady-state service time (the minimum E2EL observed
            so far — NOT the most-recent E2EL, which under overload is
            queue-delay-inflated and would explode the next probe's count).
            Floored at PROBE_NUM_PROMPTS, capped at PROBE_MAX_NUM_PROMPTS.
            The full-scale confirm + fine-bisect phases call `probe`
            directly at final_count instead."""
            n = _adaptive_probe_count(rate, min_e2el_ms)
            return probe(rate, n)

        logger.info("[rate-tune] '%s': start=%s/s, probe prompts=%s (floor; "
                    "adaptive ×%s E2EL, cap=%s), full-scale prompts=%s "
                    "(switch at interval <%s), stop interval <%s, floor=%s/s, "
                    "max probes=%d",
                    case.name, DEFAULT_REQUEST_RATE, PROBE_NUM_PROMPTS,
                    PROBE_DURATION_FACTOR, PROBE_MAX_NUM_PROMPTS,
                    final_count if full_scale else "n/a",
                    FULL_SCALE_INTERVAL_THRESHOLD, RATE_INTERVAL_THRESHOLD,
                    MIN_REQUEST_RATE, MAX_PROBES)

        # ---- Phase 1: bracket — find a passing rate and a failing rate ----
        # (small probes: cheap, and the coarse bracket region is not
        # sensitive to the probe-vs-final scale difference)
        rate = DEFAULT_REQUEST_RATE
        lo: Optional[float] = None   # highest rate CONFIRMED to pass
        hi: Optional[float] = None   # lowest rate CONFIRMED to fail
        if small_probe(rate):
            lo = rate
        else:
            hi = rate
        # Passing so far → double until something fails (upper bound).
        while lo is not None and hi is None and probe_idx < MAX_PROBES:
            rate *= 2
            if small_probe(rate):
                lo = rate
            else:
                hi = rate
        # Failing so far → halve toward the floor until something passes.
        while hi is not None and lo is None and probe_idx < MAX_PROBES:
            if rate / 2 < MIN_REQUEST_RATE:
                break
            rate /= 2
            if small_probe(rate):
                lo = rate
            else:
                hi = rate

        if lo is None:
            result.error = (
                f"request-rate tuning found NO rate >= {MIN_REQUEST_RATE}/s "
                f"that satisfies all criteria ({probe_idx} probes, lowest "
                f"tested {rate:g}/s) — see rate_tune/probe_* logs")
            logger.warning("[rate-tune] '%s': %s", case.name, result.error)
            return result

        # ---- Phase 1b: coarse bisect with small probes while the bracket
        # is still wide — the remaining uncertainty shrinks to the
        # FULL_SCALE_INTERVAL_THRESHOLD gap before real-scale probes (which
        # cost as much as the final test itself) take over.
        while hi is not None and hi - lo >= FULL_SCALE_INTERVAL_THRESHOLD \
                and probe_idx < MAX_PROBES:
            mid = (lo + hi) / 2
            if small_probe(mid):
                lo = mid
            else:
                hi = mid

        # ---- Phase 2: full-scale confirm (+ backfill on failure) --------
        # Re-probe the current best rate with the case's REAL prompt count.
        # A pass confirms lo at the final test's scale. A FAIL is fed back
        # into the bracket (hi = lo) and the search continues downward at
        # full scale until a full-scale passing rate exists — otherwise the
        # final test (same count, same rate) would fail exactly like the
        # probe just did.
        full_confirmed = False
        if full_scale and probe_idx < MAX_PROBES:
            logger.info("[rate-tune] '%s': bracket [%s, %s] narrowed below "
                        "%s — switching probes to the real prompt count %d",
                        case.name, f"{lo:g}",
                        f"{hi:g}" if hi is not None else "∞",
                        FULL_SCALE_INTERVAL_THRESHOLD, final_count)
            if probe(lo, final_count):
                full_confirmed = True
            else:
                hi = lo                    # backfill: the failure bounds us
                lo = None
                r = hi
                while lo is None and probe_idx < MAX_PROBES \
                        and r / 2 >= MIN_REQUEST_RATE:
                    r /= 2
                    if probe(r, final_count):
                        lo = r
                        full_confirmed = True
                    else:
                        hi = r
                if lo is None:
                    result.error = (
                        f"request-rate tuning found NO rate >= "
                        f"{MIN_REQUEST_RATE}/s that satisfies all criteria "
                        f"at the real prompt count ({final_count}) — "
                        f"({probe_idx} probes) — see rate_tune/probe_* logs")
                    logger.warning("[rate-tune] '%s': %s", case.name,
                                   result.error)
                    return result

        # ---- Phase 3: fine bisect to the final threshold ------------------
        # (at the real prompt count when full-scale confirmation is active —
        # best_rate must be a rate that PASSED at the final test's scale;
        # else probe-scale, adaptively sized so the probe sustains the load)
        while hi is not None and hi - lo >= RATE_INTERVAL_THRESHOLD \
                and probe_idx < MAX_PROBES:
            mid = (lo + hi) / 2
            if full_confirmed:
                ok = probe(mid, final_count)
            else:
                ok = small_probe(mid)
            if ok:
                lo = mid
            else:
                hi = mid

        result.best_rate = lo
        result.confirmed_full_scale = full_confirmed
        if full_scale and not full_confirmed:
            logger.warning("[rate-tune] '%s': probe budget (%d) ran out "
                           "before full-scale confirmation — best rate "
                           "%s/s passed only at probe scale (%d prompts)",
                           case.name, MAX_PROBES, f"{lo:g}",
                           PROBE_NUM_PROMPTS)
        bracket = f"[{lo:g}, {hi:g}]" if hi is not None else f">= {lo:g}"
        logger.info("[rate-tune] '%s': best rate = %s/s "
                    "(%d probes, final bracket %s%s)",
                    case.name, lo, probe_idx, bracket,
                    ", confirmed at full scale" if full_confirmed else "")
        return result

    # ------------------------------------------------------------------ #
    def _probe_once(self, rate: float, num_prompts: int, idx: int, case,
                    model_config, dataset_config, spec_method,
                    output_dir: str):
        """One probe: run vllm bench at ``rate`` sending ``num_prompts``
        prompts, then evaluate the case's criteria against its metrics.

        Returns ``(passed, summary_dict)``. A tool error/timeout counts as
        a FAIL at this rate (the server can't sustain it).
        """
        probe_args = dict(case.vllm_bench_args or {})
        probe_args["request_rate"] = rate
        probe_args["num_prompts"] = num_prompts
        for k in list(probe_args):        # open loop: drop any concurrency cap
            if k.lstrip("-").replace("-", "_") == "max_concurrency":
                probe_args.pop(k)
        probe_case = dataclasses.replace(
            case, limit=None, vllm_bench_args=probe_args)

        probe_dir = os.path.join(output_dir, f"probe_{idx:03d}")
        logger.info("[rate-tune] '%s' probe %d: rate=%s/s, prompts=%s%s",
                    case.name, idx, rate, num_prompts,
                    "" if num_prompts == PROBE_NUM_PROMPTS
                    else " (real-count confirmation)")
        # Drain the previous run's residue first: a timed-out or failed
        # probe can leave its requests queued server-side, and a probe that
        # starts while they churn measures the residue, not the server.
        # Online services (external base_url) expose no /metrics — skip,
        # the poll would just stall to its timeout. A PD external server
        # (prefiller endpoints set) drains across all prefiller engines —
        # the bench target is a proxy with no vLLM gauges.
        if self.metrics_endpoints:
            wait_for_quiescence_many(self.metrics_endpoints)
        elif self.base_url and not getattr(self.runner, "api_base_url", None):
            wait_for_quiescence(self.base_url)
        started = time.time()
        res = self.runner.run(probe_case, model_config, dataset_config,
                              spec_method, probe_dir)
        duration = round(time.time() - started, 1)

        ms = extract_metrics(res.raw)
        verdict = evaluate_criteria(case.criteria, ms, res.error)
        summary: dict = {"passed": verdict.passed, "duration_s": duration}
        for k in ("completed", "output_throughput", "mean_ttft_ms",
                  "mean_tpot_ms", "mean_e2e_latency_ms"):
            v = ms.get(k)
            if v is not None:
                summary[k] = round(v, 2)
        # Surface once whether adaptive sizing is starved of E2EL — without
        # mean_e2e_latency_ms the next probe falls back to PROBE_NUM_PROMPTS,
        # reintroducing the "passes at any rate" failure the adaptive sizing
        # exists to fix. Adding `e2el` to percentile_metrics produces it.
        if (PROBE_DURATION_FACTOR
                and ms.get("mean_e2e_latency_ms") is None
                and not getattr(self, "_warned_no_e2el", False)):
            self._warned_no_e2el = True
            logger.info(
                "[rate-tune] '%s': probe produced no mean_e2e_latency_ms — "
                "adaptive probe sizing falls back to PROBE_NUM_PROMPTS=%d. "
                "Add `e2el` to vllm_bench_args.percentile_metrics to enable "
                "rate-aware probe sizing.", case.name, PROBE_NUM_PROMPTS)
        if res.error:
            summary["error"] = res.error.splitlines()[0][:200]
        level = logging.INFO if verdict.passed else logging.WARNING
        logger.log(level, "[rate-tune] '%s' probe %d @ %s/s (%d prompts) "
                   "-> %s (%.1fs%s)",
                   case.name, idx, rate, num_prompts,
                   "PASS" if verdict.passed else "FAIL", duration,
                   f", error: {summary.get('error', '')}" if res.error else "")
        return verdict.passed, summary
