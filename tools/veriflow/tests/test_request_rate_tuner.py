"""Unit tests for :mod:`veriflow.request_rate_tuner` — request-rate tuning.

Covers ``tune_cache_key``'s reuse identity (the knobs the tuner controls
must NOT break reuse; everything else must), ``TuneResult.ok``, and the
three-phase search itself — driven by fake bench runners so no real
server is needed. ``FakeBenchRunner`` models a server that saturates at
4 req/s regardless of prompt count; ``ScaleSensitiveBenchRunner`` models
the real-world scale bug: the server sustains higher rates at probe
scale (64 prompts) than at the case's real prompt count (a longer
open-loop run accumulates a deeper queue), so a rate confirmed only at
probe scale can still fail the final test.
"""
from __future__ import annotations

import logging

import pytest

from veriflow.config import (Criterion, ModelConfig, SpecMethod,
                             TestCase as VFTestCase)
from veriflow.request_rate_tuner import (DEFAULT_REQUEST_RATE,
                                         FULL_SCALE_INTERVAL_THRESHOLD,
                                         PROBE_DURATION_FACTOR,
                                         PROBE_MAX_NUM_PROMPTS,
                                         PROBE_NUM_PROMPTS,
                                         RATE_INTERVAL_THRESHOLD,
                                         RequestRateTuner, TuneResult,
                                         final_num_prompts, tune_cache_key)
from veriflow.runners.base import CaseResult

SATURATES_AT = 4.0


class FakeBenchRunner:
    """Stands in for VLLMBenchRunner: every probe run immediately returns
    metrics that pass the case's criteria iff rate <= saturates_at."""

    def __init__(self, saturates_at=SATURATES_AT, error=None):
        self.saturates_at = saturates_at
        self.hard_error = error
        self.calls = []          # the probe_case each run() received

    def run(self, case, model_config, dataset_config, spec_method,
            output_dir):
        self.calls.append(case)
        if self.hard_error:
            return CaseResult(case_name=case.name, tool="vllm_bench",
                              error=self.hard_error)
        rate = case.vllm_bench_args["request_rate"]
        throughput = 100.0 if rate <= self.saturates_at else 0.0
        return CaseResult(case_name=case.name, tool="vllm_bench",
                          raw={"output_throughput": throughput,
                               "completed": 64})


def _case(**kw) -> VFTestCase:
    defaults = dict(name="c", model="m", test_tool="vllm_bench",
                    criteria=[Criterion("output_throughput", ">=", 40)])
    defaults.update(kw)
    return VFTestCase(**defaults)


def _tune(fake, case=None):
    tuner = RequestRateTuner(fake)
    return tuner.tune(case or _case(), ModelConfig(name="m", path="/p"),
                      None, SpecMethod(name="baseline", method="none"),
                      "/tmp/rate-tune")


# --------------------------------------------------------------------------- #
# TuneResult
# --------------------------------------------------------------------------- #
def test_tune_result_ok():
    assert TuneResult().ok is False
    assert TuneResult(best_rate=3.0).ok is True


# --------------------------------------------------------------------------- #
# tune_cache_key
# --------------------------------------------------------------------------- #
def test_cache_key_excludes_tuner_controlled_knobs():
    """request_rate / num_prompts / max_concurrency (the knobs the tuner
    sets itself, in either spelling) must not change the identity."""
    serve = ("vllm", "serve", "/p")
    base = _case(dataset="ds", vllm_bench_args={"input_len": 512})
    same = _case(dataset="ds", vllm_bench_args={
        "input_len": 512, "request_rate": 5, "num-prompts": 64,
        "max-concurrency": 1})
    assert tune_cache_key(base, serve) == tune_cache_key(same, serve)


def test_cache_key_includes_workload_and_criteria_and_server():
    serve = ("vllm", "serve", "/p")
    base = _case(dataset="ds", vllm_bench_args={"input_len": 512})
    other_workload = _case(dataset="ds",
                           vllm_bench_args={"input_len": 4096})
    other_dataset = _case(dataset="other",
                          vllm_bench_args={"input_len": 512})
    other_criteria = _case(dataset="ds", vllm_bench_args={"input_len": 512},
                           criteria=[Criterion("mean_ttft_ms", "<=", 100)])
    other_server = _case(dataset="ds", vllm_bench_args={"input_len": 512})
    key = tune_cache_key(base, serve)
    assert key != tune_cache_key(other_workload, serve)
    assert key != tune_cache_key(other_dataset, serve)
    assert key != tune_cache_key(other_criteria, serve)
    assert key != tune_cache_key(other_server, ("vllm", "serve", "/q"))


def test_cache_key_value_stringification():
    """512 (int) and "512" (str) are the same workload."""
    serve = ("vllm",)
    a = tune_cache_key(_case(vllm_bench_args={"input_len": 512}), serve)
    b = tune_cache_key(_case(vllm_bench_args={"input_len": "512"}), serve)
    assert a == b


def test_cache_key_includes_prefix_overrides():
    """Case-level `prefix:` overrides reshape the probe corpus: two cases
    referencing the SAME dataset entry but overriding different lengths
    (e.g. a 21k and a 128k case on one shared dataset) are different tuning
    problems and must NOT reuse each other's rate. Identical overrides (or
    none) reuse as before."""
    serve = ("vllm", "serve", "/p")

    def pfx(overrides):
        return _case(dataset="ds", test_tool="prefix_repeat",
                     vllm_bench_args={"input_len": 512}, prefix=overrides)

    a = pfx({"prefix_input_len": 21500})
    assert tune_cache_key(a, serve) == tune_cache_key(
        pfx({"prefix_input_len": 21500}), serve)
    assert tune_cache_key(a, serve) != tune_cache_key(
        pfx({"prefix_input_len": 131000}), serve)
    # no overrides: identity unchanged (non-prefix cases reuse as before)
    assert tune_cache_key(pfx(None), serve) == tune_cache_key(
        pfx(None), serve)


# --------------------------------------------------------------------------- #
# the search itself (fake runner)
# --------------------------------------------------------------------------- #
def test_tune_finds_max_passing_rate():
    fake = FakeBenchRunner()
    result = _tune(fake)
    assert result.ok
    assert result.error is None
    # the best rate is the highest CONFIRMED-passing probe: exactly 4.0
    assert result.best_rate == pytest.approx(SATURATES_AT)
    # every probe ran open-loop with the probe prompt count
    for call in fake.calls:
        assert call.vllm_bench_args["num_prompts"] == PROBE_NUM_PROMPTS
        assert call.limit is None
        assert "max_concurrency" not in call.vllm_bench_args
    # the search terminated inside the bisection threshold
    passing = [h["rate"] for h in result.history if h["passed"]]
    failing = [h["rate"] for h in result.history if not h["passed"]]
    assert max(passing) == pytest.approx(SATURATES_AT)
    assert min(failing) - max(passing) < RATE_INTERVAL_THRESHOLD * 4
    assert result.num_probes == len(result.history)


def test_tune_probe_history_records_metrics():
    result = _tune(FakeBenchRunner())
    first = result.history[0]
    assert first["rate"] == DEFAULT_REQUEST_RATE   # search starts here
    assert first["passed"] is False    # 8/s is above the 4/s saturation
    assert "output_throughput" in first


def test_tune_start_rate_can_be_tuned_down():
    """A server that can't even sustain the default start rate: the search
    halves until something passes, then bisects back up."""
    fake = FakeBenchRunner(saturates_at=1.0)
    result = _tune(fake)
    assert result.ok
    assert result.best_rate == pytest.approx(1.0)
    rates = [h["rate"] for h in result.history]
    assert DEFAULT_REQUEST_RATE in rates           # probed first
    assert any(r < DEFAULT_REQUEST_RATE for r in rates)  # then halved


def test_tune_no_passing_rate_fails():
    """Nothing passes down to the floor: the case fails with an error."""
    result = _tune(FakeBenchRunner(saturates_at=0.0))
    assert result.ok is False
    assert result.best_rate is None
    assert "NO rate" in result.error


def test_tune_no_rate_logs_warning_not_error(caplog):
    """An exhausted search ('found NO rate ...') is a normal verdict
    outcome — WARNING, never ERROR. ERROR stays reserved for root-cause
    failures logged where they happen (runners/nodes/orchestrator); the
    failing probes' criteria echoes are WARNING too."""
    with caplog.at_level(logging.DEBUG, logger="veriflow.request_rate_tuner"):
        result = _tune(FakeBenchRunner(saturates_at=0.0))
    assert result.ok is False
    recs = [r for r in caplog.records if "NO rate" in r.getMessage()]
    assert recs and all(r.levelno == logging.WARNING for r in recs)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)


class OverloadE2ELRunner:
    """Models the overload-inflation bug the min-E2EL anchor fixes.

    A high-capacity server (saturates well above the default start rate):
    PASSING probes report a small steady-state E2EL (the no-queue service
    time), but FAILING (overloaded) probes report an EXPLODED E2EL — queue
    delay dominates under saturation. If the next probe were sized off the
    most-recent E2EL (the old behavior), a failing probe's exploded E2EL
    would inflate the next (downward-bisect) probe's prompt count to
    PROBE_MAX_NUM_PROMPTS. Anchoring to the MINIMUM E2EL instead keeps the
    count growing smoothly with rate, so the queue builds naturally inside
    the probe rather than being baked into its size.
    """

    PASS_E2EL_MS = 500.0     # steady-state service time (no queue)
    FAIL_E2EL_MS = 30000.0   # queue-delay-inflated under overload

    def __init__(self, saturates_at=200.0):
        self.saturates_at = saturates_at
        self.calls = []

    def run(self, case, model_config, dataset_config, spec_method,
            output_dir):
        self.calls.append(case)
        rate = case.vllm_bench_args["request_rate"]
        passed = rate <= self.saturates_at
        e2el = self.PASS_E2EL_MS if passed else self.FAIL_E2EL_MS
        throughput = 100.0 if passed else 0.0
        return CaseResult(case_name=case.name, tool="vllm_bench",
                          raw={"output_throughput": throughput,
                               "completed": 64,
                               "mean_e2el_ms": e2el})


def test_adaptive_probe_count_anchors_to_min_e2el_not_most_recent():
    """The failing probes' exploded (queue-inflated) E2EL must NOT size the
    next probe — else num_prompts jumps to PROBE_MAX_NUM_PROMPTS. With the
    min anchor, every probe's count is ``FACTOR × rate × min_service_time``
    (floored at PROBE_NUM_PROMPTS, capped at PROBE_MAX_NUM_PROMPTS), so it
    grows smoothly with rate and never hits the cap for this workload."""
    if not PROBE_DURATION_FACTOR:
        pytest.skip("adaptive probe sizing disabled")
    fake = OverloadE2ELRunner(saturates_at=200.0)
    result = _tune(fake)
    assert result.ok
    # No probe ever hit the runaway cap — the whole point of the min anchor.
    assert all(h["num_prompts"] < PROBE_MAX_NUM_PROMPTS
               for h in result.history)
    # Every probe after the first (which has no prior E2EL → floor) is sized
    # off the PASS_E2EL service time, NOT the most-recent (possibly exploded)
    # E2EL. Re-derive the expected count and confirm it tracks rate.
    svc = OverloadE2ELRunner.PASS_E2EL_MS
    for h in result.history:
        if h["rate"] == DEFAULT_REQUEST_RATE and h["num_prompts"] == PROBE_NUM_PROMPTS:
            continue   # first probe: no prior E2EL, floor fallback
        expected = PROBE_DURATION_FACTOR * h["rate"] * (svc / 1000.0)
        expected = int(round(max(expected, float(PROBE_NUM_PROMPTS))))
        assert h["num_prompts"] == expected, (
            f"probe rate={h['rate']} count={h['num_prompts']} != min-anchored "
            f"expected {expected}")



def test_tune_tool_error_counts_as_fail():
    """A probe whose bench run errors out is a FAIL at that rate."""
    fake = FakeBenchRunner()
    fake.hard_error = "server exploded"
    result = _tune(fake)
    assert result.ok is False
    assert all(h["passed"] is False for h in result.history)
    assert any("error" in h for h in result.history)


class OverloadBenchRunner:
    """Models the overload failure mode: above ``saturates_at`` every
    request fails and the bench run itself SUCCEEDS but reports 0 for
    every metric (vllm bench computes ``np.mean([] or 0) == 0.0``) — the
    all-zero guard in ``evaluate_criteria`` must judge such probes FAIL,
    or ``<=`` criteria pass vacuously and the tuner doubles away."""

    def __init__(self, saturates_at=SATURATES_AT):
        self.saturates_at = saturates_at
        self.calls = []

    def run(self, case, model_config, dataset_config, spec_method,
            output_dir):
        self.calls.append(case)
        rate = case.vllm_bench_args["request_rate"]
        if rate <= self.saturates_at:
            raw = {"mean_ttft_ms": 500.0, "mean_tpot_ms": 20.0,
                   "completed": 64}
        else:
            raw = {"mean_ttft_ms": 0.0, "mean_tpot_ms": 0.0,
                   "completed": 0}
        return CaseResult(case_name=case.name, tool="vllm_bench", raw=raw)


def test_tune_all_zero_probe_metrics_fail():
    """Regression (real-world bug): overload -> all metrics 0 -> latency
    `<=` criteria passed vacuously -> the tuner kept doubling the rate.
    All-zero probe metrics now count as a FAIL, so the bracket stays
    honest and the search converges on the real saturation point."""
    fake = OverloadBenchRunner()
    case = _case(criteria=[Criterion("mean_ttft_ms", "<=", 10000),
                           Criterion("mean_tpot_ms", "<=", 50)])
    result = _tune(fake, case)
    assert result.ok
    assert result.best_rate == pytest.approx(SATURATES_AT)
    # every all-zero probe was judged FAIL despite the `<=` criteria
    zero_probes = [h for h in result.history if h.get("completed") == 0]
    assert zero_probes
    assert all(h["passed"] is False for h in zero_probes)
    # and the healthy probes at/below saturation passed on real values
    assert any(h["passed"] and h.get("completed") == 64
               for h in result.history)


# --------------------------------------------------------------------------- #
# three-phase search: full-scale confirmation at the real prompt count
# --------------------------------------------------------------------------- #
class ScaleSensitiveBenchRunner:
    """Models the scale bug the three-phase search fixes: the server
    sustains ``probe_limit`` at probe scale (<= PROBE_NUM_PROMPTS prompts)
    but only ``real_limit`` at the case's real prompt count — a longer
    open-loop run accumulates a deeper queue. A rate found only by small
    probes (probe_limit > real_limit) FAILS the final test; the tuner must
    confirm and refine at the real count."""

    def __init__(self, probe_limit=4.0, real_limit=2.0):
        self.probe_limit = probe_limit
        self.real_limit = real_limit
        self.calls = []

    def run(self, case, model_config, dataset_config, spec_method,
            output_dir):
        self.calls.append(case)
        rate = case.vllm_bench_args["request_rate"]
        n = int(case.vllm_bench_args["num_prompts"])
        limit = self.probe_limit if n <= PROBE_NUM_PROMPTS else self.real_limit
        ttft = 500.0 if rate <= limit else 20000.0
        return CaseResult(case_name=case.name, tool="vllm_bench",
                          raw={"mean_ttft_ms": ttft, "mean_tpot_ms": 20.0,
                               "completed": n})


REAL_COUNT = 100


def _real_count_case() -> VFTestCase:
    """A case whose final test sends 100 prompts (an explicit num_prompts
    in the merged bench args, like the project's ``vllm_bench:`` block)."""
    return _case(vllm_bench_args={"num_prompts": REAL_COUNT},
                 criteria=[Criterion("mean_ttft_ms", "<=", 10000),
                           Criterion("mean_tpot_ms", "<=", 50)])


def test_tune_confirms_at_real_prompt_count():
    """The user's exact scenario: 64-prompt probes crown a rate the
    100-prompt final test then fails. The full-scale confirm FAILS there,
    the failure backfills into the bracket, and the search continues at
    full scale — the final best rate PASSED at the real prompt count."""
    fake = ScaleSensitiveBenchRunner(probe_limit=4.0, real_limit=2.0)
    result = _tune(fake, _real_count_case())
    assert result.ok
    assert result.best_rate == pytest.approx(fake.real_limit)
    assert result.confirmed_full_scale is True
    # small probes really did pass at rates the real count can't sustain
    # (the scale lie the old two-phase search fell for)
    probe_scale = [h for h in result.history
                   if h["num_prompts"] == PROBE_NUM_PROMPTS]
    assert any(h["passed"] and h["rate"] > fake.real_limit
               for h in probe_scale)
    # every full-scale probe that passed is at/below the real limit, and
    # the best rate itself was confirmed by a passing full-scale probe
    full_scale = [h for h in result.history
                  if h["num_prompts"] == REAL_COUNT]
    assert full_scale
    assert all(h["passed"] == (h["rate"] <= fake.real_limit)
               for h in full_scale)
    assert any(h["passed"] and h["rate"] == pytest.approx(result.best_rate)
               for h in full_scale)
    # the search stayed honest at probe scale too
    assert all(h["passed"] == (h["rate"] <= fake.probe_limit)
               for h in probe_scale)


def test_tune_full_scale_confirm_pass_then_bisect_up():
    """When the real count is EASIER than probe scale, the confirm passes
    and the full-scale bisect may push the best rate above the probe-scale
    bracket — the search follows the real measurement, not the probe one."""
    fake = ScaleSensitiveBenchRunner(probe_limit=4.0, real_limit=5.0)
    result = _tune(fake, _real_count_case())
    assert result.ok
    assert result.confirmed_full_scale is True
    # the full-scale bisect pushed the best above the probe-scale bracket,
    # within the final resolution threshold of the true full-scale limit
    assert result.best_rate > fake.probe_limit
    assert result.best_rate <= fake.real_limit
    assert fake.real_limit - result.best_rate < RATE_INTERVAL_THRESHOLD


def test_tune_full_scale_never_passes_fails():
    """Nothing satisfies the criteria at the real prompt count down to the
    floor: the case fails with an error that names the real count (the
    probe-scale passes were a lie the final test would have exposed)."""
    fake = ScaleSensitiveBenchRunner(probe_limit=4.0, real_limit=0.0)
    result = _tune(fake, _real_count_case())
    assert result.ok is False
    assert result.best_rate is None
    assert str(REAL_COUNT) in result.error
    full_scale = [h for h in result.history
                  if h["num_prompts"] == REAL_COUNT]
    assert full_scale
    assert all(h["passed"] is False for h in full_scale)


def test_tune_probe_scale_case_unchanged():
    """Real count <= PROBE_NUM_PROMPTS: the probe is already the harder
    test, no full-scale phase runs — the classic two-phase search (all
    probes at PROBE_NUM_PROMPTS), so small-count cases behave as before."""
    fake = ScaleSensitiveBenchRunner(probe_limit=4.0, real_limit=99.0)
    case = _case(vllm_bench_args={"num_prompts": 10},
                 criteria=[Criterion("mean_ttft_ms", "<=", 10000)])
    result = _tune(fake, case)
    assert result.ok
    assert result.best_rate == pytest.approx(fake.probe_limit)
    assert result.confirmed_full_scale is False
    assert {h["num_prompts"] for h in result.history} == {PROBE_NUM_PROMPTS}
    for call in fake.calls:
        assert call.vllm_bench_args["num_prompts"] == PROBE_NUM_PROMPTS


def test_full_scale_switch_happens_below_interval_threshold():
    """Small probes stop refining once the bracket gap is below
    FULL_SCALE_INTERVAL_THRESHOLD — everything after that is full-scale
    (refining at probe scale below the switch would be wasted budget:
    those rates still have to be re-confirmed at the real count anyway)."""
    fake = ScaleSensitiveBenchRunner(probe_limit=4.0, real_limit=4.0)
    result = _tune(fake, _real_count_case())
    assert result.ok
    small = [h for h in result.history
             if h["num_prompts"] == PROBE_NUM_PROMPTS]
    full = [h for h in result.history if h["num_prompts"] == REAL_COUNT]
    assert small and full
    lo_s = max(h["rate"] for h in small if h["passed"])
    hi_s = min(h["rate"] for h in small if not h["passed"])
    # the small-probe bracket was left COARSE: narrower than the switch
    # threshold, but NOT refined down to the final resolution threshold
    assert hi_s - lo_s < FULL_SCALE_INTERVAL_THRESHOLD
    assert hi_s - lo_s >= RATE_INTERVAL_THRESHOLD


def test_final_num_prompts_mapping():
    """The real-count mapping: explicit bench arg (either spelling) > the
    case's ``limit`` (the CLI ``--limit`` fallback) > 0 (unknown → no
    full-scale). The prefix_repeat branch DELEGATES to
    runners/prefix_repeat.effective_main_count (single source of truth —
    also calls it via a deferred import, so a module cycle regression
    fails right here); the delegation keeps the same chain, with the
    MIRRORED vllm bench default as the floor — prefix_repeat is the one
    tool whose final scale veriflow always knows (it generates the corpus
    itself), so an unpinned case confirms at that default scale."""
    from veriflow.runners.prefix_repeat import VLLM_BENCH_DEFAULT_NUM_PROMPTS
    explicit = _case(vllm_bench_args={"num_prompts": 100})
    assert final_num_prompts(explicit) == 100
    dashed = _case(vllm_bench_args={"num-prompts": "80"})
    assert final_num_prompts(dashed) == 80
    assert final_num_prompts(_case(limit=8)) == 8
    assert final_num_prompts(_case()) == 0
    # delegated prefix path: explicit args / limit still win; unpinned
    # falls to the mirrored vllm bench default (NOT 0 — the scale is known)
    assert final_num_prompts(_case(test_tool="prefix_repeat")) == \
        VLLM_BENCH_DEFAULT_NUM_PROMPTS == 1000
    assert final_num_prompts(_case(
        test_tool="prefix_repeat",
        vllm_bench_args={"num_prompts": 100})) == 100
    assert final_num_prompts(_case(
        test_tool="prefix_repeat",
        vllm_bench_args={"num-prompts": "80"})) == 80
    assert final_num_prompts(_case(
        test_tool="prefix_repeat", limit=40)) == 40


def test_tune_prefix_unpinned_confirms_at_default_scale():
    """A prefix_repeat case with NOTHING pinning the count: the final test
    omits --num-prompts (vllm bench's own default applies — 1000), so the
    tuner's full-scale confirmation and fine bisect run at the mirrored
    default scale, exactly as for an explicit 1000-prompt case."""
    fake = ScaleSensitiveBenchRunner(probe_limit=4.0, real_limit=2.0)
    case = _case(test_tool="prefix_repeat",
                 criteria=[Criterion("mean_ttft_ms", "<=", 10000),
                           Criterion("mean_tpot_ms", "<=", 50)])
    result = _tune(fake, case)
    assert result.ok
    assert result.best_rate == pytest.approx(fake.real_limit)
    assert result.confirmed_full_scale is True
    # the full-scale probes ran at the mirrored default count, not 0/None
    full_scale = [h for h in result.history
                  if h["num_prompts"] != PROBE_NUM_PROMPTS]
    assert full_scale
    assert {h["num_prompts"] for h in full_scale} == {1000}
    assert any(h["passed"] and h["rate"] == pytest.approx(result.best_rate)
               for h in full_scale)


def test_cache_key_includes_confirm_scale():
    """The confirmation scale (the final test's prompt count, bucketed to at
    least probe scale) is part of the reuse identity: counts at or below
    probe scale all bucket together (probe-scale runs have already seen the
    load — reuse in both directions is safe), while a bigger-scale case can
    never reuse a rate confirmed only at probe scale."""
    serve = ("vllm", "serve", "/p")

    def bench(n):
        return _case(dataset="ds", vllm_bench_args={"num_prompts": n})

    # below probe scale buckets to probe scale — small-count reuse holds
    assert tune_cache_key(bench(32), serve) == tune_cache_key(bench(64), serve)
    # above probe scale keys on its own value
    assert tune_cache_key(bench(100), serve) != tune_cache_key(bench(1000),
                                                               serve)
    # prefix_repeat unpinned (mirrored 1000) vs explicit 64: different —
    # the unpinned case's final test runs 15× longer than a 64-confirmed rate
    def pfx(args=None):
        return _case(dataset="ds", test_tool="prefix_repeat",
                     vllm_bench_args=dict(args or {"input_len": 512}))

    assert tune_cache_key(pfx(), serve) != tune_cache_key(
        pfx({"input_len": 512, "num_prompts": 64}), serve)
    # unpinned and an EXPLICIT 1000 are the same problem (same final scale)
    assert tune_cache_key(pfx(), serve) == tune_cache_key(
        pfx({"input_len": 512, "num_prompts": 1000}), serve)


def test_probes_quiesce_before_each_run(monkeypatch):
    """Every probe waits for the server to drain first (run-to-run residue:
    a timed-out/failed probe leaves its requests queued server-side) when
    the runner knows the server URL."""
    import veriflow.request_rate_tuner as rt

    calls = []

    def fake_quiesce(base_url, **kw):
        calls.append(base_url)
        return True

    monkeypatch.setattr(rt, "wait_for_quiescence", fake_quiesce)

    class RunnerWithUrl(FakeBenchRunner):
        base_url = "http://127.0.0.1:8000"

    fake = RunnerWithUrl()
    result = _tune(fake)      # default case: FakeBenchRunner's own criteria
    assert result.ok
    assert result.num_probes > 0
    assert calls == ["http://127.0.0.1:8000"] * result.num_probes
    # a runner without a server URL (unit-test fakes) skips the quiesce
    calls.clear()
    result2 = _tune(FakeBenchRunner())
    assert result2.ok
    assert calls == []


def test_tune_probes_are_bounded():
    """MAX_PROBES caps even a pathological criteria function."""
    from veriflow import request_rate_tuner as rt
    fake = FakeBenchRunner(saturates_at=1e9)   # everything passes -> doubles
    result = _tune(fake)
    assert result.ok
    assert result.num_probes <= rt.MAX_PROBES
