"""Unit tests for :mod:`veriflow.criteria` — the acceptance evaluator.

Covers every operator ``Criterion.evaluate`` supports, the None-actual / unsupported-operator / TypeError failure paths, and
``evaluate_criteria``'s verdict semantics: a tool error auto-fails every
criterion, an all-zero result does too (no vacuous ``<=`` passes), no
criteria + no error passes, mixed outcomes join their failure messages
into the summary. FAIL verdicts log at WARNING, never ERROR — a fail is
a normal reportable outcome; root-cause failures are logged where they
happen (runners / nodes / orchestrator), not here.
"""
from __future__ import annotations

import logging

import pytest

from veriflow.config import Criterion
from veriflow.criteria import CriterionResult, evaluate_criteria
from veriflow.metrics import MetricSet


# --------------------------------------------------------------------------- #
# Criterion.evaluate
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "op,threshold,actual,expected",
    [
        (">=", 10, 10.0, True), (">=", 10, 10.5, True), (">=", 10, 9.99, False),
        ("<=", 10, 10.0, True), ("<=", 10, 9.5, True), ("<=", 10, 10.01, False),
        (">", 10, 10.1, True), (">", 10, 10.0, False),
        ("<", 10, 9.9, True), ("<", 10, 10.0, False),
        ("==", 0.3, 0.1 + 0.2, True),    # tolerance, not exact float equality
        ("==", 5, 5.0, True), ("==", 5, 5.5, False),
        ("!=", 5, 5.5, True), ("!=", 5, 5.0, False),
    ],
)
def test_criterion_operators(op, threshold, actual, expected):
    c = Criterion(metric="output_throughput", op=op, value=threshold)
    passed, msg = c.evaluate(actual)
    assert passed is expected
    assert ("-> PASS" if expected else "-> FAIL") in msg
    assert "output_throughput" in msg and op in msg


def test_criterion_none_actual_fails():
    """A metric the tool never produced fails the criterion (never crashes)."""
    c = Criterion(metric="missing_metric", op=">=", value=1)
    passed, msg = c.evaluate(None)
    assert passed is False
    assert "no metric value" in msg


def test_criterion_unsupported_operator():
    c = Criterion(metric="m", op="~=", value=1)
    passed, msg = c.evaluate(1.0)
    assert passed is False
    assert "unsupported operator" in msg


def test_criterion_message_format():
    c = Criterion(metric="m", op=">=", value=2)
    _, msg = c.evaluate(3.0)
    assert msg == "m=3.0 >= 2 -> PASS"


# --------------------------------------------------------------------------- #
# evaluate_criteria
# --------------------------------------------------------------------------- #
def _ms(**kv) -> MetricSet:
    ms = MetricSet()
    for k, v in kv.items():
        ms.set(k, v)
    return ms


def test_case_error_auto_fails_all_criteria():
    """A tool error means no metrics at all: every criterion records
    'no metric value' and the verdict is an automatic FAIL."""
    crits = [Criterion("a", ">=", 1), Criterion("b", "<=", 2)]
    v = evaluate_criteria(crits, MetricSet(), case_error="boom\nsecond line")
    assert v.passed is False
    assert v.summary.startswith("FAIL: test tool error")
    assert "boom" in v.summary
    assert len(v.criteria_results) == 2
    for cr in v.criteria_results:
        assert cr.passed is False
        assert cr.actual is None
        assert "test tool failed" in cr.message


def test_case_error_without_criteria_mentions_it():
    v = evaluate_criteria([], MetricSet(), case_error="kaput")
    assert v.passed is False
    assert "no criteria defined" in v.summary


def test_no_criteria_and_no_error_passes():
    v = evaluate_criteria([], MetricSet())
    assert v.passed is True
    assert v.summary.startswith("PASS")


def test_all_criteria_pass():
    crits = [Criterion("a", ">=", 1), Criterion("b", "<=", 10)]
    v = evaluate_criteria(crits, _ms(a=5, b=3))
    assert v.passed is True
    assert v.summary == "PASS"
    assert all(c.passed for c in v.criteria_results)


def test_mixed_pass_fail_joins_failure_messages():
    crits = [Criterion("a", ">=", 1),    # passes (a=5)
             Criterion("b", "<=", 2),    # fails  (b=3)
             Criterion("c", ">", 9)]     # fails  (missing metric)
    v = evaluate_criteria(crits, _ms(a=5, b=3))
    assert v.passed is False
    assert v.summary.startswith("FAIL: ")
    failed = [c.message for c in v.criteria_results if not c.passed]
    assert len(failed) == 2
    assert "b=3.0 <= 2 -> FAIL" in v.summary
    assert "no metric value" in v.summary


def test_missing_metric_counts_as_failure():
    v = evaluate_criteria([Criterion("ghost", ">=", 1)], _ms(a=1))
    assert v.passed is False
    assert v.criteria_results[0].actual is None


# --------------------------------------------------------------------------- #
# all-zero metrics -> automatic FAIL (like a tool error)
# --------------------------------------------------------------------------- #
def test_all_zero_metrics_fail_like_tool_error():
    """Under overload every request can fail and the bench reports 0 for
    every metric (vllm bench: np.mean([] or 0) == 0.0) — `<=` criteria
    would pass vacuously on the zeros, so an all-zero result fails every
    criterion like a tool error."""
    crits = [Criterion("mean_ttft_ms", "<=", 10000),
             Criterion("mean_tpot_ms", "<=", 50)]
    v = evaluate_criteria(crits, _ms(mean_ttft_ms=0.0, mean_tpot_ms=0.0,
                                     completed=0))
    assert v.passed is False
    assert "all criterion metric values are 0" in v.summary
    assert "treated as a tool error" in v.summary
    assert len(v.criteria_results) == 2
    for cr in v.criteria_results:
        assert cr.passed is False
        assert cr.actual == 0            # the measured value is still shown
        assert "no valid output" in cr.message


def test_all_zero_guard_fires_even_when_criteria_would_already_fail():
    """A `>=` criterion on 0 fails on its own — the guard just replaces the
    message; the verdict was and stays FAIL."""
    crits = [Criterion("completed", ">=", 1)]
    v = evaluate_criteria(crits, _ms(completed=0))
    assert v.passed is False
    assert "all criterion metric values are 0" in v.summary


def test_zero_plus_missing_metric_is_normal_evaluation():
    """Not every metric is 0 (one is missing): the guard must NOT fire —
    the missing one already fails with 'no metric value'."""
    crits = [Criterion("mean_ttft_ms", "<=", 10000),
             Criterion("ghost", ">=", 1)]
    v = evaluate_criteria(crits, _ms(mean_ttft_ms=0.0))
    assert v.passed is False
    assert "all criterion metric values are 0" not in v.summary
    assert "no metric value" in v.summary


def test_zero_plus_nonzero_metric_is_normal_evaluation():
    """At least one non-zero metric: normal evaluation, the guard does not
    fire (a 0 next to real output is a legitimate measurement)."""
    crits = [Criterion("mean_ttft_ms", "<=", 10000),
             Criterion("completed", ">=", 1)]
    v = evaluate_criteria(crits, _ms(mean_ttft_ms=0.0, completed=5))
    assert v.passed is True
    assert v.summary == "PASS"


def test_case_error_wins_over_all_zero_metrics():
    """A tool error is the stronger signal: it takes the case_error path."""
    crits = [Criterion("mean_ttft_ms", "<=", 10000)]
    v = evaluate_criteria(crits, _ms(mean_ttft_ms=0.0), case_error="boom")
    assert v.passed is False
    assert v.summary.startswith("FAIL: test tool error")


# --------------------------------------------------------------------------- #
# log levels: a FAIL verdict is a normal outcome — WARNING, never ERROR
# --------------------------------------------------------------------------- #
def test_fail_verdict_logs_warning_not_error(caplog):
    """A criterion missing its threshold logs at WARNING — a FAIL is a
    normal reportable outcome, not an error."""
    with caplog.at_level(logging.DEBUG, logger="veriflow.criteria"):
        v = evaluate_criteria([Criterion("a", ">=", 1),    # passes
                               Criterion("b", "<=", 2)],   # fails (b=3)
                              _ms(a=5, b=3))
    assert v.passed is False
    # per-criterion FAIL records (the "Overall verdict" INFO line also
    # contains "-> FAIL" via the joined summary — match the prefix)
    fails = [r for r in caplog.records
             if r.getMessage().startswith("Criterion ")
             and r.getMessage().endswith(" -> FAIL")]
    assert fails and all(r.levelno == logging.WARNING for r in fails)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)


def test_all_zero_fail_logs_warning_not_error(caplog):
    """The all-zero auto-FAIL guard fires on a run that DID execute — a
    verdict outcome, so WARNING, not ERROR."""
    with caplog.at_level(logging.DEBUG, logger="veriflow.criteria"):
        v = evaluate_criteria([Criterion("mean_ttft_ms", "<=", 10000)],
                              _ms(mean_ttft_ms=0.0))
    assert v.passed is False
    recs = [r for r in caplog.records
            if "criterion metric values are 0" in r.getMessage()]
    assert recs and all(r.levelno == logging.WARNING for r in recs)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)


def test_tool_error_echo_logs_warning_not_error(caplog):
    """The tool-error root cause is already logged at ERROR by the runner
    (runners/base.py, with the log tail); this criteria-side line is only
    the verdict echo, so it must not double the ERROR noise."""
    with caplog.at_level(logging.DEBUG, logger="veriflow.criteria"):
        v = evaluate_criteria([Criterion("a", ">=", 1)], MetricSet(),
                              case_error="vllm bench failed (rc=1)")
    assert v.passed is False
    recs = [r for r in caplog.records
            if "all criteria fail automatically" in r.getMessage()]
    assert recs and all(r.levelno == logging.WARNING for r in recs)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)


# --------------------------------------------------------------------------- #
# dict/serialization helpers
# --------------------------------------------------------------------------- #
def test_verdict_as_dict():
    crits = [Criterion("a", ">=", 1)]
    v = evaluate_criteria(crits, _ms(a=5))
    d = v.as_dict()
    assert d["passed"] is True
    assert d["summary"] == "PASS"
    assert d["criteria"][0]["metric"] == "a"
    assert d["criteria"][0]["passed"] is True
    assert set(d["criteria"][0]) == {
        "metric", "op", "threshold", "actual", "passed", "message"}


def test_criterion_result_as_dict():
    cr = CriterionResult(metric="m", op=">=", threshold=1.0, actual=2.0,
                         passed=True, message="ok")
    assert cr.as_dict() == {"metric": "m", "op": ">=", "threshold": 1.0,
                            "actual": 2.0, "passed": True, "message": "ok"}


def test_verdict_criteria_results_only_failed():
    crits = [Criterion("a", ">=", 1), Criterion("b", "<=", 0)]
    v = evaluate_criteria(crits, _ms(a=5, b=3))
    failed = [c.message for c in v.criteria_results if not c.passed]
    assert len(failed) == 1
    assert "b" in failed[0]
