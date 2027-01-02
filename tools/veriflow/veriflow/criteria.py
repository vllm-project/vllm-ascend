"""Acceptance-criteria evaluator.

Turns a list of :class:`Criterion` plus a :class:`MetricSet` into a
:class:`Verdict` — passed/failed plus a per-criterion breakdown with
human- and agent-readable messages. This is the core of veriflow's
"检验结果是否达成验收标准" requirement.

Two automatic-FAIL shortcuts guard against vacuous passes: a tool error
(``case_error``) fails every criterion, and so does an all-zero result —
when every criterion's metric is present and exactly 0 the test produced
no valid output (e.g. every request failed under overload), so ``<=``
criteria cannot pass on the zeros.

Log-level policy: a FAIL verdict, however caused, is a normal reportable
outcome and logs at WARNING — never ERROR. ERROR is reserved for the
root-cause failures logged where they happen (tool subprocess crash in
``runners/base.py``, server failures, orchestrator crashes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import logging

from veriflow.config import Criterion
from veriflow.metrics import MetricSet

logger = logging.getLogger(__name__)


@dataclass
class CriterionResult:
    metric: str
    op: str
    threshold: float
    actual: Optional[float]
    passed: bool
    message: str

    def as_dict(self) -> dict:
        return {
            "metric": self.metric,
            "op": self.op,
            "threshold": self.threshold,
            "actual": self.actual,
            "passed": self.passed,
            "message": self.message,
        }


@dataclass
class Verdict:
    """Overall pass/fail for a case."""

    passed: bool
    summary: str
    criteria_results: list[CriterionResult] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "criteria": [c.as_dict() for c in self.criteria_results],
        }


def evaluate_criteria(
    criteria: list[Criterion], metrics: MetricSet, case_error: Optional[str] = None
) -> Verdict:
    """Evaluate criteria against metrics.

    If the test tool itself errored (``case_error`` set), the verdict is
    an automatic FAIL and each criterion records "no metric value".

    All-zero metrics get the same treatment: when every criterion's metric
    is present and exactly 0, the test produced no valid output (under
    overload all requests can fail and the bench then reports 0 for every
    metric — vllm bench computes ``np.mean([] or 0) == 0.0``), so criteria
    like ``mean_ttft_ms <= 10000`` cannot pass vacuously on the zeros.
    """
    if case_error:
        logger.warning(
            "Test tool error; all criteria fail automatically: %s",
            case_error.splitlines()[0],
        )
        crs = [
            CriterionResult(
                metric=c.metric,
                op=c.op,
                threshold=c.value,
                actual=None,
                passed=False,
                message=(
                    f"{c.metric} {c.op} {c.value}: test tool failed, "
                    f"no metrics produced"
                ),
            )
            for c in criteria
        ]
        msg = f"FAIL: test tool error — {case_error.splitlines()[0]}"
        if not crs:
            msg = f"FAIL: test tool error — {case_error.splitlines()[0]} (no criteria defined)"
        return Verdict(passed=False, summary=msg, criteria_results=crs)

    if not criteria:
        # No criteria: pass iff tool ran ok (already implied by no error).
        logger.info("No acceptance criteria defined; tool ran ok -> PASS")
        return Verdict(
            passed=True, summary="PASS: no acceptance criteria defined (tool ran ok)"
        )

    # All-zero metrics: the tool ran but produced no valid output. Treat it
    # like a tool error — every criterion fails, none passes vacuously.
    actuals = [metrics.get(c.metric) for c in criteria]
    if all(a is not None and a == 0 for a in actuals):
        logger.warning(
            "All %d criterion metric values are 0 — the test "
            "produced no valid output; failing every criterion "
            "like a tool error",
            len(criteria),
        )
        crs = [
            CriterionResult(
                metric=c.metric,
                op=c.op,
                threshold=c.value,
                actual=a,
                passed=False,
                message=(
                    f"{c.metric} {c.op} {c.value}: measured 0 — no "
                    f"valid output produced (treated as a tool error)"
                ),
            )
            for c, a in zip(criteria, actuals)
        ]
        return Verdict(
            passed=False,
            summary=(
                "FAIL: all criterion metric values are 0 — the test "
                "produced no valid output (treated as a tool error)"
            ),
            criteria_results=crs,
        )

    logger.info(
        "Evaluating %d acceptance criteria against metrics: %s",
        len(criteria),
        metrics.as_dict(),
    )
    crs = []
    all_passed = True
    for c in criteria:
        actual = metrics.get(c.metric)
        passed, message = c.evaluate(actual)
        level = logging.INFO if passed else logging.WARNING
        logger.log(
            level,
            "Criterion %s %s %s: actual=%s -> %s",
            c.metric,
            c.op,
            c.value,
            actual,
            "PASS" if passed else "FAIL",
        )
        if not passed:
            all_passed = False
        crs.append(
            CriterionResult(
                metric=c.metric,
                op=c.op,
                threshold=c.value,
                actual=actual,
                passed=passed,
                message=message,
            )
        )

    summary = (
        "PASS"
        if all_passed
        else "FAIL: " + "; ".join(cr.message for cr in crs if not cr.passed)
    )
    logger.info("Overall verdict: %s", summary)
    return Verdict(passed=all_passed, summary=summary, criteria_results=crs)
