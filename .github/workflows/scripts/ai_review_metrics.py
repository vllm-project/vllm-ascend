#!/usr/bin/env python3
"""Calibration signal store for the AI PR review (RFC #26832, P0).

Each L2 domain owns one ``metrics.yaml`` under ``.github/agent-review/L2/<domain>/``.
It answers the question RFC #21451 designed but never shipped: are this domain's
findings real, or is the rule noise? Those numbers are the keep-or-kill input, so
they live in a repo file rather than in a PR comment -- ``/review clean`` deletes
comments, including human replies.

This module owns storage only: load, validate, apply one calibration verdict, and
rewrite the file atomically. It never touches ``lessons/`` and never calls GitHub,
so the PR review, the nightly attribution job, and the local CLI can share it.

Verdict to counter mapping:

``valid``
    A real finding that is still open. Increments ``hits``.
``fixed``
    A real finding the PR fixed. Increments ``hits`` as well.
``false_positive``
    Noise. Increments ``false_positives``.

``false_positive_rate`` is derived from the two counters, so a file edited by hand
cannot drift from its own rate: ``false_positives / (hits + false_positives)``, or
``0.0`` before the first verdict.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

METRICS_FILENAME = "metrics.yaml"
DOMAINS_FILENAME = "domains.yaml"
VERDICTS = ("valid", "false_positive", "fixed")
COUNTER_FIELDS = ("hits", "false_positives")
METRICS_FIELDS = ("domain", "hits", "false_positives", "false_positive_rate", "last_calibrated")
RATE_TOLERANCE = 1e-6
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
HEADER = (
    "# Calibration counters for the {domain} domain (RFC #26832).\n"
    "# Updated by the review workflow from finding-level verdicts.\n"
    "# false_positive_rate = false_positives / (hits + false_positives).\n"
)


class MetricsError(ValueError):
    """A metrics file or a calibration request that the store refuses to apply."""


def empty_metrics(domain: str) -> dict:
    """Return the zero-initialised counters for a domain that has none yet."""
    return {
        "domain": domain,
        "hits": 0,
        "false_positives": 0,
        "false_positive_rate": 0.0,
        "last_calibrated": None,
    }


def false_positive_rate(hits: int, false_positives: int) -> float:
    """Return the false-positive share of all judged findings, or 0.0 when none were judged."""
    total = hits + false_positives
    return round(false_positives / total, 6) if total else 0.0


def _count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MetricsError(f"{field} must be a non-negative integer, got {value!r}")
    return value


def _timestamp(value: object) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise MetricsError(f"last_calibrated must be a UTC timestamp string or null, got {value!r}")
    try:
        datetime.strptime(value, TIMESTAMP_FORMAT)
    except ValueError as exc:
        raise MetricsError(
            f"last_calibrated must look like {datetime(2026, 1, 2, 3, 4, 5).strftime(TIMESTAMP_FORMAT)}, got {value!r}"
        ) from exc


def validate_metrics(metrics: object) -> dict:
    """Check one metrics record against the schema and return it.

    Unknown keys are rejected instead of ignored: ``metrics.yaml`` is edited by hand
    as well as by automation, and a misspelled counter would otherwise be dropped on
    the next rewrite without a trace.
    """
    if not isinstance(metrics, dict):
        raise MetricsError(f"metrics must be a mapping, got {type(metrics).__name__}")
    unknown = sorted(set(metrics) - set(METRICS_FIELDS))
    missing = sorted(set(METRICS_FIELDS) - set(metrics))
    if unknown:
        raise MetricsError(f"unknown metrics field(s): {', '.join(unknown)}")
    if missing:
        raise MetricsError(f"missing metrics field(s): {', '.join(missing)}")

    domain = metrics["domain"]
    if not isinstance(domain, str) or not domain.strip():
        raise MetricsError(f"domain must be a non-empty string, got {domain!r}")

    hits = _count(metrics["hits"], "hits")
    false_positives = _count(metrics["false_positives"], "false_positives")
    expected = false_positive_rate(hits, false_positives)
    rate = metrics["false_positive_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise MetricsError(f"false_positive_rate must be a number, got {rate!r}")
    if not 0 <= rate <= 1 or abs(rate - expected) > RATE_TOLERANCE:
        raise MetricsError(
            f"false_positive_rate {rate} does not match false_positives={false_positives} / "
            f"total={hits + false_positives} (expected {expected})"
        )
    _timestamp(metrics["last_calibrated"])
    return metrics


def load_metrics(path: Path) -> dict:
    """Load and validate one domain's counters.

    A domain that has never been calibrated has no file yet, so a missing file is a
    zeroed record rather than an error. Nothing is written back here.
    """
    path = Path(path)
    if not path.exists():
        return empty_metrics(path.parent.name)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise MetricsError(f"{path} is not valid YAML: {exc}") from exc
    return validate_metrics(raw)


def record_verdict(metrics: dict, verdict: str, *, calibrated_at: datetime | None = None) -> dict:
    """Return a new record with one verdict applied. Naive timestamps are treated as UTC."""
    validate_metrics(metrics)
    if verdict not in VERDICTS:
        raise MetricsError(f"unknown calibration verdict {verdict!r}; expected one of {', '.join(VERDICTS)}")
    stamp = calibrated_at or datetime.now(timezone.utc)
    if stamp.utcoffset() is not None:
        stamp = stamp.astimezone(timezone.utc)
    updated = dict(metrics)
    counter = "false_positives" if verdict == "false_positive" else "hits"
    updated[counter] = metrics[counter] + 1
    updated["false_positive_rate"] = false_positive_rate(updated["hits"], updated["false_positives"])
    updated["last_calibrated"] = stamp.strftime(TIMESTAMP_FORMAT)
    return validate_metrics(updated)


def render_metrics(metrics: dict) -> str:
    """Serialise a record, keeping the short header that explains the derived rate."""
    validate_metrics(metrics)
    body = yaml.safe_dump(dict(metrics), sort_keys=False, allow_unicode=True, default_flow_style=False)
    return HEADER.format(domain=metrics["domain"]) + body


def save_metrics(path: Path, metrics: dict) -> None:
    """Write one domain's counters atomically, so a killed job never leaves half a file."""
    path = Path(path)
    payload = render_metrics(metrics)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)


def apply_verdict(path: Path, verdict: str, *, calibrated_at: datetime | None = None) -> dict:
    """Load the domain's counters, apply one verdict, and store the result."""
    path = Path(path)
    metrics = load_metrics(path)
    if metrics["domain"] != path.parent.name:
        raise MetricsError(f"{path} belongs to domain {path.parent.name!r} but declares domain {metrics['domain']!r}")
    updated = record_verdict(metrics, verdict, calibrated_at=calibrated_at)
    save_metrics(path, updated)
    return updated


def domain_names(domains_file: Path) -> list[str]:
    """Return the L2 domain names declared in ``domains.yaml``, in file order."""
    data = yaml.safe_load(Path(domains_file).read_text(encoding="utf-8")) or {}
    entries = data.get("domains") or []
    names = [entry.get("name") for entry in entries if isinstance(entry, dict)]
    if not names or not all(isinstance(name, str) and name for name in names):
        raise MetricsError(f"{domains_file} does not declare a usable domains list")
    return list(names)
