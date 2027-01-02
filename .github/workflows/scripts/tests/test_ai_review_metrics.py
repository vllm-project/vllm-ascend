"""Unit tests for the AI review calibration signal store."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import ai_review_metrics as store
import pytest

KB = Path(__file__).resolve().parents[3] / "agent-review"
EMPTY = {
    "domain": "triton",
    "hits": 0,
    "false_positives": 0,
    "false_positive_rate": 0.0,
    "last_calibrated": None,
}


def write_metrics(root: Path, domain: str, text: str) -> Path:
    """Lay out ``L2/<domain>/metrics.yaml`` the way the knowledge base does."""
    path = root / "L2" / domain / "metrics.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --- Loading ---


def test_never_calibrated_domain_reads_as_zero_without_creating_a_file(tmp_path):
    path = tmp_path / "L2" / "triton" / "metrics.yaml"

    assert store.load_metrics(path) == EMPTY
    assert not path.exists()


def test_broken_yaml_is_reported_with_the_file_path(tmp_path):
    path = write_metrics(tmp_path, "triton", "domain: [unterminated\n")

    with pytest.raises(store.MetricsError, match="not valid YAML"):
        store.load_metrics(path)


# --- Verdict arithmetic ---


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        ("valid", {"hits": 1, "false_positives": 0, "false_positive_rate": 0.0}),
        ("fixed", {"hits": 1, "false_positives": 0, "false_positive_rate": 0.0}),
        ("false_positive", {"hits": 0, "false_positives": 1, "false_positive_rate": 1.0}),
    ],
)
def test_one_verdict_moves_exactly_one_counter(tmp_path, verdict, expected):
    path = tmp_path / "L2" / "triton" / "metrics.yaml"

    record = store.apply_verdict(path, verdict)

    assert (record["hits"], record["false_positives"], record["false_positive_rate"]) == (
        expected["hits"],
        expected["false_positives"],
        expected["false_positive_rate"],
    )
    assert store.load_metrics(path) == record


def test_rate_is_derived_from_every_verdict_so_far(tmp_path):
    path = tmp_path / "L2" / "triton" / "metrics.yaml"
    for verdict in ("valid", "valid", "fixed", "false_positive"):
        store.apply_verdict(path, verdict)

    record = store.load_metrics(path)

    assert (record["hits"], record["false_positives"]) == (3, 1)
    assert record["false_positive_rate"] == 0.25


def test_counter_is_not_moved_when_the_verdict_is_unknown(tmp_path):
    path = tmp_path / "L2" / "triton" / "metrics.yaml"

    with pytest.raises(store.MetricsError, match="unknown calibration verdict"):
        store.apply_verdict(path, "looks-bad")

    assert not path.exists()


# --- Schema guards: a hand-edited file must not lose data silently ---


def test_misspelled_counter_is_rejected_instead_of_dropped(tmp_path):
    path = write_metrics(
        tmp_path,
        "triton",
        "domain: triton\nhits: 4\nfalse_positive: 1\nfalse_positive_rate: 0.2\nlast_calibrated: null\n",
    )

    with pytest.raises(store.MetricsError, match="false_positive"):
        store.load_metrics(path)


def test_negative_counter_is_rejected(tmp_path):
    path = write_metrics(
        tmp_path,
        "triton",
        "domain: triton\nhits: -1\nfalse_positives: 0\nfalse_positive_rate: 0.0\nlast_calibrated: null\n",
    )

    with pytest.raises(store.MetricsError, match="non-negative integer"):
        store.load_metrics(path)


def test_rate_that_disagrees_with_the_counters_is_rejected(tmp_path):
    path = write_metrics(
        tmp_path,
        "triton",
        "domain: triton\nhits: 4\nfalse_positives: 1\nfalse_positive_rate: 0.5\nlast_calibrated: null\n",
    )

    with pytest.raises(store.MetricsError, match="false_positive_rate"):
        store.load_metrics(path)


@pytest.mark.parametrize("rate", [".nan", "-0.0000001"])
def test_invalid_rate_is_rejected_even_with_zero_counters(tmp_path, rate):
    path = write_metrics(
        tmp_path,
        "triton",
        f"domain: triton\nhits: 0\nfalse_positives: 0\nfalse_positive_rate: {rate}\nlast_calibrated: null\n",
    )

    with pytest.raises(store.MetricsError, match="false_positive_rate"):
        store.load_metrics(path)


def test_domain_must_match_its_directory(tmp_path):
    path = write_metrics(
        tmp_path,
        "triton",
        "domain: tilelang\nhits: 0\nfalse_positives: 0\nfalse_positive_rate: 0.0\nlast_calibrated: null\n",
    )

    with pytest.raises(store.MetricsError, match="declares domain 'tilelang'"):
        store.apply_verdict(path, "valid")


# --- Persistence ---


def test_offset_timestamp_is_converted_to_utc():
    stamp = datetime(2026, 12, 18, 8, 30, 15, tzinfo=timezone(timedelta(hours=8)))

    record = store.record_verdict(EMPTY, "valid", calibrated_at=stamp)

    assert record["last_calibrated"] == "2026-12-18T00:30:15Z"


def test_save_is_atomic_round_trip_with_a_utc_timestamp(tmp_path):
    path = tmp_path / "L2" / "triton" / "metrics.yaml"
    stamped = datetime(2026, 12, 18, 2, 30, 15, tzinfo=timezone.utc)

    store.apply_verdict(path, "false_positive", calibrated_at=stamped)

    assert [entry.name for entry in path.parent.iterdir()] == ["metrics.yaml"]
    record = store.load_metrics(path)
    assert record["last_calibrated"] == "2026-12-18T02:30:15Z"
    assert record["false_positive_rate"] == 1.0
    assert "false_positive_rate = false_positives / (hits + false_positives)" in path.read_text(encoding="utf-8")


# --- The knowledge base must stay seeded ---


def test_every_domain_directory_carries_a_valid_metrics_file():
    domains = store.domain_names(KB / "domains.yaml")
    directories = sorted(path.name for path in (KB / "L2").iterdir() if path.is_dir())

    assert sorted(domains) == directories
    for domain in domains:
        path = KB / "L2" / domain / "metrics.yaml"
        assert path.is_file(), f"Missing seed file for {domain}"
        record = store.load_metrics(path)
        assert record["domain"] == domain
