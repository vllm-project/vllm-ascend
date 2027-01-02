# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Compute EPD stage latency deltas for the four-topology replay."""

import math
from dataclasses import dataclass, field

import regex as re

MILLISECONDS_PER_SECOND = 1000.0
P50_QUANTILE = 0.50
P99_QUANTILE = 0.99

_STAGE_TOTAL_PATTERN = re.compile(
    r'^epd_stage_seconds_(sum|count)\{stage="([^"]+)"\}\s+([-+]?[\d.eE]+)$',
    re.MULTILINE,
)
_STAGE_BUCKET_PATTERN = re.compile(
    r'^epd_stage_seconds_bucket\{stage="([^"]+)",le="([^"]+)"\}\s+(-?[\d.]+(?:[eE][+-]?\d+)?)$',
    re.MULTILINE,
)


def _bucket_percentile(
    buckets: list[tuple[float | None, int]],
    quantile: float,
) -> float | None:
    """Nearest-rank percentile from cumulative Prometheus buckets.

    The result is the upper bound of the bucket that contains the quantile,
    not an exact quantile, because /metrics never exposes the individual
    observations. None (rendered as unmeasured) means the value cannot be
    derived: no +Inf bucket to read the observation count from, an empty
    histogram, or a quantile that falls above the last finite bound.
    """
    total = next((cumulative for bound, cumulative in buckets if bound is None), 0)
    if not total:
        return None
    limit = math.ceil(quantile * total)
    for bound, cumulative in buckets:
        if cumulative >= limit:
            return None if bound is None else bound * MILLISECONDS_PER_SECOND
    return None


@dataclass
class _StageHistogram:
    count: float | None = None
    total: float | None = None
    buckets: dict[float, float] = field(default_factory=dict)


def _parse_proxy_histograms(text: str) -> dict[str, _StageHistogram]:
    histograms: dict[str, _StageHistogram] = {}
    for match in _STAGE_TOTAL_PATTERN.finditer(text):
        kind, stage, raw_value = match.groups()
        histogram = histograms.setdefault(stage, _StageHistogram())
        if kind == "count":
            histogram.count = float(raw_value)
        else:
            histogram.total = float(raw_value)
    for match in _STAGE_BUCKET_PATTERN.finditer(text):
        stage, raw_bound, raw_count = match.groups()
        histogram = histograms.setdefault(stage, _StageHistogram())
        histogram.buckets[float(raw_bound)] = float(raw_count)
    return histograms


def _summarize_proxy_histograms(
    histograms: dict[str, _StageHistogram],
) -> dict[str, dict[str, float | int | None]]:
    stages: dict[str, dict[str, float | int | None]] = {}
    for stage, histogram in sorted(histograms.items()):
        ordered_buckets = [
            (None if bound == math.inf else bound, int(count)) for bound, count in sorted(histogram.buckets.items())
        ]
        count = histogram.count if histogram.count is not None else histogram.buckets.get(math.inf)
        stage_sum = histogram.total
        stages[stage] = {
            "count": int(count) if count is not None else None,
            # The exporter may expose only part of the histogram; a missing sum
            # stays unmeasured instead of turning into 0.0.
            "mean_ms": stage_sum / count * MILLISECONDS_PER_SECOND if count and stage_sum is not None else None,
            "p50_ms": _bucket_percentile(ordered_buckets, P50_QUANTILE),
            "p99_ms": _bucket_percentile(ordered_buckets, P99_QUANTILE),
        }
    return stages


def _validate_histogram(histogram: _StageHistogram, stage: str) -> None:
    """Reject incomplete, reset or inconsistent counters before computing deltas."""
    if histogram.count is None or histogram.total is None or math.inf not in histogram.buckets:
        raise ValueError(f"{stage}: incomplete histogram (count, sum and +Inf bucket are required)")
    counters = [histogram.count, *histogram.buckets.values()]
    if any(not math.isfinite(value) or value < 0 or not value.is_integer() for value in counters):
        raise ValueError(f"{stage}: invalid or reset histogram counters")
    if not math.isfinite(histogram.total) or histogram.total < 0:
        raise ValueError(f"{stage}: invalid or reset histogram sum")
    if any(math.isnan(bound) or bound < 0 for bound in histogram.buckets):
        raise ValueError(f"{stage}: invalid histogram bucket boundary")
    counts = [value for _, value in sorted(histogram.buckets.items())]
    if counts != sorted(counts) or counts[-1] != histogram.count:
        raise ValueError(f"{stage}: inconsistent cumulative histogram buckets")
    if histogram.count == 0 and histogram.total != 0:
        raise ValueError(f"{stage}: nonzero histogram sum without observations")


def parse_proxy_metrics_delta(before: str, after: str) -> dict[str, dict[str, float | int | None]]:
    """Summarize only observations between two complete proxy snapshots.

    The reference proxy creates stages lazily. A valid empty histogram family
    before the command therefore means zero observations, whereas an empty or
    unavailable HTTP response cannot establish that baseline.
    """
    snapshots = [_parse_proxy_histograms(text) for text in (before, after)]
    for label, text, snapshot in zip(("before", "after"), (before, after), snapshots):
        if not snapshot and "# TYPE epd_stage_seconds histogram" not in text.splitlines():
            raise ValueError(f"{label} snapshot has no EPD histogram family")
        for stage, histogram in snapshot.items():
            _validate_histogram(histogram, f"{label} {stage}")
    previous, current = snapshots
    disappeared = previous.keys() - current.keys()
    if disappeared:
        raise ValueError(f"after snapshot lost stages (counter reset or incomplete scrape): {sorted(disappeared)}")
    deltas: dict[str, _StageHistogram] = {}
    for stage, histogram in current.items():
        initial = previous.get(stage)
        if initial is None:
            initial = _StageHistogram(0.0, 0.0, dict.fromkeys(histogram.buckets, 0.0))
        if initial.buckets.keys() != histogram.buckets.keys():
            raise ValueError(f"{stage}: histogram bucket boundaries changed between snapshots")
        # Both snapshots have been validated, so their totals are present.
        assert histogram.count is not None and initial.count is not None
        assert histogram.total is not None and initial.total is not None
        delta = _StageHistogram(
            histogram.count - initial.count,
            histogram.total - initial.total,
            {bound: value - initial.buckets[bound] for bound, value in histogram.buckets.items()},
        )
        _validate_histogram(delta, f"{stage} delta")
        deltas[stage] = delta
    return _summarize_proxy_histograms(deltas)
