# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.epd_bench import parse_proxy_metrics_delta

SUMMARY_ONLY_METRICS = """
epd_stage_seconds_count{stage="encode"} 4
epd_stage_seconds_sum{stage="encode"} 0.096
"""

BUCKET_METRICS = """
epd_stage_seconds_bucket{stage="encode",le="0.05"} 2
epd_stage_seconds_bucket{stage="encode",le="0.1"} 4
epd_stage_seconds_bucket{stage="encode",le="+Inf"} 4
epd_stage_seconds_count{stage="encode"} 4
epd_stage_seconds_sum{stage="encode"} 0.096
"""


def test_stage_metrics_exclude_prior_observations():
    after = BUCKET_METRICS.replace("} 4", "} 5").replace("} 2", "} 3").replace("0.096", "0.106")
    assert parse_proxy_metrics_delta(BUCKET_METRICS, after)["encode"] == pytest.approx(
        {"count": 1, "mean_ms": 10, "p50_ms": 50, "p99_ms": 50}
    )


def test_new_stage_uses_zero_only_for_a_valid_empty_family():
    initial = "# TYPE epd_stage_seconds histogram\n"
    # Percentiles are histogram bucket upper bounds.
    assert parse_proxy_metrics_delta(initial, BUCKET_METRICS)["encode"] == pytest.approx(
        {"count": 4, "mean_ms": 24, "p50_ms": 50, "p99_ms": 100}
    )
    with pytest.raises(ValueError, match="before snapshot has no EPD histogram"):
        parse_proxy_metrics_delta("", BUCKET_METRICS)


def test_unchanged_histogram_reports_no_observations():
    assert parse_proxy_metrics_delta(BUCKET_METRICS, BUCKET_METRICS)["encode"] == {
        "count": 0,
        "mean_ms": None,
        "p50_ms": None,
        "p99_ms": None,
    }


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (BUCKET_METRICS, BUCKET_METRICS.replace("} 4", "} 3"), "reset histogram counters"),
        (BUCKET_METRICS, BUCKET_METRICS.replace("0.096", "0.05"), "reset histogram sum"),
        # A single bucket can reset even if the overall request count increases.
        (
            BUCKET_METRICS,
            BUCKET_METRICS.replace("} 4", "} 5").replace("} 2", "} 1").replace("0.096", "0.2"),
            "reset histogram counters",
        ),
        (BUCKET_METRICS, BUCKET_METRICS.replace('le="0.05"', 'le="0.025"'), "boundaries changed"),
        (SUMMARY_ONLY_METRICS, BUCKET_METRICS, "before encode: incomplete histogram"),
        (BUCKET_METRICS, SUMMARY_ONLY_METRICS, "after encode: incomplete histogram"),
        (BUCKET_METRICS, "# TYPE epd_stage_seconds histogram\n", "lost stages"),
        (BUCKET_METRICS, "<html>temporarily unavailable</html>", "after snapshot has no EPD histogram"),
        (
            BUCKET_METRICS,
            BUCKET_METRICS.replace('count{stage="encode"} 4', 'count{stage="encode"} 5'),
            "inconsistent cumulative histogram",
        ),
        # Both cumulative snapshots are valid but their delta is not cumulative.
        (
            BUCKET_METRICS,
            BUCKET_METRICS.replace("} 4", "} 5").replace("} 2", "} 4").replace("0.096", "0.196"),
            "encode delta: inconsistent cumulative histogram",
        ),
    ],
)
def test_invalid_histogram_interval_is_not_reported(before, after, message):
    with pytest.raises(ValueError, match=message):
        parse_proxy_metrics_delta(before, after)
