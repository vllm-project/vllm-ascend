"""Unit tests for :mod:`veriflow.metrics` — normalization + collection.

Covers ``MetricSet``'s tolerant set/get, alias resolution (the various
keys different tools emit), the generic percentile-key passthrough, nested
``task_results`` / ``results`` flattening (lm_eval / evalscope), the
long-stability worst-case aggregation across ``iterations``, the
Prometheus counter parser, prefix-cache hit-rate deltas, metric-set
merging, and the run-to-run quiesce wait (``wait_for_quiescence`` against
a stub ``/metrics`` server).
"""
from __future__ import annotations

import threading

import pytest

from veriflow.metrics import (MetricSet, PrometheusCollector,
                              collect_mooncake_master_cache,
                              extract_metrics, merge_metric_sets,
                              prefix_cache_hit_info, cache_hit_info,
                              wait_for_quiescence)


# --------------------------------------------------------------------------- #
# MetricSet
# --------------------------------------------------------------------------- #
def test_metricset_set_get_roundtrip():
    ms = MetricSet()
    ms.set("a", 1)
    ms.set("b", 2.5)
    ms.set("c", "3.5")          # numeric string coerced
    assert ms.get("a") == 1.0
    assert ms.get("b") == 2.5
    assert ms.get("c") == 3.5
    assert ms.get("missing") is None


def test_metricset_set_none_and_garbage():
    ms = MetricSet()
    ms.set("a", None)           # stored as None, not crash
    ms.set("b", "not-a-number")  # unparseable -> None (never raises)
    assert ms.get("a") is None
    assert ms.get("b") is None


def test_metricset_as_dict_is_a_copy():
    ms = MetricSet()
    ms.set("a", 1)
    d = ms.as_dict()
    d["a"] = 99
    assert ms.get("a") == 1.0


# --------------------------------------------------------------------------- #
# extract_metrics: flat vllm bench fields + aliases
# --------------------------------------------------------------------------- #
def test_flat_aliases_resolved():
    raw = {"output_throughput_tok_per_s": 12.5,
           "total_token_throughput": 30.0,
           "failed": 2,
           "accept_length": 2.5}
    ms = extract_metrics(raw)
    assert ms.get("output_throughput") == 12.5
    assert ms.get("total_throughput") == 30.0
    assert ms.get("failed_requests") == 2
    assert ms.get("mean_accepted_length") == 2.5


def test_alias_priority_first_wins():
    """Both spellings present: the canonical key (listed first) wins."""
    raw = {"output_throughput": 100.0,
           "output_throughput_tok_per_s": 50.0}
    assert extract_metrics(raw).get("output_throughput") == 100.0


def test_none_valued_flat_fields_skipped():
    raw = {"output_throughput": None, "completed": 8}
    ms = extract_metrics(raw)
    assert ms.get("output_throughput") is None
    assert ms.get("completed") == 8


def test_percentile_keys_pass_through():
    raw = {"p50_ttft_ms": 1.0, "p99.9_itl_ms": 2.0, "p99_tpot_ms": 3.0,
           "p99_foo_ms": 4.0, "p99_ttft_s": 5.0, "p9_ttft_ms": 6.0}
    ms = extract_metrics(raw)
    assert ms.get("p50_ttft_ms") == 1.0
    assert ms.get("p99.9_itl_ms") == 2.0
    assert ms.get("p99_tpot_ms") == 3.0
    assert ms.get("p9_ttft_ms") == 6.0
    # not a (ttft|tpot|itl|e2el) percentile / wrong unit -> ignored
    assert ms.get("p99_foo_ms") is None
    assert ms.get("p99_ttft_s") is None


# --------------------------------------------------------------------------- #
# extract_metrics: nested task_results (lm_eval / evalscope)
# --------------------------------------------------------------------------- #
def test_task_results_nested_flattening():
    raw = {"task_results": {"gsm8k": {"exact_match": 0.7, "alias": "GSM8K"}}}
    ms = extract_metrics(raw)
    assert ms.get("gsm8k.exact_match") == 0.7
    # 'alias' columns are skipped
    assert ms.get("gsm8k.alias") is None
    # common accuracy metrics also exposed globally
    assert ms.get("accuracy") == 0.7


def test_results_key_is_an_alias_for_task_results():
    raw = {"results": {"mmlu": {"acc": 0.4}}}
    ms = extract_metrics(raw)
    assert ms.get("mmlu.acc") == 0.4
    assert ms.get("accuracy") == 0.4


def test_task_results_non_dict_entries_skipped():
    raw = {"task_results": {"gsm8k": 3, "ok": {"acc": 1.0}},
           "results": [1, 2, 3]}
    ms = extract_metrics(raw)
    assert ms.get("ok.acc") == 1.0
    assert ms.get("gsm8k") is None


def test_flat_and_nested_coexist():
    raw = {"output_throughput": 10.0,
           "task_results": {"gsm8k": {"acc": 0.5}}}
    ms = extract_metrics(raw)
    assert ms.get("output_throughput") == 10.0
    assert ms.get("gsm8k.acc") == 0.5


# --------------------------------------------------------------------------- #
# extract_metrics: long_stability iterations (worst-case aggregation)
# --------------------------------------------------------------------------- #
def test_iterations_worst_case():
    """Latency metrics take the MAX across iterations, throughput/counts
    the MIN — criteria then check the worst iteration."""
    raw = {"iterations": [
        {"output_throughput": 100.0, "mean_ttft_ms": 10.0, "completed": 8},
        {"output_throughput": 80.0, "mean_ttft_ms": 25.0, "completed": 8},
        {"output_throughput": 90.0, "mean_ttft_ms": 15.0, "completed": 7},
    ]}
    ms = extract_metrics(raw)
    assert ms.get("output_throughput") == 80.0    # min
    assert ms.get("mean_ttft_ms") == 25.0         # max
    assert ms.get("completed") == 7               # min


def test_iterations_latency_like_keys_take_max():
    raw = {"iterations": [
        {"avg_latency_s": 1.0, "p99_ttft_ms": 5.0},
        {"avg_latency_s": 3.0, "p99_ttft_ms": 2.0},
    ]}
    ms = extract_metrics(raw)
    assert ms.get("avg_latency_s") == 3.0
    assert ms.get("p99_ttft_ms") == 5.0


def test_empty_iterations_list_ignored():
    assert extract_metrics({"iterations": []}).metrics == {}


def test_empty_and_none_raw():
    assert extract_metrics({}).metrics == {}
    assert extract_metrics(None).metrics == {}


# --------------------------------------------------------------------------- #
# Prometheus counter parsing
# --------------------------------------------------------------------------- #
SAMPLE_METRICS = """\
# HELP vllm:prefix_cache_queries_total number of queries
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total 100
vllm:prefix_cache_queries_total{engine="0",worker="0"} 50.5
vllm:prefix_cache_queries{engine="1"} 1e2
unrelated_total 999
vllm:prefix_cache_hits_total 40
"""


def test_parse_counter_sums_all_lines():
    """Labelled lines (per-DP-engine), bare lines, and scientific notation
    all sum; unrelated counters never leak in."""
    total = PrometheusCollector._parse_counter(
        SAMPLE_METRICS, "vllm:prefix_cache_queries")
    assert total == pytest.approx(100.0 + 50.5 + 100.0)


def test_parse_counter_with_total_suffix_name():
    """The PREFIX_CACHE_COUNTERS names already end in _total — the regex's
    optional suffix must not eat it. The unsuffixed labelled line no
    longer matches (it is a different counter spelling)."""
    assert PrometheusCollector._parse_counter(
        SAMPLE_METRICS, "vllm:prefix_cache_queries_total") == pytest.approx(150.5)


def test_parse_counter_no_match_is_zero():
    assert PrometheusCollector._parse_counter(SAMPLE_METRICS, "nope") == 0.0


def test_parse_counter_empty_text():
    assert PrometheusCollector._parse_counter("", "x") == 0.0


# --------------------------------------------------------------------------- #
# prefix-cache hit-rate deltas
# --------------------------------------------------------------------------- #
def test_prefix_cache_hit_info_deltas():
    before = {"vllm:prefix_cache_hits_total": 10.0,
              "vllm:prefix_cache_queries_total": 20.0,
              "vllm:external_prefix_cache_hits_total": 0.0,
              "vllm:external_prefix_cache_queries_total": 0.0}
    after = {"vllm:prefix_cache_hits_total": 20.0,
             "vllm:prefix_cache_queries_total": 50.0,
             "vllm:external_prefix_cache_hits_total": 3.0,
             "vllm:external_prefix_cache_queries_total": 4.0}
    info = prefix_cache_hit_info(before, after)
    assert info["hits"] == 10.0
    assert info["queries"] == 30.0
    assert info["hit_rate"] == pytest.approx(10.0 / 30.0)
    assert info["external_hits"] == 3.0
    assert info["external_queries"] == 4.0
    assert info["external_hit_rate"] == pytest.approx(0.75)


def test_prefix_cache_hit_info_zero_queries_rate_none():
    info = prefix_cache_hit_info({}, {})
    assert info["queries"] == 0.0
    assert info["hit_rate"] is None
    assert info["external_hit_rate"] is None


def test_prefix_cache_hit_info_counter_reset_clamped():
    """A server restart mid-phase resets the counters; the delta must not
    go negative."""
    info = prefix_cache_hit_info(
        {"vllm:prefix_cache_hits_total": 100.0,
         "vllm:prefix_cache_queries_total": 100.0},
        {"vllm:prefix_cache_hits_total": 5.0,
         "vllm:prefix_cache_queries_total": 10.0})
    assert info["hits"] == 0.0
    assert info["queries"] == 0.0
    assert info["hit_rate"] is None


# --------------------------------------------------------------------------- #
# Cache-hierarchy hit rates (HBM / 外部 / DRAM / SSD)
# --------------------------------------------------------------------------- #
# A condensed but label-faithful /metrics excerpt: per-engine vLLM counters
# (HBM + external hits AND their vLLM per-cache query counters — present on
# every vLLM, UCM or not) and per-engine UCM lookup-hit-block counters (must
# be SUMMED across engines), exactly like the real UCM connector exposes them.
UCM_SAMPLE = """\
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="glm-5"} 648832.0
vllm:prefix_cache_hits_total{engine="1",model_name="glm-5"} 912256.0
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0",model_name="glm-5"} 2.1048017e+07
vllm:prefix_cache_queries_total{engine="1",model_name="glm-5"} 2.0964002e+07
# TYPE vllm:external_prefix_cache_hits_total counter
vllm:external_prefix_cache_hits_total{engine="0",model_name="glm-5"} 1.7241216e+07
vllm:external_prefix_cache_hits_total{engine="1",model_name="glm-5"} 1.6977792e+07
# TYPE ucm:cache_lookup_hit_blocks_total counter
ucm:cache_lookup_hit_blocks_total{engine="0",model_name="glm-5",worker_rank="scheduler"} 25371.0
ucm:cache_lookup_hit_blocks_total{engine="1",model_name="glm-5",worker_rank="scheduler"} 20897.0
# TYPE ucm:posix_lookup_hit_blocks_total counter
ucm:posix_lookup_hit_blocks_total{engine="0",model_name="glm-5",worker_rank="scheduler"} 109326.0
ucm:posix_lookup_hit_blocks_total{engine="1",model_name="glm-5",worker_rank="scheduler"} 111742.0
# the *_created gauge lines (same stem, different suffix) must NOT leak in
ucm:cache_lookup_hit_blocks_created{engine="0",model_name="glm-5",worker_rank="scheduler"} 1.79e+09
ucm:posix_lookup_hit_blocks_created{engine="0",model_name="glm-5",worker_rank="scheduler"} 1.79e+09
# a near-named sibling (cache_lookup_miss_blocks_total) must NOT leak in
ucm:cache_lookup_miss_blocks_total{engine="0",model_name="glm-5",worker_rank="scheduler"} 1234.0
"""

# A Mooncake-connected server: the vLLM prefix-cache counters (always
# present) PLUS the bare Mooncake tier counters (mem/file_cache_hit_nums_,
# total_get_nums_ — trailing underscores, no prefix, no labels). No ucm:
# shard counters (that connector isn't wired in).
MOONCAKE_SAMPLE = """\
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0"} 1000.0
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0"} 10000.0
# TYPE vllm:external_prefix_cache_hits_total counter
vllm:external_prefix_cache_hits_total{engine="0"} 8000.0
# Mooncake tier counters (bare, no prefix, trailing underscore)
total_get_nums_ 2164571
mem_cache_hit_nums_ 875387
file_cache_hit_nums_ 1289184
# near-named siblings that must NOT leak in (bytes / nums-without-hit)
mem_cache_hit_bytes_total 10444809547776
mem_cache_nums_ 10865
file_cache_hit_bytes_total 15382089695232
file_cache_nums_ 21584
"""


# A Memcache-connected server: the vLLM prefix-cache counters (always
# present) PLUS the Memcache tier counters (memcache_get_hits_dram_total /
# memcache_get_hits_ssd_total — two hit numerators sharing their sum as the
# denominator, same shape as the UCM lookup-block tier). No ucm: shard
# counters and no mooncake tier counters (those connectors aren't wired in).
MEMCACHE_SAMPLE = """\
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0"} 1500.0
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0"} 10000.0
# TYPE vllm:external_prefix_cache_hits_total counter
vllm:external_prefix_cache_hits_total{engine="0"} 8000.0
# TYPE memcache_get_hits_dram_total counter
memcache_get_hits_dram_total{engine="0"} 5000.0
memcache_get_hits_dram_total{engine="1"} 3000.0
# TYPE memcache_get_hits_ssd_total counter
memcache_get_hits_ssd_total{engine="0"} 2000.0
memcache_get_hits_ssd_total{engine="1"} 1000.0
# the *_created gauge lines (same stem, different suffix) must NOT leak in
memcache_get_hits_dram_created{engine="0"} 1.79e+09
memcache_get_hits_ssd_created{engine="0"} 1.79e+09
"""

# The Mooncake MASTER service's own /metrics (a separate process from the
# vLLM server — fetched via collect_mooncake_master_cache). Shape from a
# real mooncake master (port 9003): the two GetReplicaList hit numerators
# plus the *_bytes_total / *_nums_ near-named siblings that must NOT be
# collected (SSD value adjusted up from 0 so both tiers are testable).
# NB: THIS master version exposes no total_get_nums_ — the two hit
# counters' sum then serves as the denominator.
MOONCAKE_MASTER_SAMPLE = """\
# HELP mem_cache_hit_nums_ Total number of GetReplicaList results served from the memory pool
# TYPE mem_cache_hit_nums_ counter
mem_cache_hit_nums_ 9222
# HELP file_cache_hit_nums_ Total number of GetReplicaList results served from the SSD cache
# TYPE file_cache_hit_nums_ counter
file_cache_hit_nums_ 3222
# HELP mem_cache_hit_bytes_total Total bytes of GetReplicaList results served from the memory pool
# TYPE mem_cache_hit_bytes_total counter
mem_cache_hit_bytes_total 112270114816
# HELP file_cache_hit_bytes_total Total bytes of GetReplicaList results served from the SSD cache
# TYPE file_cache_hit_bytes_total counter
file_cache_hit_bytes_total 0
# HELP mem_cache_nums_ Current number of cached values in the memory pool
# TYPE mem_cache_nums_ gauge
mem_cache_nums_ 14728
# HELP file_cache_nums_ Current number of cached values in SSD cache
# TYPE file_cache_nums_ gauge
file_cache_nums_ 9222
"""


def _parse_hierarchy(text):
    c = PrometheusCollector("http://x")
    return {name: c._parse_counter(text, name)
            for name in c.CACHE_HIERARCHY_COUNTERS}


def _halve_flat(snap: dict) -> dict:
    """A copy of a snapshot with every FLAT counter halved (a prior case
    consumed half of the server's cumulative totals); nested sub-dicts (the
    "mooncake_master" key) are left for the caller to set."""
    return {k: (v / 2 if not isinstance(v, dict) else dict(v))
            for k, v in snap.items()}


def test_collect_cache_hierarchy_parses_and_sums_labels():
    snap = _parse_hierarchy(UCM_SAMPLE)
    # HBM hits: 648832 + 912256
    assert snap["vllm:prefix_cache_hits_total"] == pytest.approx(1561088.0)
    # shared denominator (prefix_cache_queries): summed across engines
    assert snap["vllm:prefix_cache_queries_total"] == pytest.approx(
        21048017.0 + 20964002.0)
    # external hits: scientific notation, summed
    assert snap["vllm:external_prefix_cache_hits_total"] == pytest.approx(
        17241216.0 + 16977792.0)
    # UCM lookup-hit-block counters: summed across engines, the *_created
    # / *_miss sibling lines did NOT leak in
    assert snap["ucm:cache_lookup_hit_blocks_total"] == pytest.approx(
        25371.0 + 20897.0)
    assert snap["ucm:posix_lookup_hit_blocks_total"] == pytest.approx(
        109326.0 + 111742.0)
    # Mooncake counters absent on a UCM server -> parse to 0
    assert snap["total_get_nums_"] == 0.0
    # Mooncake bare counters parse + the near-named siblings don't leak
    mcsnap = _parse_hierarchy(MOONCAKE_SAMPLE)
    assert mcsnap["total_get_nums_"] == pytest.approx(2164571.0)
    assert mcsnap["mem_cache_hit_nums_"] == pytest.approx(875387.0)
    assert mcsnap["file_cache_hit_nums_"] == pytest.approx(1289184.0)
    # the near-named sibling mem_cache_hit_bytes_total is NOT collected, so
    # it doesn't appear in the snapshot at all (KeyError), and the parser
    # for the collected counter ignores it (verified by the asserts above)
    assert "mem_cache_hit_bytes_total" not in mcsnap
    # UCM lookup-hit-block counters absent on a Mooncake server -> parse to 0
    assert mcsnap["ucm:cache_lookup_hit_blocks_total"] == 0.0


def test_cache_hit_info_formulas():
    """With a UCM connector, HBM/外部 = hits / prefix_cache_queries (the
    shared vLLM denominator, computed the SAME way on every server);
    DRAM/SSD = (lookup_hit_blocks / (cache + posix lookup_hit_blocks)) ×
    外部命中率 (the UCM lookup-block tier formula, summed across engines).
    cache_tier marks UCM as the active connector."""
    snap = _parse_hierarchy(UCM_SAMPLE)
    # before empty -> the per-case delta IS the cumulative totals
    info = cache_hit_info({}, snap)
    pq = snap["vllm:prefix_cache_queries_total"]
    ext = snap["vllm:external_prefix_cache_hits_total"]
    hbm = snap["vllm:prefix_cache_hits_total"]
    cache_hits = snap["ucm:cache_lookup_hit_blocks_total"]
    posix_hits = snap["ucm:posix_lookup_hit_blocks_total"]
    denom = cache_hits + posix_hits
    assert info["hbm_hit_rate"] == pytest.approx(hbm / pq)
    assert info["external_hit_rate"] == pytest.approx(ext / pq)
    assert info["dram_hit_rate"] == pytest.approx(
        (cache_hits / denom) * (ext / pq))
    assert info["ssd_hit_rate"] == pytest.approx(
        (posix_hits / denom) * (ext / pq))
    assert info["cache_tier"] == "ucm"
    # raw delta components carried for case_result.json
    assert info["prefix_cache_queries"] == pytest.approx(pq)
    assert info["ucm_cache_lookup_hit_blocks"] == pytest.approx(cache_hits)
    assert info["ucm_posix_lookup_hit_blocks"] == pytest.approx(posix_hits)


def test_cache_hit_info_mooncake_formulas():
    """With a Mooncake connector, DRAM/SSD use the Mooncake tier formula
    (mem/file_cache_hit_nums_ / total_get_nums_) × 外部命中率, NOT the UCM
    shard formula. HBM/外部 are still hits / prefix_cache_queries."""
    snap = _parse_hierarchy(MOONCAKE_SAMPLE)
    info = cache_hit_info({}, snap)
    pq = snap["vllm:prefix_cache_queries_total"]
    ext = snap["vllm:external_prefix_cache_hits_total"]
    hbm = snap["vllm:prefix_cache_hits_total"]
    total = snap["total_get_nums_"]
    mem = snap["mem_cache_hit_nums_"]
    file = snap["file_cache_hit_nums_"]
    assert info["hbm_hit_rate"] == pytest.approx(hbm / pq)        # 0.1
    assert info["external_hit_rate"] == pytest.approx(ext / pq)   # 0.8
    assert info["dram_hit_rate"] == pytest.approx((mem / total) * (ext / pq))
    assert info["ssd_hit_rate"] == pytest.approx((file / total) * (ext / pq))
    assert info["cache_tier"] == "mooncake"


def test_cache_hit_info_memcache_formulas():
    """With a Memcache connector, DRAM/SSD use the Memcache tier formula
    (memcache_get_hits_dram_total / (dram + ssd)) × 外部命中率, NOT the UCM
    shard or Mooncake formula. HBM/外部 are still hits / prefix_cache_queries.
    The two numerators are summed across engine labels."""
    snap = _parse_hierarchy(MEMCACHE_SAMPLE)
    info = cache_hit_info({}, snap)
    pq = snap["vllm:prefix_cache_queries_total"]
    ext = snap["vllm:external_prefix_cache_hits_total"]
    hbm = snap["vllm:prefix_cache_hits_total"]
    dram_hits = snap["memcache_get_hits_dram_total"]
    ssd_hits = snap["memcache_get_hits_ssd_total"]
    denom = dram_hits + ssd_hits
    assert info["hbm_hit_rate"] == pytest.approx(hbm / pq)
    assert info["external_hit_rate"] == pytest.approx(ext / pq)
    assert info["dram_hit_rate"] == pytest.approx(
        (dram_hits / denom) * (ext / pq))
    assert info["ssd_hit_rate"] == pytest.approx(
        (ssd_hits / denom) * (ext / pq))
    assert info["cache_tier"] == "memcache"
    # raw delta components carried for case_result.json
    assert info["memcache_get_hits_dram"] == pytest.approx(dram_hits)
    assert info["memcache_get_hits_ssd"] == pytest.approx(ssd_hits)


# --------------------------------------------------------------------------- #
# Mooncake master tier — the configured master's /metrics is the PREFERRED
# DRAM/SSD source (top-level `mooncake_master:` block; the orchestrator
# nests the master's snapshot under the "mooncake_master" snapshot key)
# --------------------------------------------------------------------------- #
def test_collect_mooncake_master_cache_parses():
    """collect_mooncake_master_cache fetches the MASTER's own /metrics and
    parses exactly the three tier counters — the near-named *_bytes_total /
    *_nums_ siblings stay out of the snapshot."""
    srv = _StubMetricsServer(MOONCAKE_MASTER_SAMPLE)
    try:
        snap = collect_mooncake_master_cache("127.0.0.1", srv.port)
    finally:
        srv.close()
    assert snap["mem_cache_hit_nums_"] == pytest.approx(9222.0)
    assert snap["file_cache_hit_nums_"] == pytest.approx(3222.0)
    # not exposed by this master version -> parses to 0 (absent counter)
    assert snap["total_get_nums_"] == 0.0
    # the near-named siblings are not collected keys at all
    assert "mem_cache_hit_bytes_total" not in snap
    assert "mem_cache_nums_" not in snap


def test_collect_mooncake_master_cache_unreachable_is_empty():
    """An unreachable master returns {} (best-effort, never raises) — the
    master tier then shows no activity and cache_hit_info falls back to
    the server-side detection."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]   # bound-then-closed = nothing listens
    assert collect_mooncake_master_cache("127.0.0.1", dead_port) == {}


def test_cache_hit_info_mooncake_master_priority():
    """A configured master (nested "mooncake_master" snapshot with activity
    this case) takes PRIORITY for DRAM/SSD — even when the server's own
    /metrics ALSO exposes the embedded Mooncake tier counters. With the
    master's total_get_nums_ present, DRAM = mem/total × 外部, cache_tier
    marks mooncake_master."""
    after = {
        "vllm:prefix_cache_hits_total": 100.0,
        "vllm:prefix_cache_queries_total": 10000.0,
        "vllm:external_prefix_cache_hits_total": 8000.0,
        # server-side Mooncake tier ALSO active — must NOT win over the master
        "total_get_nums_": 5000.0,
        "mem_cache_hit_nums_": 1000.0,
        "file_cache_hit_nums_": 2000.0,
        "mooncake_master": {"total_get_nums_": 4000.0,
                            "mem_cache_hit_nums_": 3000.0,
                            "file_cache_hit_nums_": 1000.0},
    }
    # a prior case consumed half of everything — per-case deltas only
    def halve(d):
        return {k: (halve(v) if isinstance(v, dict) else v / 2)
                for k, v in d.items()}
    before = halve(after)
    info = cache_hit_info(before, after)
    ext = 8000.0 / 10000.0
    assert info["external_hit_rate"] == pytest.approx(ext)
    # master ratios (mem 3000/4000, file 1000/4000) — NOT the embedded
    # mooncake ones (1000/5000, 2000/5000)
    assert info["dram_hit_rate"] == pytest.approx((3000 / 4000) * ext)
    assert info["ssd_hit_rate"] == pytest.approx((1000 / 4000) * ext)
    assert info["cache_tier"] == "mooncake_master"
    # master delta components carried for case_result.json
    assert info["mooncake_master_mem_cache_hit_nums"] == pytest.approx(1500.0)
    assert info["mooncake_master_file_cache_hit_nums"] == pytest.approx(500.0)
    assert info["mooncake_master_total_get_nums"] == pytest.approx(2000.0)


def test_cache_hit_info_mooncake_master_without_total():
    """A master version that exposes no total_get_nums_ (the real-world
    sample): the two hit counters' SUM is the denominator — the UCM/Memcache
    shape, DRAM+SSD then exactly partition the external hit rate."""
    snap = _parse_hierarchy(UCM_SAMPLE)
    snap["mooncake_master"] = {
        "mem_cache_hit_nums_": 7500.0,
        "file_cache_hit_nums_": 2500.0,
        # no total_get_nums_ on this master version
    }
    # a prior case consumed half the server's cumulative counters (the
    # master's own before-baseline is independent of that)
    before = _halve_flat(snap)
    before["mooncake_master"] = {"mem_cache_hit_nums_": 1500.0,
                                 "file_cache_hit_nums_": 500.0}
    info = cache_hit_info(before, snap)
    ext = info["external_hit_rate"]
    assert ext is not None
    # deltas: mem 6000, file 2000 -> denom 8000; DRAM+SSD == 外部 exactly
    assert info["dram_hit_rate"] == pytest.approx((6000 / 8000) * ext)
    assert info["ssd_hit_rate"] == pytest.approx((2000 / 8000) * ext)
    assert info["dram_hit_rate"] + info["ssd_hit_rate"] == pytest.approx(ext)
    assert info["cache_tier"] == "mooncake_master"


def test_cache_hit_info_mooncake_master_inactive_falls_back():
    """The master is configured (nested snapshot present) but showed NO
    activity this case (zero delta — e.g. unreachable master, or no
    mooncake gets) -> the tier stays inactive and DRAM/SSD fall back to
    the server-side detection (here the embedded Mooncake tier)."""
    snap = _parse_hierarchy(MOONCAKE_SAMPLE)
    snap["mooncake_master"] = {"mem_cache_hit_nums_": 9222.0,
                               "file_cache_hit_nums_": 0.0}
    before = _halve_flat(snap)
    before["mooncake_master"] = dict(snap["mooncake_master"])  # no delta
    info = cache_hit_info(before, snap)
    total = snap["total_get_nums_"] / 2
    mem = snap["mem_cache_hit_nums_"] / 2
    file = snap["file_cache_hit_nums_"] / 2
    ext = (snap["vllm:external_prefix_cache_hits_total"] / 2) \
        / (snap["vllm:prefix_cache_queries_total"] / 2)
    assert info["dram_hit_rate"] == pytest.approx((mem / total) * ext)
    assert info["ssd_hit_rate"] == pytest.approx((file / total) * ext)
    assert info["cache_tier"] == "mooncake"   # the embedded tier, not master


def test_cache_hit_info_mooncake_master_without_external_rate():
    """Master active but the server exposes no vLLM prefix-cache queries
    (e.g. a bench target with no /metrics of its own): 外部 is unmeasurable
    -> DRAM/SSD stay None (never a misleading number), while cache_tier
    still records that the master tier was the (active) source."""
    after = {"mooncake_master": {"mem_cache_hit_nums_": 9222.0,
                                 "file_cache_hit_nums_": 3222.0}}
    before = {"mooncake_master": {"mem_cache_hit_nums_": 100.0,
                                  "file_cache_hit_nums_": 22.0}}
    info = cache_hit_info(before, after)
    assert info["external_hit_rate"] is None
    assert info["dram_hit_rate"] is None
    assert info["ssd_hit_rate"] is None
    assert info["cache_tier"] == "mooncake_master"


def test_orchestrator_snapshot_wires_mooncake_master(tmp_path, monkeypatch):
    """Orchestrator wiring: run_project picks up the project's
    ``mooncake_master:`` block; _snapshot_cache_hierarchy then fetches the master's
    OWN /metrics under the nested "mooncake_master" key (ALONGSIDE the
    per-server flat counters — the master's counters are global across every
    engine connected to it, so they are never summed into the per-server
    ones), and cache_hit_info gives that tier priority for DRAM/SSD."""
    from veriflow.config import MooncakeMaster, Project, TestCase
    from veriflow.orchestrator import VeriflowOrchestrator

    srv = _StubMetricsServer(MOONCAKE_MASTER_SAMPLE)  # the master endpoint
    try:
        # the per-server /metrics: vLLM prefix counters ONLY (a
        # Mooncake-wired vLLM exposing no mooncake tier counters of its
        # own — the very gap the mooncake_master block closes)
        flat = {"vllm:prefix_cache_hits_total": 100.0,
                "vllm:prefix_cache_queries_total": 10000.0,
                "vllm:external_prefix_cache_hits_total": 8000.0}

        class _FakeServerCollector:
            def __init__(self, base_url):
                pass

            def collect_cache_hierarchy(self):
                return dict(flat)

        monkeypatch.setattr("veriflow.orchestrator.PrometheusCollector",
                            _FakeServerCollector)
        # run_project's startup guard pgreps the local node — neuter it so a
        # dev box's live vllm serve cannot abort the loop (see test_report)
        monkeypatch.setattr(
            "veriflow.orchestrator.detect_stale_serve_processes",
            lambda node: [])

        orch = VeriflowOrchestrator(None, str(tmp_path))
        case = TestCase(name="c1", model="m", test_tool="vllm_bench")
        # before run_project: no master configured -> plain flat snapshot
        snap = orch._snapshot_cache_hierarchy(case, "http://127.0.0.1:8000")
        assert "mooncake_master" not in snap

        # run_project with a mooncake_master block (the case's model is
        # undefined so the loop completes without starting any server)
        project = Project(
            name="p",
            test_cases=[TestCase(name="c1", model="ghost",
                                 test_tool="vllm_bench")],
            mooncake_master=MooncakeMaster(host="127.0.0.1",
                                           port=srv.port))
        assert len(orch.run_project(project)) == 1

        # after: the master's snapshot is nested under its own key, the
        # per-server flat counters untouched
        snap = orch._snapshot_cache_hierarchy(case, "http://127.0.0.1:8000")
        assert snap["mooncake_master"]["mem_cache_hit_nums_"] == \
            pytest.approx(9222.0)
        assert snap["mooncake_master"]["file_cache_hit_nums_"] == \
            pytest.approx(3222.0)
        assert snap["vllm:prefix_cache_queries_total"] == \
            pytest.approx(10000.0)

        # and the full pipeline: a before-snapshot (half the server's
        # counters, earlier master totals) -> the master tier wins DRAM/SSD
        # (mem delta 1000, file delta 1000, no total -> denom = their sum)
        before = _halve_flat(snap)
        before["mooncake_master"] = {"mem_cache_hit_nums_": 8222.0,
                                     "file_cache_hit_nums_": 2222.0}
        info = cache_hit_info(before, snap)
        ext = info["external_hit_rate"]
        assert info["dram_hit_rate"] == pytest.approx((1000 / 2000) * ext)
        assert info["ssd_hit_rate"] == pytest.approx((1000 / 2000) * ext)
        assert info["cache_tier"] == "mooncake_master"
    finally:
        srv.close()


def test_cache_hit_info_deltas_not_cumulative():
    """The rates are per-CASE: only the DELTA between two snapshots counts,
    not the cumulative server totals."""
    snap = _parse_hierarchy(UCM_SAMPLE)
    # simulate a prior run having consumed some of the cumulative totals
    before = {k: v * 0.5 for k, v in snap.items()}
    info = cache_hit_info(before, snap)
    # each delta is half the cumulative total; ratios are unchanged
    pq = snap["vllm:prefix_cache_queries_total"] * 0.5
    ext = snap["vllm:external_prefix_cache_hits_total"] * 0.5
    hbm = snap["vllm:prefix_cache_hits_total"] * 0.5
    assert info["hbm_hit_rate"] == pytest.approx(hbm / pq)
    assert info["external_hit_rate"] == pytest.approx(ext / pq)


def test_cache_hit_info_plain_vllm():
    """A plain vLLM (no KV connector) exposes the vLLM prefix-cache counters
    but none of the UCM shard / Mooncake tier counters -> HBM / 外部 are
    still computable (hits / prefix_cache_queries), DRAM / SSD are None
    (no connector tier was active). cache_tier is None."""
    text = """\
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0"} 40.0
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0"} 200.0
# TYPE vllm:external_prefix_cache_hits_total counter
vllm:external_prefix_cache_hits_total{engine="0"} 5.0
# no ucm: / mooncake counters at all
"""
    snap = _parse_hierarchy(text)
    info = cache_hit_info({}, snap)
    assert info["hbm_hit_rate"] == pytest.approx(40.0 / 200.0)   # 20%
    assert info["external_hit_rate"] == pytest.approx(5.0 / 200.0)  # 2.5%
    assert info["dram_hit_rate"] is None
    assert info["ssd_hit_rate"] is None
    assert info["cache_tier"] is None


def test_cache_hit_info_no_denominators_all_none():
    """The prefix_cache_queries counter is not exposed (a server that
    doesn't expose prefix-cache stats at all) -> every rate is None (report
    renders '-'), never a misleading 0%."""
    text = """\
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0"} 100.0
# NO prefix_cache_queries counter (hits without queries — artificial, but
# pins the "no denominator" path)
"""
    snap = _parse_hierarchy(text)
    info = cache_hit_info({}, snap)
    assert info["hbm_hit_rate"] is None
    assert info["external_hit_rate"] is None
    assert info["dram_hit_rate"] is None
    assert info["ssd_hit_rate"] is None
    assert info["cache_tier"] is None


def test_cache_hit_info_zero_query_is_none():
    """Counters present but this case queried no prefixes (all deltas 0)
    -> HBM/external rates None (unmeasurable, not 0%), and the dependent
    DRAM/SSD rates None too. A real 0-hits/N-queries is a computed 0.0%,
    not this path."""
    snap = _parse_hierarchy(UCM_SAMPLE)
    info = cache_hit_info(snap, snap)   # identical -> all deltas 0
    assert info["hbm_hit_rate"] is None
    assert info["external_hit_rate"] is None
    assert info["dram_hit_rate"] is None
    assert info["ssd_hit_rate"] is None
    assert info["cache_tier"] is None


def test_cache_hit_info_no_shard_counters_dram_ssd_none():
    """A server exposes the vLLM prefix-cache counters but NEITHER the UCM
    shard counters NOR the Mooncake tier counters: HBM/external are
    computable, DRAM/SSD are not (no connector tier was active)."""
    text = """\
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0"} 100.0
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0"} 1000.0
# TYPE vllm:external_prefix_cache_hits_total counter
vllm:external_prefix_cache_hits_total{engine="0"} 50.0
# no cache_load_* shard counters, no mooncake counters
"""
    snap = _parse_hierarchy(text)
    info = cache_hit_info({}, snap)
    assert info["hbm_hit_rate"] == pytest.approx(100.0 / 1000.0)
    assert info["external_hit_rate"] == pytest.approx(50.0 / 1000.0)
    assert info["dram_hit_rate"] is None
    assert info["ssd_hit_rate"] is None
    assert info["cache_tier"] is None




# --------------------------------------------------------------------------- #
# merging
# --------------------------------------------------------------------------- #
def test_merge_metric_sets_later_non_none_wins():
    a = MetricSet()
    a.set("x", 1.0)
    a.set("only_a", 5.0)
    b = MetricSet()
    b.set("x", 2.0)
    b.set("x_none", None)      # None never overrides
    merged = merge_metric_sets(a, b)
    assert merged.get("x") == 2.0
    assert merged.get("only_a") == 5.0
    assert merged.get("x_none") is None


def test_merge_metric_sets_empty():
    m = merge_metric_sets()
    assert m.metrics == {}


# --------------------------------------------------------------------------- #
# wait_for_quiescence — run-to-run residue drain between bench runs
# --------------------------------------------------------------------------- #
class _StubMetricsServer:
    """A minimal ``/metrics`` HTTP server on an ephemeral port, serving a
    MUTABLE body — stands in for a vLLM server so the quiesce wait can be
    tested without one."""

    def __init__(self, body: str):
        from http.server import BaseHTTPRequestHandler, HTTPServer

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/metrics":
                    payload = outer.body.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):   # keep test output quiet
                pass

        self.body = body
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _gauges(running=0, waiting=0) -> str:
    """Prometheus exposition text for the two scheduler gauges, with
    per-engine labels (in-process data parallelism) — values that must be
    SUMMED across the labeled lines."""
    return (
        "# HELP vllm:num_requests_running gauge\n"
        "# TYPE vllm:num_requests_running gauge\n"
        f'vllm:num_requests_running{{engine="0"}} {running / 2}\n'
        f'vllm:num_requests_running{{engine="1"}} {running / 2}\n'
        "# HELP vllm:num_requests_waiting gauge\n"
        "# TYPE vllm:num_requests_waiting gauge\n"
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'
    )


def test_wait_for_quiescence_already_quiet():
    srv = _StubMetricsServer(_gauges(running=0, waiting=0))
    try:
        assert wait_for_quiescence(srv.url, timeout=5, poll_s=0.05) is True
    finally:
        srv.close()


def test_wait_for_quiescence_waits_for_drain():
    """Server busy on the first polls (per-engine gauges summed), then
    drains — the wait returns True only after both gauges hit 0."""
    srv = _StubMetricsServer(_gauges(running=6, waiting=2))
    # flip the body to quiet after two poll intervals
    timer = threading.Timer(0.12, lambda: setattr(
        srv, "body", _gauges(running=0, waiting=0)))
    timer.start()
    try:
        assert wait_for_quiescence(srv.url, timeout=5, poll_s=0.05) is True
        assert srv.body == _gauges(running=0, waiting=0)
    finally:
        timer.join()
        srv.close()


def test_wait_for_quiescence_timeout_proceeds():
    """Still busy after the timeout: give up and PROCEED (return False) —
    the fallback must never block the run forever."""
    srv = _StubMetricsServer(_gauges(running=3, waiting=1))
    try:
        assert wait_for_quiescence(srv.url, timeout=0.2,
                                   poll_s=0.05) is False
    finally:
        srv.close()


def test_wait_for_quiescence_waiting_gauge_counts_as_busy():
    """running=0 but requests still WAITING: not quiet either (they are as
    much residue as running ones)."""
    srv = _StubMetricsServer(_gauges(running=0, waiting=4))
    try:
        assert wait_for_quiescence(srv.url, timeout=0.2,
                                   poll_s=0.05) is False
    finally:
        srv.close()


def test_wait_for_quiescence_no_gauges_proceeds():
    """A server that exposes /metrics but not the vLLM scheduler gauges
    (non-vLLM backend): proceed immediately instead of waiting out the
    timeout."""
    srv = _StubMetricsServer(
        "# some other server's metrics\nother_metric_total 42\n")
    try:
        assert wait_for_quiescence(srv.url, timeout=5, poll_s=0.05) is True
    finally:
        srv.close()


def test_wait_for_quiescence_unreachable_falls_back():
    """No server at all: poll until the timeout, then proceed (False) —
    never raise, never hang."""
    assert wait_for_quiescence("http://127.0.0.1:1", timeout=0.15,
                               poll_s=0.05) is False
