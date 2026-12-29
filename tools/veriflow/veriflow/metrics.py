"""Metrics containers, parsers, and Prometheus collector.

Consolidates everything that turns a tool's raw output (vllm bench JSON,
lm_eval results JSON, logs, Prometheus) into a flat ``MetricSet`` that
the criteria evaluator and report generator consume.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

logger = logging.getLogger(__name__)


@dataclass
class MetricSet:
    """A flat, normalized metric dict for one case.

    Keys are canonical metric names (e.g. ``output_throughput``,
    ``mean_ttft_ms``, ``acceptance_rate``). Criteria reference these.
    """

    metrics: dict = field(default_factory=dict)

    def get(self, key: str) -> Optional[float]:
        v = self.metrics.get(key)
        return None if v is None else float(v)

    def set(self, key: str, value):
        try:
            self.metrics[key] = float(value) if value is not None else None
        except (TypeError, ValueError):
            self.metrics[key] = None

    def as_dict(self) -> dict:
        return dict(self.metrics)


# Canonical metric aliases: how a criterion's `metric` name maps to the
# various keys different tools emit. The first key found wins.
METRIC_ALIASES: dict[str, list[str]] = {
    "output_throughput": ["output_throughput", "output_throughput_tok_per_s"],
    "total_throughput": ["total_token_throughput", "total_throughput"],
    "request_throughput": ["request_throughput"],
    "mean_ttft_ms": ["mean_ttft_ms"],
    "mean_tpot_ms": ["mean_tpot_ms"],
    "mean_itl_ms": ["mean_itl_ms"],
    "median_ttft_ms": ["median_ttft_ms"],
    "median_tpot_ms": ["median_tpot_ms"],
    "median_itl_ms": ["median_itl_ms"],
    "median_e2el_ms": ["median_e2el_ms"],
    # vllm bench names it mean_e2el_ms; keep the older spelling accepted.
    "mean_e2e_latency_ms": ["mean_e2e_latency_ms", "mean_e2el_ms"],
    "avg_latency_s": ["avg_latency_s"],
    "avg_input_tokens": ["avg_input_tokens"],
    "avg_output_tokens": ["avg_output_tokens"],
    "duration_s": ["duration_s"],
    "completed": ["completed"],
    "failed_requests": ["failed_requests", "failed"],
    "total_requests": ["total_requests"],
    "concurrency": ["concurrency"],
    "total_input_tokens": ["total_input_tokens"],
    "total_output_tokens": ["total_output_tokens"],
    # prefix-repeat perf (test_tool: prefix_repeat): measured prefix-cache
    # hit ratios from the server's /metrics counters (delta across a phase)
    "prefix_cache_hit_rate": ["prefix_cache_hit_rate"],
    "warmup_prefix_cache_hit_rate": ["warmup_prefix_cache_hit_rate"],
    "prefix_cache_hit_tokens": ["prefix_cache_hit_tokens"],
    "prefix_cache_queries_tokens": ["prefix_cache_queries_tokens"],
    "repeat_rate": ["repeat_rate"],
    # speculative
    "acceptance_rate": ["acceptance_rate"],
    "mean_accepted_length": ["mean_accepted_length", "accept_length"],
    # badcase regression (test_tool: badcase): aggregate pass/fail counts
    # over the replayed badcase library. pass_rate ∈ [0,1] = badcases-passed
    # / total; the case-level criterion is typically `pass_rate >= 1.0`
    # (a healthy model exhibits none of the catalogued defects).
    "pass_rate": ["pass_rate"],
    "passed": ["passed"],
    "failed": ["failed"],
    "total": ["total"],
}

# vllm bench percentile result keys — whatever percentiles the bench was
# asked for via --metric-percentiles (default "99"; "50,99" also yields the
# p50 keys). Matched keys pass through as metrics verbatim so criteria can
# reference e.g. p50_ttft_ms / p50_tpot_ms without a per-key alias.
_PERCENTILE_KEY = re.compile(r"^p\d+(?:\.\d+)?_(?:ttft|tpot|itl|e2el)_ms$")


def extract_metrics(raw: dict) -> MetricSet:
    """Extract a flat MetricSet from a tool's raw output dict.

    Handles vllm bench JSON (flat) and lm_eval/evalscope results
    (nested under ``task_results``).
    """
    ms = MetricSet()
    if not raw:
        return ms

    # 1. Flat vllm bench style fields
    for canonical, aliases in METRIC_ALIASES.items():
        for alias in aliases:
            if alias in raw and raw[alias] is not None:
                ms.set(canonical, raw[alias])
                break

    # 1b. Percentile keys (p50_ttft_ms, p99_tpot_ms, ...) pass through
    # generically — see _PERCENTILE_KEY.
    for key, value in raw.items():
        if value is not None and _PERCENTILE_KEY.match(key):
            ms.set(key, value)

    # 2. lm_eval / evalscope task_results: {"gsm8k": {"acc,0.x, ...}}
    task_results = raw.get("task_results") or raw.get("results")
    if isinstance(task_results, dict):
        for task_key, metrics in task_results.items():
            if not isinstance(metrics, dict):
                continue
            for mk, mv in metrics.items():
                if mk.startswith("alias"):
                    continue
                # canonical name: <task>.<metric>, e.g. gsm8k.acc
                ms.set(f"{task_key}.{mk}", mv)
                # also expose the metric globally for common ones
                if mk in ("acc", "acc_norm", "exact_match"):
                    ms.set("accuracy", mv)

    # 3. long_stability: worst-case (min) across iterations for each
    # canonical metric, so stability criteria check the worst iteration.
    iterations = raw.get("iterations")
    if isinstance(iterations, list) and iterations:
        per_metric: dict[str, list[float]] = {}
        for it in iterations:
            it_ms = extract_metrics(it)
            for k, v in it_ms.metrics.items():
                if v is not None:
                    per_metric.setdefault(k, []).append(v)
        # for throughput-type metrics take the min (worst case); for
        # latency-type metrics take the max (worst case).
        for k, vals in per_metric.items():
            if not vals:
                continue
            if "ttft" in k or "tpot" in k or "latency" in k:
                ms.set(k, max(vals))
            else:
                ms.set(k, min(vals))

    return ms


class PrometheusCollector:
    """Collect speculative + perf metrics from vLLM /metrics endpoint."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")
        self.metrics_url = f"{self.base_url}/metrics"

    def fetch(self) -> str:
        try:
            resp = requests.get(self.metrics_url, timeout=10)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning("Failed to fetch Prometheus metrics: %s", exc)
            return ""

    @staticmethod
    def _parse_counter(text: str, name: str) -> float:
        pattern = rf"^{re.escape(name)}(?:_total)?(?:{{[^}}]*}})?\s+([\d.eE+\-]+)"
        total = 0.0
        for m in re.finditer(pattern, text, re.MULTILINE):
            total += float(m.group(1))
        return total

    def collect_spec_metrics(self) -> MetricSet:
        ms = MetricSet()
        text = self.fetch()
        if not text:
            return ms
        num_drafts = self._parse_counter(text, "vllm:spec_decode_num_drafts")
        num_draft_tokens = self._parse_counter(text, "vllm:spec_decode_num_draft_tokens")
        num_accepted = self._parse_counter(text, "vllm:spec_decode_num_accepted_tokens")
        if num_drafts > 0:
            ms.set("num_drafts", num_drafts)
            ms.set("num_draft_tokens", num_draft_tokens)
            ms.set("num_accepted_tokens", num_accepted)
            ms.set("acceptance_rate",
                   num_accepted / num_draft_tokens if num_draft_tokens else 0)
            ms.set("mean_accepted_length",
                   1 + (num_accepted / num_drafts) if num_drafts else 0)
        return ms

    # prefix-cache counters exposed by vLLM (values summed over all
    # engine/label combinations — with in-process data parallelism each
    # engine contributes a labeled line to the same /metrics).
    PREFIX_CACHE_COUNTERS = (
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total",
    )

    def collect_prefix_cache(self) -> dict:
        """Snapshot the prefix-cache counters: ``{counter_name: value}``.

        Values are cumulative server totals. The prefix-repeat runner
        snapshots before/after each phase and derives the deltas — the hit
        rate of a phase is ``hits_delta / queries_delta`` (see
        :func:`prefix_cache_hit_info`).
        """
        text = self.fetch()
        if not text:
            return {}
        return {name: self._parse_counter(text, name)
                for name in self.PREFIX_CACHE_COUNTERS}

    # Cache-hierarchy counters — cumulative server totals, summed over all
    # engine/worker labels (in-process data parallelism contributes one
    # labeled line each). Four families:
    #
    # * vLLM prefix-cache counters (CORE vLLM — always present, whether or
    #   not a KV connector is attached): the shared denominator
    #   ``prefix_cache_queries_total`` for HBM/外部, plus the two hit
    #   numerators.
    # * UCM connector lookup-block tier (``ucm:cache_lookup_hit_blocks_total``
    #   + ``ucm:posix_lookup_hit_blocks_total`` — present only with a UCM
    #   connector): the DRAM/SSD numerators, summed across engine labels,
    #   sharing their SUM as the denominator.
    # * Mooncake connector tier (``*_get_nums_`` / ``*_cache_hit_nums_`` —
    #   present only with a Mooncake connector): the Mooncake DRAM/SSD
    #   numerators + their shared denominator ``total_get_nums_``.
    # * Memcache connector tier (``memcache_get_hits_dram_total`` /
    #   ``memcache_get_hits_ssd_total`` — present only with a Memcache
    #   connector): the two DRAM/SSD hit numerators, sharing their SUM as
    #   the denominator (same shape as the UCM lookup-block tier).
    #
    # NB a fifth source, the Mooncake MASTER service's own /metrics
    # (MOONCAKE_MASTER_COUNTERS, fetched by the orchestrator separately via
    # collect_mooncake_master_cache and nested under the "mooncake_master"
    # snapshot key), is NOT in this tuple. Which tier's DRAM/SSD formula
    # applies is decided per case by which tier exposed a nonzero delta —
    # the master tier first (see :func:`cache_hit_info`).
    CACHE_HIERARCHY_COUNTERS = (
        # vLLM prefix-cache (always present) — HBM / 外部 numerators + the
        # shared denominator.
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total",
        # UCM connector lookup-block tier (UCM only) — DRAM/SSD numerators
        # sharing their SUM as denominator: cache_lookup_hit_blocks (DRAM)
        # + posix_lookup_hit_blocks (SSD/Posix). Each is summed over all
        # engine labels (in-process data parallelism → one line per engine).
        "ucm:cache_lookup_hit_blocks_total",
        "ucm:posix_lookup_hit_blocks_total",
        # Mooncake connector tier (Mooncake only) — DRAM/SSD numerators +
        # the shared denom (bare names, trailing underscore, no prefix).
        "total_get_nums_",
        "mem_cache_hit_nums_",
        "file_cache_hit_nums_",
        # Memcache connector tier (Memcache only) — DRAM/SSD hit numerators
        # sharing their SUM as denominator (dram + ssd). Each summed over
        # all engine labels.
        "memcache_get_hits_dram_total",
        "memcache_get_hits_ssd_total",
    )

    def collect_cache_hierarchy(self) -> dict:
        """Snapshot the cache-hierarchy counters (all four families — see
        :attr:`CACHE_HIERARCHY_COUNTERS`).

        Returns ``{counter_name: value}`` (cumulative server totals, summed
        over all engine/worker labels). Empty when the server exposes no
        ``/metrics``. The per-case hit rates come from the DELTA between two
        snapshots (see :func:`cache_hit_info`) — snapshotting before
        each case's test is the per-case "reset" (vLLM counters cannot be
        reset over the API, so the before-snapshot IS the reset baseline).
        """
        text = self.fetch()
        if not text:
            return {}
        return {name: self._parse_counter(text, name)
                for name in self.CACHE_HIERARCHY_COUNTERS}


def collect_cache_hierarchy_many(endpoints) -> dict:
    """Snapshot the cache-hierarchy counters summed across many endpoints.

    For a PD-disaggregation server started OUTSIDE veriflow, the prefill
    role is fanned across several vLLM engine processes — each on its own
    port, each exposing ONLY that engine's counters on ``/metrics`` (the
    bench target is a proxy that exposes none). To get a server-wide
    prefix-cache hit rate, veriflow fetches ``/metrics`` from every
    prefiller ``(host, port)`` and sums the counters by name into one
    equivalent snapshot — the same sum :meth:`collect_cache_hierarchy` already
    does across in-process engine labels, here spread across ports.

    A failed/unreachable endpoint contributes 0 (its fetch already warns
    via :meth:`PrometheusCollector.fetch`) — best-effort, never raises.
    Decode engines are NOT in ``endpoints`` (the caller filters them out:
    their prefix-cache counters are irrelevant to the prefill hit rate).
    """
    total: dict = {}
    for ep in endpoints:
        host, port = ep
        snap = PrometheusCollector(f"http://{host}:{port}").collect_cache_hierarchy()
        for name, val in snap.items():
            total[name] = total.get(name, 0.0) + float(val)
    return total


# Mooncake-master tier counters — from the MASTER service's own ``/metrics``
# (a separate metrics source from the vLLM server's; see
# :func:`collect_mooncake_master_cache`). The master exposes the two
# GetReplicaList hit numerators (``mem_cache_hit_nums_`` = DRAM pool,
# ``file_cache_hit_nums_`` = SSD cache); ``total_get_nums_`` (the total calls)
# appears only on some master versions — it is collected when present and
# serves as the denominator then, otherwise the two hit counters' sum does
# (the UCM/Memcache shape, DRAM+SSD then exactly partition the external hit
# rate). The near-named siblings (``*_bytes_total`` / ``*_nums_`` gauges) are
# NOT collected — the parser's exact-name match already excludes them.
MOONCAKE_MASTER_COUNTERS = (
    "total_get_nums_",
    "mem_cache_hit_nums_",
    "file_cache_hit_nums_",
)


def collect_mooncake_master_cache(host, port) -> dict:
    """Snapshot the Mooncake master's GetReplicaList hit counters.

    Returns ``{counter_name: value}`` (cumulative master totals) for
    :data:`MOONCAKE_MASTER_COUNTERS` — fetched from the master's own
    ``/metrics`` (``http://host:port/metrics``), not the vLLM server's. A
    configured project plugs this in via the top-level ``mooncake_master:``
    block: the per-case DRAM/SSD prefix-cache hit rates then come
    PREFERENTIALLY from the master's before/after delta (many vLLM builds
    expose no Mooncake tier counters on their own ``/metrics``). The master
    is a global service — the delta covers every engine connected to it
    during the case window.

    Best-effort, never raises: an unreachable master returns ``{}`` (the
    underlying fetch already warns) — the master tier then shows no
    activity and the DRAM/SSD rates fall back to the server-side detection
    (see :func:`cache_hit_info`).
    """
    collector = PrometheusCollector(f"http://{host}:{port}")
    text = collector.fetch()
    if not text:
        return {}
    return {name: collector._parse_counter(text, name)
            for name in MOONCAKE_MASTER_COUNTERS}


def prefix_cache_hit_info(before: dict, after: dict) -> dict:
    """Prefix-cache hit deltas between two /metrics snapshots.

    Returns ``{"hits": h, "queries": q, "hit_rate": h/q or None,
    "external_hits": ..., "external_queries": ..., "external_hit_rate":
    ...}`` — rate is None when no queries were counted (e.g. the server
    doesn't expose the counters or the phase ran no requests).
    """
    def delta(name):
        return max(0.0, float(after.get(name, 0.0)) - float(before.get(name, 0.0)))

    hits = delta("vllm:prefix_cache_hits_total")
    queries = delta("vllm:prefix_cache_queries_total")
    ext_hits = delta("vllm:external_prefix_cache_hits_total")
    ext_queries = delta("vllm:external_prefix_cache_queries_total")
    return {
        "hits": hits,
        "queries": queries,
        "hit_rate": (hits / queries) if queries > 0 else None,
        "external_hits": ext_hits,
        "external_queries": ext_queries,
        "external_hit_rate": (ext_hits / ext_queries) if ext_queries > 0 else None,
    }


def cache_hit_info(before: dict, after: dict) -> dict:
    """Per-case cache-hierarchy hit rates from two ``/metrics`` snapshots
    (deltas of the cumulative counters — snapshotting before each case's
    test is the per-case "reset"; see
    :meth:`PrometheusCollector.collect_cache_hierarchy`).

    **HBM / 外部 — computed the SAME way on every server** (the denominator
    is a core vLLM prefix-cache counter, present whether or not a KV
    connector is attached):

    * **HBM命中率**  = ``prefix_cache_hits / prefix_cache_queries``
    * **外部命中率** = ``external_prefix_cache_hits / prefix_cache_queries``

    They share one denominator, so HBM + 外部 are complementary shares of all
    prefix-cache queries (HBM-resident hits vs. connector/descended hits).

    **DRAM / SSD — the shard/get tier stats are connector-specific**, so the
    formula depends on which KV connector the server is wired to. The active
    connector is detected by which family of tier counters exposed a nonzero
    delta this case (only the connector actually in use emits them):

    * **Mooncake master** (PRIORITY — the snapshots carry a
      ``mooncake_master`` sub-dict, set by the orchestrator when the project
      configures the top-level ``mooncake_master:`` block, and its delta
      shows activity): same counters as the Mooncake connector tier, but
      fetched from the MASTER service's own ``/metrics``
      (:func:`collect_mooncake_master_cache`) — many vLLM builds expose no
      Mooncake tier counters on their own ``/metrics``, so when a master is
      configured its numbers win:
        DRAM = ``mem_cache_hit_nums_ / total_get_nums_`` (when the master
               exposes ``total_get_nums_``; else the two hit counters' SUM
               — the UCM/Memcache shape, DRAM+SSD then exactly partition
               外部) × 外部命中率
        SSD  = ``file_cache_hit_nums_ / total_get_nums_`` × 外部命中率
    * **UCM connector** (``ucm:cache_lookup_hit_blocks_total`` /
      ``ucm:posix_lookup_hit_blocks_total`` counters present — each summed
      across all engine labels):
        DRAM = ``cache_lookup_hit_blocks / (cache_lookup_hit_blocks + posix_lookup_hit_blocks)`` × 外部命中率
        SSD  = ``posix_lookup_hit_blocks  / (cache_lookup_hit_blocks + posix_lookup_hit_blocks)`` × 外部命中率
    * **Mooncake connector** (``total_get_nums_`` / ``mem_cache_hit_nums_`` /
      ``file_cache_hit_nums_`` counters present):
        DRAM = ``mem_cache_hit_nums_ / total_get_nums_`` × 外部命中率
        SSD  = ``file_cache_hit_nums_ / total_get_nums_`` × 外部命中率
    * **Memcache connector** (``memcache_get_hits_dram_total`` /
      ``memcache_get_hits_ssd_total`` counters present — each summed across
      all engine labels):
        DRAM = ``memcache_get_hits_dram_total / (memcache_get_hits_dram_total + memcache_get_hits_ssd_total)`` × 外部命中率
        SSD  = ``memcache_get_hits_ssd_total / (memcache_get_hits_dram_total + memcache_get_hits_ssd_total)`` × 外部命中率

    A rate is ``None`` (-> report renders '-') when its denominator delta is
    0 (the counter is absent on this server, OR this case had no activity of
    that kind) — a genuinely unmeasurable case, never a misleading 0% (a real
    0 hits / N queries is a computed ``0.0%``, not '-').
    """
    def delta(name):
        return max(0.0, float(after.get(name, 0.0))
                   - float(before.get(name, 0.0)))

    # Mooncake-master tier: the orchestrator nests the master's own snapshot
    # under the "mooncake_master" key when the project configures one (see
    # collect_mooncake_master_cache). Its delta is taken from the nested
    # dicts, not the flat counters — the master's counters are GLOBAL across
    # every engine connected to it, distinct from this server's own numbers.
    def master_delta(name):
        mb = before.get("mooncake_master") or {}
        ma = after.get("mooncake_master") or {}
        return max(0.0, float(ma.get(name, 0.0)) - float(mb.get(name, 0.0)))

    hbm_hits = delta("vllm:prefix_cache_hits_total")
    ext_hits = delta("vllm:external_prefix_cache_hits_total")
    prefix_queries = delta("vllm:prefix_cache_queries_total")

    # HBM / 外部 — always prefix_cache_queries as the shared denominator.
    hbm_rate = (hbm_hits / prefix_queries) if prefix_queries > 0 else None
    ext_rate = (ext_hits / prefix_queries) if prefix_queries > 0 else None

    # Mooncake-master tier (PRIORITY when configured and active — see the
    # docstring). Denominator: the explicit total_get_nums_ delta when the
    # master exposes it, else the two hit numerators' sum (the
    # UCM/Memcache shape).
    mst_mem = master_delta("mem_cache_hit_nums_")
    mst_file = master_delta("file_cache_hit_nums_")
    mst_gets = master_delta("total_get_nums_")
    mst_denom = mst_gets if mst_gets > 0 else (mst_mem + mst_file)
    mst_dram_ratio = (mst_mem / mst_denom) if mst_denom > 0 else None
    mst_ssd_ratio = (mst_file / mst_denom) if mst_denom > 0 else None

    # UCM lookup-block tier (cache_lookup_hit_blocks / posix_lookup_hit_blocks;
    # present only with a UCM connector, each summed across engine labels).
    # The two numerators share their SUM as denominator — DRAM is the
    # cache-stage hit share, SSD is the Posix-stage hit share. A nonzero
    # sum delta this case => UCM active.
    ucm_dram_hits = delta("ucm:cache_lookup_hit_blocks_total")
    ucm_ssd_hits = delta("ucm:posix_lookup_hit_blocks_total")
    ucm_total = ucm_dram_hits + ucm_ssd_hits
    ucm_dram_ratio = (ucm_dram_hits / ucm_total) if ucm_total > 0 else None
    ucm_ssd_ratio = (ucm_ssd_hits / ucm_total) if ucm_total > 0 else None

    # Mooncake tier (total_get_nums_ / mem_cache_hit_nums_ /
    # file_cache_hit_nums_; present only with a Mooncake connector).
    mc_total = delta("total_get_nums_")
    mc_mem = delta("mem_cache_hit_nums_")
    mc_file = delta("file_cache_hit_nums_")
    mc_dram_ratio = (mc_mem / mc_total) if mc_total > 0 else None
    mc_ssd_ratio = (mc_file / mc_total) if mc_total > 0 else None

    # Memcache tier (memcache_get_hits_dram_total /
    # memcache_get_hits_ssd_total; present only with a Memcache connector,
    # each summed across engine labels). The two numerators share their SUM
    # as denominator — same shape as the UCM lookup-block tier.
    mm_dram_hits = delta("memcache_get_hits_dram_total")
    mm_ssd_hits = delta("memcache_get_hits_ssd_total")
    mm_total = mm_dram_hits + mm_ssd_hits
    mm_dram_ratio = (mm_dram_hits / mm_total) if mm_total > 0 else None
    mm_ssd_ratio = (mm_ssd_hits / mm_total) if mm_total > 0 else None

    # DRAM / SSD: the Mooncake-master tier when a configured master showed
    # activity this case (its numbers are the whole point of the
    # `mooncake_master:` block — the server side often exposes nothing),
    # else UCM if the UCM shard tier was active, else the Memcache formula
    # if Memcache was active, else the Mooncake formula if Mooncake was
    # active, else unmeasurable. All scale the tier's hit ratio by the
    # external rate — the share of prefix queries that descended past HBM
    # into the connector cache. Requires the external rate to be measurable
    # (prefix_queries > 0).
    mst_active = mst_dram_ratio is not None or mst_ssd_ratio is not None
    ucm_active = ucm_dram_ratio is not None or ucm_ssd_ratio is not None
    mc_active = mc_dram_ratio is not None or mc_ssd_ratio is not None
    mm_active = mm_dram_ratio is not None or mm_ssd_ratio is not None
    if mst_active:
        dram_ratio, ssd_ratio, cache_tier = mst_dram_ratio, mst_ssd_ratio, \
            "mooncake_master"
    elif ucm_active:
        dram_ratio, ssd_ratio, cache_tier = ucm_dram_ratio, ucm_ssd_ratio, "ucm"
    elif mm_active:
        dram_ratio, ssd_ratio, cache_tier = mm_dram_ratio, mm_ssd_ratio, "memcache"
    elif mc_active:
        dram_ratio, ssd_ratio, cache_tier = mc_dram_ratio, mc_ssd_ratio, "mooncake"
    else:
        dram_ratio = ssd_ratio = None
        cache_tier = None
    if ext_rate is None:
        dram_rate = ssd_rate = None
    else:
        dram_rate = (dram_ratio * ext_rate) if dram_ratio is not None else None
        ssd_rate = (ssd_ratio * ext_rate) if ssd_ratio is not None else None

    return {
        "hbm_hit_rate": hbm_rate,
        "external_hit_rate": ext_rate,
        "dram_hit_rate": dram_rate,
        "ssd_hit_rate": ssd_rate,
        # which connector tier the DRAM/SSD rates came from (None = none
        # active; "mooncake_master" = the configured master's /metrics).
        "cache_tier": cache_tier,
        # raw delta components (for case_result.json / debugging)
        "hbm_hits": hbm_hits,
        "external_hits": ext_hits,
        "prefix_cache_queries": prefix_queries,
        "ucm_cache_lookup_hit_blocks": ucm_dram_hits,
        "ucm_posix_lookup_hit_blocks": ucm_ssd_hits,
        "mooncake_total_get_nums": mc_total,
        "mooncake_mem_cache_hit_nums": mc_mem,
        "mooncake_file_cache_hit_nums": mc_file,
        "mooncake_master_total_get_nums": mst_gets,
        "mooncake_master_mem_cache_hit_nums": mst_mem,
        "mooncake_master_file_cache_hit_nums": mst_file,
        "memcache_get_hits_dram": mm_dram_hits,
        "memcache_get_hits_ssd": mm_ssd_hits,
    }


# --------------------------------------------------------------------------- #
# Run-to-run residue: wait for the server to drain between bench runs
# --------------------------------------------------------------------------- #
# vLLM scheduler-state gauges (vllm/v1/metrics/loggers.py). Values are summed
# across engine labels — with in-process data parallelism every engine
# contributes its own labeled line to /metrics, and the server is only quiet
# when ALL engines are.
_QUIESCE_GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting")

# Default drain-wait budget (seconds). A timed-out/killed bench can leave a
# full run's worth of requests queued server-side; they need minutes to drain.
# This is a fallback, not a delay: the wait ends the moment the gauges hit 0.
QUIESCE_TIMEOUT_S = 900.0


def wait_for_quiescence(base_url: str, timeout: float = QUIESCE_TIMEOUT_S,
                        poll_s: float = 5.0) -> bool:
    """Wait until the server has no running/waiting requests left.

    Between back-to-back bench runs (rate-tune probes, the final test after
    tuning) the server can still be chewing through the PREVIOUS run's
    requests — typically after a bench was killed by ``tool_timeout`` mid
    overload, so its requests never drained. Starting the next run while
    ``vllm:num_requests_running`` / ``vllm:num_requests_waiting`` are nonzero
    makes it inherit that queue and its latency numbers are polluted (the
    next probe / final test looks far worse than the server really is).

    Polls ``/metrics`` until both gauges (summed over engine labels) are 0.
    Best-effort with a timeout fallback, never raises:

    - gauges not exposed by this server → proceed immediately (``True``);
    - still busy after ``timeout`` seconds → log a loud warning and proceed
      (``False``) — the run goes ahead, as before this helper existed;
    - /metrics unreachable → keep polling until the timeout (the server may
      be mid-restart), then proceed with a warning.

    Returns whether the server was confirmed quiet.
    """
    collector = PrometheusCollector(base_url)
    deadline = time.monotonic() + timeout
    waited = 0.0
    while True:
        text = collector.fetch()
        if text:
            busy = {g: collector._parse_counter(text, g)
                    for g in _QUIESCE_GAUGES}
            if any(v > 0 for v in busy.values()):
                logger.info("Server still draining (waited %.0fs): %s — "
                            "residue from a previous run", waited,
                            ", ".join(f"{g}={v:g}" for g, v in busy.items()))
            elif waited > 0:
                logger.info("Server quiet after %.0fs (running=0, waiting=0)",
                            waited)
                return True
            else:
                logger.debug("Server quiet (running=0, waiting=0)")
                return True
        if time.monotonic() >= deadline:
            logger.warning(
                "Server did not drain within %.0fs (running/waiting requests "
                "still pending, or /metrics unreachable) — proceeding anyway; "
                "this run's metrics may be polluted by the residue",
                timeout)
            return False
        time.sleep(poll_s)
        waited += poll_s


def wait_for_quiescence_many(endpoints, timeout: float = QUIESCE_TIMEOUT_S,
                             poll_s: float = 5.0) -> bool:
    """Wait until NO prefiller engine has running/waiting requests left.

    Multi-endpoint variant of :func:`wait_for_quiescence` for a PD
    external server: the prefill role is fanned across several vLLM
    engine processes, each on its own port with its own
    ``vllm:num_requests_{running,waiting}`` gauges. The server is only
    quiet when ALL of them are 0 — summed across endpoints the same way
    :func:`collect_cache_hierarchy_many` sums the counters. Decode engines are
    NOT polled (the caller passes only prefiller endpoints). Best-effort
    with a timeout fallback, never raises — same semantics as the
    single-URL variant. Returns whether every endpoint was confirmed
    quiet.
    """
    collectors = [PrometheusCollector(f"http://{host}:{port}")
                 for host, port in endpoints]
    deadline = time.monotonic() + timeout
    waited = 0.0
    while True:
        busy = {g: 0.0 for g in _QUIESCE_GAUGES}
        got_any = False
        for c in collectors:
            text = c.fetch()
            if not text:
                continue
            got_any = True
            for g in _QUIESCE_GAUGES:
                busy[g] += c._parse_counter(text, g)
        if got_any:
            if any(v > 0 for v in busy.values()):
                logger.info("Prefillers still draining (waited %.0fs): %s "
                            "— residue from a previous run", waited,
                            ", ".join(f"{g}={v:g}" for g, v in busy.items()))
            elif waited > 0:
                logger.info("Prefillers quiet after %.0fs (running=0, "
                            "waiting=0 across all engines)", waited)
                return True
            else:
                logger.debug("Prefillers quiet (all engines running=0, "
                             "waiting=0)")
                return True
        if time.monotonic() >= deadline:
            logger.warning(
                "Prefillers did not drain within %.0fs (running/waiting "
                "requests still pending, or /metrics unreachable on some "
                "engine) — proceeding anyway; this run's metrics may be "
                "polluted by the residue", timeout)
            return False
        time.sleep(poll_s)
        waited += poll_s


def merge_metric_sets(*sets: MetricSet) -> MetricSet:
    """Merge several MetricSets; later non-None values win per key."""
    out = MetricSet()
    for s in sets:
        for k, v in s.metrics.items():
            if v is not None:
                out.set(k, v)
    return out
