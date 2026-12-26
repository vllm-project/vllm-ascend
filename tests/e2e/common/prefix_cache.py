import argparse
import csv
import json
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families

from tools.spec_decode_metrics import fetch_metrics

_ACCURACY_SUMS = ((2, 3), (3, 6), (1, 7), (2, 4), (3, 4), (6, 7))
_LEADING_INT_RE = re.compile(r"\s*(-?\d+)\b")
_REFERENCE_TOKENS = 8
_SPEC_WARM_TOKENS = 32
_ACCURACY_OUTPUT_TOKENS = 4

PREFIX_CACHE_ARG_KEYS = frozenset(
    {
        "prefix_tokens",
        "spec_tokens",
        "dp_rank",
        "min_cache_hit_ratio",
        "accuracy_min_correct",
        "accuracy_max_warm_drop",
    }
)


@dataclass(frozen=True)
class _CompletionResult:
    token_ids: list[int]
    cached_tokens: int
    text: str


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_probe_params(
    *,
    prefix_tokens: int,
    spec_tokens: int,
    dp_rank: int | None,
    min_cache_hit_ratio: float,
    accuracy_min_correct: int | None,
    accuracy_max_warm_drop: int,
) -> int:
    if not _is_strict_int(prefix_tokens) or prefix_tokens <= 0:
        raise ValueError(f"prefix_tokens must be a positive integer, got {prefix_tokens!r}")
    if not _is_strict_int(spec_tokens) or spec_tokens < 0:
        raise ValueError(f"spec_tokens must be a nonnegative integer, got {spec_tokens!r}")
    if dp_rank is not None and (not _is_strict_int(dp_rank) or dp_rank < 0):
        raise ValueError(f"dp_rank must be a nonnegative integer or None, got {dp_rank!r}")
    if (
        isinstance(min_cache_hit_ratio, bool)
        or not isinstance(min_cache_hit_ratio, (int, float))
        or not (0 <= min_cache_hit_ratio <= 1)
    ):
        raise ValueError(f"min_cache_hit_ratio must be between 0 and 1, got {min_cache_hit_ratio!r}")
    if accuracy_min_correct is not None:
        total = len(_ACCURACY_SUMS)
        if not _is_strict_int(accuracy_min_correct) or not (1 <= accuracy_min_correct <= total):
            raise ValueError(f"accuracy_min_correct must be between 1 and {total}, got {accuracy_min_correct!r}")
    if not _is_strict_int(accuracy_max_warm_drop) or accuracy_max_warm_drop < 0:
        raise ValueError(f"accuracy_max_warm_drop must be a nonnegative integer, got {accuracy_max_warm_drop!r}")
    return max(1, ceil(prefix_tokens * min_cache_hit_ratio))


def validate_prefix_cache_args(args: Any) -> None:
    """Validate YAML prefix_cache_args before starting a server."""
    if not isinstance(args, dict):
        raise TypeError("prefix_cache_args must be a mapping")
    unknown = sorted(set(args) - PREFIX_CACHE_ARG_KEYS)
    if unknown:
        raise ValueError(f"Unknown prefix_cache_args keys: {unknown}")
    _validate_probe_params(
        prefix_tokens=args.get("prefix_tokens", 4096),
        spec_tokens=args.get("spec_tokens", 0),
        dp_rank=args.get("dp_rank"),
        min_cache_hit_ratio=args.get("min_cache_hit_ratio", 0.0),
        accuracy_min_correct=args.get("accuracy_min_correct"),
        accuracy_max_warm_drop=args.get("accuracy_max_warm_drop", 0),
    )


class _APCProbeClient:
    """Thin HTTP client reusing a requests.Session for APC probe calls."""

    def __init__(self, server: Any, model: str, session: requests.Session, dp_rank: int | None = None) -> None:
        self._server = server
        self._model = model
        self._session = session
        self._headers = {"X-data-parallel-rank": str(dp_rank)} if dp_rank is not None else {}

    def tokenize(self, prompt: str) -> list[int]:
        response = self._session.post(
            self._server.url_for("tokenize"),
            json={"model": self._model, "prompt": prompt, "add_special_tokens": False},
            timeout=60,
        )
        response.raise_for_status()
        tokens = response.json()["tokens"]
        assert tokens, f"Tokenizer returned no tokens for {prompt!r}"
        return tokens

    def complete(
        self,
        prompt: list[int],
        cache_salt: str,
        output_tokens: int = 1,
        *,
        ignore_eos: bool = True,
    ) -> _CompletionResult:
        response = self._session.post(
            self._server.url_for("v1", "completions"),
            headers=self._headers,
            json={
                "model": self._model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": output_tokens,
                "ignore_eos": ignore_eos,
                "return_token_ids": True,
                "cache_salt": cache_salt,
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        token_ids = choice["token_ids"]
        assert token_ids, "APC probe produced no output tokens"
        details = data["usage"]["prompt_tokens_details"]
        assert details is not None and details.get("cached_tokens") is not None, "Missing APC token details"
        return _CompletionResult(
            token_ids=token_ids,
            cached_tokens=details["cached_tokens"],
            text=choice["text"],
        )


def _assert_shared_prefix_hit(hits: int, min_hits: int, prefix_tokens: int) -> None:
    assert min_hits <= hits <= prefix_tokens, (
        f"Expected reuse of {min_hits} to {prefix_tokens} shared prefix tokens, got {hits}"
    )


def _extract_leading_int(text: str) -> str | None:
    match = _LEADING_INT_RE.match(text)
    return match.group(1) if match else None


def _read_spec_decode_counters(server: Any, spec_tokens: int) -> tuple[int, int]:
    """Parse Prometheus /metrics and return (num_drafts, total_accepted_tokens)."""
    num_drafts = 0.0
    total_accepted = 0.0
    for family in text_string_to_metric_families(fetch_metrics(server)):
        if family.name == "vllm:spec_decode_num_drafts":
            num_drafts += sum(sample.value for sample in family.samples)
        elif family.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            for sample in family.samples:
                pos = int(sample.labels["position"])
                if 0 <= pos < spec_tokens:
                    total_accepted += sample.value
    return int(num_drafts), int(total_accepted)


def _check_reuse_and_spec_decode(
    client: _APCProbeClient,
    server: Any,
    prefix: list[int],
    salt: str,
    *,
    prefix_tokens: int,
    min_hits: int,
    spec_tokens: int,
) -> None:
    primer = prefix + client.tokenize("\nThe library closes at")
    probe = prefix + client.tokenize("\nCount the numbers in order: 1, 2, 3, 4, 5,")

    primer_res = client.complete(primer, salt)
    assert primer_res.cached_tokens == 0, f"Isolated prefix unexpectedly hit {primer_res.cached_tokens} cached tokens"

    baseline = _read_spec_decode_counters(server, spec_tokens) if spec_tokens else None
    warm_output_tokens = _SPEC_WARM_TOKENS if spec_tokens else _REFERENCE_TOKENS
    warm_res = client.complete(probe, salt, output_tokens=warm_output_tokens)
    _assert_shared_prefix_hit(warm_res.cached_tokens, min_hits, prefix_tokens)

    spec_summary = ""
    if baseline is not None:
        base_drafts, base_accepted = baseline
        drafts, accepted = _read_spec_decode_counters(server, spec_tokens)
        assert drafts > base_drafts, (
            f"The warm APC request did not produce any speculative drafts (before={base_drafts}, after={drafts})"
        )
        assert accepted > base_accepted, (
            f"The warm APC request did not accept any speculative tokens "
            f"(before={base_accepted}, after={accepted}, drafts_delta={drafts - base_drafts})"
        )
        spec_summary = f", spec_drafts_delta={drafts - base_drafts}, spec_accepted_delta={accepted - base_accepted}"

    repeat_res = client.complete(probe, salt, output_tokens=_REFERENCE_TOKENS)
    assert repeat_res.cached_tokens >= warm_res.cached_tokens, (
        f"Repeat regressed from {warm_res.cached_tokens} to {repeat_res.cached_tokens} cached tokens"
    )
    reference_res = client.complete(probe, uuid4().hex, output_tokens=_REFERENCE_TOKENS)
    assert reference_res.cached_tokens == 0, (
        f"Cold reference unexpectedly hit {reference_res.cached_tokens} cached tokens"
    )
    assert len(reference_res.token_ids) == _REFERENCE_TOKENS, (
        f"Expected {_REFERENCE_TOKENS} cold output tokens, got {len(reference_res.token_ids)}"
    )
    assert warm_res.token_ids[:_REFERENCE_TOKENS] == repeat_res.token_ids == reference_res.token_ids, (
        f"Greedy output changed with cache state: warm={warm_res.token_ids[:_REFERENCE_TOKENS]}, "
        f"repeat={repeat_res.token_ids}, cold={reference_res.token_ids}"
    )
    print(
        f"APC probe: shared={prefix_tokens}, cold={primer_res.cached_tokens}, "
        f"warm={warm_res.cached_tokens}, repeat={repeat_res.cached_tokens}, "
        f"reference={reference_res.cached_tokens}{spec_summary}"
    )


def _check_paired_accuracy(
    client: _APCProbeClient,
    prefix: list[int],
    salt: str,
    *,
    prefix_tokens: int,
    min_hits: int,
    accuracy_min_correct: int,
    accuracy_max_warm_drop: int,
) -> None:
    total = len(_ACCURACY_SUMS)
    cold_correct = 0
    warm_correct = 0
    failures: list[str] = []
    for left, right in _ACCURACY_SUMS:
        question = (
            "\nComplete the arithmetic equations with the sum as a number.\n"
            "1 + 2 = 3\n4 + 5 = 9\n7 + 8 = 15\n"
            f"{left} + {right} ="
        )
        prompt = prefix + client.tokenize(question)
        # Run warm before cold so each iteration refreshes the shared prefix in LRU
        # instead of stacking two cold requests right after the cold reference.
        warm_res = client.complete(prompt, salt, output_tokens=_ACCURACY_OUTPUT_TOKENS, ignore_eos=False)
        cold_res = client.complete(prompt, uuid4().hex, output_tokens=_ACCURACY_OUTPUT_TOKENS, ignore_eos=False)
        _assert_shared_prefix_hit(warm_res.cached_tokens, min_hits, prefix_tokens)
        assert cold_res.cached_tokens == 0, (
            f"Cold accuracy request unexpectedly hit {cold_res.cached_tokens} cached tokens"
        )
        expected = str(left + right)
        cold_ok = _extract_leading_int(cold_res.text) == expected
        warm_ok = _extract_leading_int(warm_res.text) == expected
        if cold_ok:
            cold_correct += 1
        if warm_ok:
            warm_correct += 1
        if not (cold_ok and warm_ok):
            failures.append(f"{left}+{right}={expected} (cold={cold_res.text!r}, warm={warm_res.text!r})")

    scores = f"cold={cold_correct}/{total}, warm={warm_correct}/{total}"
    details = f"; mismatches: {'; '.join(failures)}" if failures else ""
    assert min(cold_correct, warm_correct) >= accuracy_min_correct, (
        f"APC accuracy below {accuracy_min_correct}/{total}: {scores}{details}"
    )
    assert cold_correct - warm_correct <= accuracy_max_warm_drop, (
        f"APC warm accuracy lost more than {accuracy_max_warm_drop} correct answers: {scores}{details}"
    )
    print(f"APC accuracy: {scores}")


def check_local_prefix_cache(
    server: Any,
    model: str,
    *,
    prefix_tokens: int = 4096,
    spec_tokens: int = 0,
    dp_rank: int | None = None,
    min_cache_hit_ratio: float = 0.0,
    accuracy_min_correct: int | None = None,
    accuracy_max_warm_drop: int = 0,
) -> None:
    """Check prefix reuse and optionally score paired cold and warm answers."""
    min_hits = _validate_probe_params(
        prefix_tokens=prefix_tokens,
        spec_tokens=spec_tokens,
        dp_rank=dp_rank,
        min_cache_hit_ratio=min_cache_hit_ratio,
        accuracy_min_correct=accuracy_min_correct,
        accuracy_max_warm_drop=accuracy_max_warm_drop,
    )
    salt = uuid4().hex
    with requests.Session() as session:
        client = _APCProbeClient(server, model, session, dp_rank=dp_rank)
        seed = client.tokenize(" This paragraph describes a quiet afternoon in the library.")
        prefix = (seed * ((prefix_tokens + len(seed) - 1) // len(seed)))[:prefix_tokens]
        _check_reuse_and_spec_decode(
            client,
            server,
            prefix,
            salt,
            prefix_tokens=prefix_tokens,
            min_hits=min_hits,
            spec_tokens=spec_tokens,
        )
        if accuracy_min_correct is not None:
            _check_paired_accuracy(
                client,
                prefix,
                salt,
                prefix_tokens=prefix_tokens,
                min_hits=min_hits,
                accuracy_min_correct=accuracy_min_correct,
                accuracy_max_warm_drop=accuracy_max_warm_drop,
            )


def run_single_node_prefix_cache_test(config: Any, server: Any) -> None:
    """Run the local APC probe for a single-node OpenAI config."""
    assert config.service_mode == "openai", "Local APC probe requires a single OpenAI service"
    check_local_prefix_cache(server, config.model, **(config.extra_config.get("prefix_cache_args") or {}))


LOCAL_CACHE_METRICS = ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total")
EXTERNAL_CACHE_METRICS = ("vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total")
OUTPUT_ROOT = Path("outputs")
_SPEC_METRICS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)
_WINDOW_METRICS = (*LOCAL_CACHE_METRICS, *EXTERNAL_CACHE_METRICS, "vllm:num_preemptions_total", *_SPEC_METRICS)


def parse_apc_counters(content: str, names: tuple[str, ...], *, strict: bool = True) -> dict[str, float]:
    """Aggregate Prometheus samples by name. Optional diagnostics may be absent on one role."""
    values: dict[str, float] = {}
    for family in text_string_to_metric_families(content):
        for sample in family.samples:
            if sample.name in names:
                value = sample.value
                if not isfinite(value) or value < 0:
                    if strict:
                        raise AssertionError(f"Invalid metric {sample.name}")
                    value = float("nan")
                values[sample.name] = values.get(sample.name, 0.0) + value
    if strict:
        assert all(name in values for name in names), f"Missing APC counters: {sorted(set(names) - values.keys())}"
    return values


def counter_deltas(
    before: dict, after: dict, urls: tuple[str, ...], names: tuple[str, ...], *, strict: bool = True
) -> dict[str, float]:
    """Check each endpoint before summing. Omit invalid deltas from diagnostic snapshots."""
    deltas = {}
    for name in names:
        total = 0.0
        for url in urls:
            start, end = before[url].get(name), after[url].get(name)
            if start is None or end is None or not (0 <= start <= end and isfinite(end)):
                if strict:
                    raise AssertionError(f"Counter reset or missing at {url}: {name}")
                break
            total += end - start
        else:
            deltas[name] = total
    return deltas


def cache_hit_stats(deltas: dict, names: tuple[str, str]) -> dict:
    queried, hit = (deltas[name] for name in names)
    assert 0 <= hit <= queried, f"Invalid hit/query delta: {deltas}"
    return {"queried_tokens": queried, "hit_tokens": hit, "hit_ratio": hit / queried if queried else None}


def validate_prefix_cache_options(case_type: str, options: dict) -> Path:
    if case_type != "performance" or not isinstance(options, dict):
        raise ValueError("prefix_cache_validation requires a performance case and a mapping")
    flags = {"expect_cold", "require_external_hits", "check_spec_decode"}
    unknown = set(options) - flags - {"min_cache_hit_ratio", "max_p90_ttft_ms", "report"}
    if unknown or any(not isinstance(options.get(key, False), bool) for key in flags):
        raise ValueError(f"Invalid prefix_cache_validation options: {options}")
    if options.get("expect_cold"):
        if "min_cache_hit_ratio" in options:
            raise ValueError("A cold window cannot require a minimum hit ratio")
    else:
        minimum = options.get("min_cache_hit_ratio")
        if isinstance(minimum, bool) or not isinstance(minimum, (int, float)) or not 0 < minimum <= 1:
            raise ValueError("min_cache_hit_ratio must be in (0, 1]")
    limit = options.get("max_p90_ttft_ms")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not isfinite(limit) or limit <= 0:
        raise ValueError("max_p90_ttft_ms must be finite and positive")
    report = options.get("report")
    if not isinstance(report, str) or Path(report).is_absolute():
        raise ValueError("APC report must be a relative path")
    path = OUTPUT_ROOT / report
    if path.suffix != ".json" or not path.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("APC report must be a JSON file under outputs")
    return path


def capture_prefix_cache_metrics(servers: dict[str, Any]) -> dict[str, dict[str, float]]:
    return {
        role: parse_apc_counters(fetch_metrics(server), _WINDOW_METRICS, strict=False)
        for role, server in servers.items()
    }


def save_prefix_cache_window(before: dict, after: dict, elapsed: float, report_path: Path) -> dict:
    """Preserve the cache artifact, including evidence for failed checks."""
    report: dict[str, Any] = {
        "counter_window": "formal_aisbench_task_including_its_internal_warmup",
        "wall_seconds": round(elapsed, 3),
    }
    for role in ("P", "D"):
        deltas = counter_deltas(before, after, (role,), _WINDOW_METRICS, strict=False)
        row = {name.removeprefix("vllm:"): deltas.get(name) for name in _WINDOW_METRICS}
        for family in ("prefix_cache", "external_prefix_cache"):
            queries, hits = row[f"{family}_queries_total"], row[f"{family}_hits_total"]
            row[f"{family}_hit_rate"] = hits / queries if queries and hits is not None else None
        report[role] = row
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def validate_prefix_cache_window(report: dict, options: dict) -> None:
    """P-local reuse and D-external KV transfer are independent, even when D also has local hits."""

    def hit_rate(role: str, names: tuple[str, str]) -> float:
        counters = {name: report[role].get(name.removeprefix("vllm:")) for name in names}
        assert None not in counters.values(), f"{role} missing or reset APC counters: {counters}"
        rate = cache_hit_stats(counters, names)["hit_ratio"]
        assert rate is not None, f"{role} no cache queries: {counters}"
        return rate

    rate = hit_rate("P", LOCAL_CACHE_METRICS)
    if options.get("expect_cold"):
        assert rate == 0, f"P cold requests unexpectedly hit the prefix cache: {rate:.4%}"
    else:
        minimum = options["min_cache_hit_ratio"]
        assert rate >= minimum, f"P local hit rate {rate:.2%} below {minimum:.2%}"
    if options.get("require_external_hits"):
        assert hit_rate("D", EXTERNAL_CACHE_METRICS) > 0, "D received no external KV tokens"
    if options.get("check_spec_decode"):
        drafts, proposed, accepted = (report["D"].get(name.removeprefix("vllm:")) for name in _SPEC_METRICS)
        assert drafts and proposed and accepted and 0 < drafts <= proposed and 0 < accepted <= proposed, (
            f"D invalid speculative decoding deltas: drafts={drafts}, proposed={proposed}, accepted={accepted}"
        )


def _aisbench_runs(artifact: str) -> set[Path]:
    # AisbenchRunner creates one mkdtemp directory per invocation.
    from tools.profiling import safe_name

    return {path for path in (OUTPUT_ROOT / "aisbench_runs").glob(f"{safe_name(artifact)}-*") if path.is_dir()}


def validate_prefix_cache_ttft(case: dict, run: Path) -> None:
    """Read the total P90 from exactly one performance result for this invocation."""
    dataset = case["dataset_conf"].split("/")[0]
    files = list(run.glob(f"*/performances/*/{dataset}.csv"))
    assert len(files) == 1, f"Expected one {dataset} performance CSV in {run}, found {files}"
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream) if row["Performance Parameters"] == "TTFT" and row["Stage"] == "total"
        ]
    assert len(rows) == 1, f"Expected one total TTFT P90 row in {files[0]}, found {len(rows)}"
    row = rows[0]
    assert int(row["N"]) == case["num_prompts"], f"Unexpected TTFT sample count in {files[0]}: {row['N']}"
    value = (row.get("P90") or "").strip()
    assert value.endswith("ms"), f"Expected TTFT P90 in ms, got {value!r}"
    limit_ms = case["prefix_cache_validation"]["max_p90_ttft_ms"]
    assert 0 < float(value.removesuffix("ms")) <= limit_ms, f"TTFT P90 {value} outside (0, {limit_ms}] ms"


def run_prefix_cache_command(action: str, benchmark: str) -> None:
    """Bracket an existing 1P1D AISBench case with two curl_cmd steps."""
    from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfigLoader, RankResolver
    from tests.e2e.common.multi_node.utils import ProxyServer

    config = ExternalDPConfigLoader.from_yaml()
    case = next((item for item in config.benchmark_cases if item["benchmark_name"] == benchmark), None)
    if case is None:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    options = case["prefix_cache_validation"]
    report = validate_prefix_cache_options(case["case_type"], options)
    state = report.with_suffix(".before.json")
    artifact = case["benchmark_artifact_name"]
    # The runner continues to the next command on failure. Never pair a failed snapshot with an older run.
    if action == "snapshot":
        state.unlink(missing_ok=True)

    ranks = RankResolver(config).resolve()
    if len(ranks) != 2 or {rank.role for rank in ranks} != {"prefiller", "decoder"}:
        raise ValueError("prefix_cache_validation requires one Prefill and one Decode endpoint")
    servers = {"P" if r.role == "prefiller" else "D": ProxyServer(r.host, r.port) for r in ranks}
    endpoints = {role: server.url_root for role, server in servers.items()}
    if endpoints["P"] == endpoints["D"]:
        raise ValueError("Prefill and Decode metrics endpoints must be distinct")

    if action == "snapshot":
        previous = sorted(path.name for path in _aisbench_runs(artifact))
        counters = capture_prefix_cache_metrics(servers)
        snapshot = dict(artifact=artifact, endpoints=endpoints, previous=previous, counters=counters, start=monotonic())
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps(snapshot), encoding="utf-8")
        return

    snapshot = json.loads(state.read_text(encoding="utf-8"))
    state.unlink()
    assert snapshot["artifact"] == artifact and snapshot["endpoints"] == endpoints, "APC snapshot identity changed"
    after = capture_prefix_cache_metrics(servers)
    window = save_prefix_cache_window(snapshot["counters"], after, monotonic() - snapshot["start"], report)
    validate_prefix_cache_window(window, options)
    new_runs = [path for path in _aisbench_runs(artifact) if path.name not in snapshot["previous"]]
    assert len(new_runs) == 1, f"Expected one new AISBench run for {benchmark}, found {new_runs}"
    validate_prefix_cache_ttft(case, new_runs[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check an existing 1P1D prefix cache window")
    parser.add_argument("action", choices=("snapshot", "validate"))
    parser.add_argument("benchmark")
    args = parser.parse_args()
    run_prefix_cache_command(args.action, args.benchmark)
