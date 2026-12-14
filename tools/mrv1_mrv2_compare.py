# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Collect OpenAI completions and compare their generated token IDs offline.

Use baseline/candidate for current servers, or mrv1/mrv2 on a checkout that
supports both runners. The historical environment check applies to the client
shell only. Verify the actual runner in the server logs.

An exact position match counts even after a divergence. Only the shared prefix
contributes logprob evidence, since later tokens depend on different histories.
Exit 0 indicates parity, 1 a mismatch and 2 invalid input or insufficient evidence.
Invalid input produces no report. Request failures are retained in the archive.
"""

# ruff: noqa: E402
from __future__ import annotations

import os
import sys

# Direct invocation puts tools/bisect ahead of the stdlib bisect needed by urllib.
if sys.path and os.path.realpath(sys.path[0]) == os.path.dirname(os.path.realpath(__file__)):
    sys.path.pop(0)

import argparse
import hashlib
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from http.client import HTTPException
from pathlib import Path
from threading import Barrier, BrokenBarrierError
from typing import Any, TypeGuard

Record = dict[str, Any]
EXIT_OK, EXIT_MISMATCH, EXIT_INPUT_ERROR = 0, 1, 2
VERDICT_PASS, VERDICT_FAIL, VERDICT_INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
VERDICT_EXIT_CODES = {VERDICT_PASS: EXIT_OK, VERDICT_FAIL: EXIT_MISMATCH, VERDICT_INCONCLUSIVE: EXIT_INPUT_ERROR}
DEFAULT_MAX_TOKENS = 128
LOGPROB_TOP_K = 5
DEFAULT_MAX_LOGPROB_DELTA = 0.05
BACKEND_ENV_VAR = "VLLM_USE_V2_MODEL_RUNNER"
BACKEND_ENV_VALUES: dict[str, frozenset[str]] = {
    "mrv1": frozenset({"0", "false", "off", "no"}),
    "mrv2": frozenset({"1", "true", "on", "yes"}),
}
BACKENDS = ("mrv1", "mrv2", "baseline", "candidate")
BACKEND_PAIRS = (("mrv1", "mrv2"), ("baseline", "candidate"))
RECORD_FIELDS = ("id", "backend", "prompt_sha1", "tokens", "logprobs", "finish_reason", "parsed_ok")
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "seed", "max_tokens", "ignore_eos")
COMPLETION_FINISH_REASONS = ("stop", "length", "repetition")
# Frozen GLM-5.1 chat-template token IDs for the English calibration prompt.
GLM_SHORT_IDS = (154827, 840, 20726, 1128, 264, 10245, 1372, 374, 11, 7086, 264, 2805, 3110, 13, 154828, 154842)
GLM_MIXED_COHORTS = 5
GLM_LONG_INPUT_TOKENS = 512
GLM_MIXED_OUTPUT_TOKENS = 16
GLM_MIXED_LOGPROBS = 6


class InputError(ValueError):
    """A JSONL input file or a report path cannot be used."""


class CollectError(RuntimeError):
    """A completion response cannot be turned into a comparable record."""


@dataclass(frozen=True)
class Thresholds:
    min_exact_match_rate: float = 0.90
    min_comparable_positions: int = 16
    min_logprob_coverage: float = 0.90
    max_single_sided_missing_ratio: float = 0.0


DEFAULT_THRESHOLDS = Thresholds()


def prompt_sha1(prompt: str | list[int]) -> str:
    text = prompt if isinstance(prompt, str) else json.dumps(prompt)
    return hashlib.sha1(text.encode()).hexdigest()


def load_jsonl(path: str | Path) -> list[Record]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc
    records = []
    # splitlines() would split legal Unicode separators inside generated text.
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputError(f"{path}:{number}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise InputError(f"{path}:{number}: expected a JSON object")
        records.append(item)
    if not records:
        raise InputError(f"{path}: no records found")
    return records


def write_jsonl(path: str | Path, records: list[Record]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)


def load_by_id(path: str | Path) -> dict[str, Record]:
    indexed = {}
    for number, record in enumerate(load_jsonl(path), 1):
        key = record.get("id")
        if not isinstance(key, str) or not key:
            raise InputError(f"{path}:record {number}: 'id' must be a non-empty string")
        if key in indexed:
            raise InputError(f"{path}:record {number}: duplicate id {key!r}")
        indexed[key] = record
    return indexed


def finite(value: Any) -> TypeGuard[float]:
    return type(value) in (int, float) and math.isfinite(value)


def valid_token_ids(value: Any) -> TypeGuard[list[int]]:
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


def validate_record(record: Record, origin: str) -> None:
    if missing := [name for name in RECORD_FIELDS if name not in record]:
        raise InputError(f"{origin}: record is missing field(s) {missing}")
    origin = f"{origin}: record {record['id']!r}"
    if record["backend"] not in BACKENDS:
        raise InputError(f"{origin} has unknown backend {record['backend']!r}")
    if (
        not isinstance(record["prompt_sha1"], str)
        or not record["prompt_sha1"].strip()
        or not isinstance(record["parsed_ok"], bool)
    ):
        raise InputError(f"{origin} has invalid prompt_sha1 or parsed_ok")
    if record["finish_reason"] is not None and not isinstance(record["finish_reason"], str):
        raise InputError(f"{origin} 'finish_reason' must be a string or null")
    if "model" in record and (not isinstance(record["model"], str) or not record["model"].strip()):
        raise InputError(f"{origin} 'model' must be a non-empty string")
    if not isinstance(record.get("sampling_params", {}), dict):
        raise InputError(f"{origin} 'sampling_params' must be an object")
    tokens, logprobs = record["tokens"], record["logprobs"]
    if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
        raise InputError(f"{origin} 'tokens' must be a list of token strings")
    if not isinstance(logprobs, list) or len(logprobs) != len(tokens):
        raise InputError(f"{origin} 'logprobs' must be a list aligned with tokens")
    for position, value in enumerate(logprobs):
        if value is not None and not finite(value):
            raise InputError(f"{origin} logprob[{position}] is not finite: {value!r}")


def is_glm_mixed_record(record: Record) -> bool:
    """Identify the fixed workload independently of the user's sampling options."""
    if "workload" in record:
        return record["workload"] == "glm_mixed"
    # Older mixed archives predate the marker. Require both timings and frozen IDs.
    if "client_start_ns" not in record or "client_finish_ns" not in record:
        return False
    short = list(GLM_SHORT_IDS)
    return record.get("prompt_token_ids") in (short, short * (GLM_LONG_INPUT_TOKENS // len(short)))


def completion_length_error(record: Record) -> str | None:
    """Check both newly collected responses and replayed archives against their token budget."""
    params = record.get("sampling_params", {})
    budget = params.get("max_tokens")
    count = len(record["tokens"])
    # A regular request can hit a server or context cap even with ignore_eos.
    if budget is not None and (type(budget) is not int or budget <= 0 or count > budget):
        return "completion exceeds or has an invalid max_tokens budget"
    if is_glm_mixed_record(record) and (
        params.get("ignore_eos") is not True or count != GLM_MIXED_OUTPUT_TOKENS or count != budget
    ):
        return "fixed-length GLM mixed completion did not meet its token budget"
    if params.get("ignore_eos") and (budget is None or record["finish_reason"] != "length"):
        return "ignore_eos completion must have a token budget and finish by length"
    if "usage" in record:
        usage = record["usage"]
        if (
            not isinstance(usage, dict)
            or type(usage.get("completion_tokens")) is not int
            or usage["completion_tokens"] != count
        ):
            return "usage.completion_tokens disagrees with generated token IDs"
        received = usage.get("prompt_tokens")
        if "prompt_tokens" in usage and (type(received) is not int or received < 0):
            return "usage.prompt_tokens is not a nonnegative integer"
        prompt = record.get("prompt_token_ids")
        if prompt is not None and (not valid_token_ids(prompt) or received != len(prompt)):
            return "usage.prompt_tokens disagrees with prompt_token_ids"
        if (
            received is not None
            and "total_tokens" in usage
            and (type(usage["total_tokens"]) is not int or usage["total_tokens"] != received + count)
        ):
            return "usage.total_tokens disagrees with prompt and completion counts"
    return None


def comparison_tokens(record: Record, label: str, failures: list[str]) -> list[str]:
    ids = record.get("token_ids")
    if not valid_token_ids(ids) or len(ids) != len(record["tokens"]):
        failures.append(
            f"{record['id']}: {label} record lacks valid token_ids aligned with tokens; "
            "collect it again with token ID support"
        )
        return []
    if record["parsed_ok"] and (issue := completion_length_error(record)):
        failures.append(f"{record['id']}: {label} {issue}")
    return [f"token_id:{token}" for token in ids]


def check_pair(a: Record, b: Record, failures: list[str]) -> None:
    key = a["id"]
    # Older archives predate the model field. Never silently mix formats or model names.
    if a.get("model") != b.get("model"):
        failures.append(f"{key}: model differs between runs ({a.get('model')!r} vs {b.get('model')!r})")
    if a["prompt_sha1"] != b["prompt_sha1"]:
        failures.append(f"{key}: prompt_sha1 differs, the two runs did not receive the same prompt")
    if "prompt_token_ids" in a or "prompt_token_ids" in b:
        left, right = a.get("prompt_token_ids"), b.get("prompt_token_ids")
        if not valid_token_ids(left) or not valid_token_ids(right) or left != right:
            failures.append(f"{key}: prompt_token_ids differ, are invalid or are missing on one side")
    usage_a, usage_b = a.get("usage"), b.get("usage")
    if isinstance(usage_a, dict) and isinstance(usage_b, dict):
        if usage_a.get("prompt_tokens") != usage_b.get("prompt_tokens"):
            failures.append(f"{key}: usage.prompt_tokens differs between runs")
    if (a["backend"], b["backend"]) not in BACKEND_PAIRS:
        failures.append(
            f"{key}: expected backend mrv1 in --a and mrv2 in --b, or baseline in --a and candidate in --b, got "
            f"{a['backend']!r}/{b['backend']!r}"
        )
    for label, record in (("--a", a), ("--b", b)):
        if "model" in record and not {"temperature", "max_tokens"} <= record.get("sampling_params", {}).keys():
            failures.append(f"{key}: {label} incomplete sampling_params for the recorded model")
        temp = record.get("temperature")
        if not finite(temp) or temp < 0:
            failures.append(f"{key}: {label} record has no numeric 'temperature' for sampling comparison")
        elif record.get("sampling_params", {}).get("temperature", temp) != temp:
            failures.append(f"{key}: {label} temperature disagrees with sampling_params")
    if a.get("temperature") != b.get("temperature"):
        failures.append(
            f"{key}: temperature differs (--a={a.get('temperature')!r}, --b={b.get('temperature')!r}); "
            "the two runs are not the same configuration"
        )
    parsed = a["parsed_ok"] and b["parsed_ok"]
    if not parsed:
        failures.append(f"{key}: at least one run failed to parse the completion (parsed_ok is false)")
    if is_glm_mixed_record(a) != is_glm_mixed_record(b):
        failures.append(f"{key}: different workloads, only one record is from GLM mixed")
    if a.get("sampling_params") != b.get("sampling_params"):
        failures.append(
            f"{key}: sampling_params differ (--a={a.get('sampling_params')!r}, --b={b.get('sampling_params')!r})"
        )
    if a["finish_reason"] != b["finish_reason"]:
        failures.append(f"{key}: finish_reason differs (--a={a['finish_reason']!r}, --b={b['finish_reason']!r})")
    elif parsed and a["finish_reason"] not in COMPLETION_FINISH_REASONS:
        failures.append(f"{key}: unsuccessful or missing finish_reason {a['finish_reason']!r}")


def token_fragment(tokens: list[str], position: int) -> str:
    start, stop = max(0, position - 2), position + 3
    window = " | ".join(tokens[start:stop])
    return ("..." if start else "") + window + ("..." if stop < len(tokens) else "")


@dataclass
class IncomparablePosition:
    position: int
    a: str | None
    b: str | None


@dataclass
class TokenDiff:
    """Comparison of a single pair of completions."""

    record_id: str
    greedy: bool
    tokens_a: int
    tokens_b: int
    exact_tokens: bool
    position_total: int
    position_matches: int
    logprob_positions: int
    logprob_delta_sum: float
    max_logprob_delta: float | None
    parsed_ok: bool
    exact_rate: float | None = None
    comparable_ratio: float | None = None
    single_sided_missing_ratio: float | None = None
    logprob_coverage: float | None = None
    comparable_positions: int = 0
    missing_both_logprobs: int = 0
    missing_one_side_logprobs: int = 0
    verdict: str = VERDICT_PASS
    verdict_reason: str = ""
    divergence_at: int | None = None
    fragment_a: str = ""
    fragment_b: str = ""
    incomparable: list[IncomparablePosition] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def _record_verdict(diff: TokenDiff, thresholds: Thresholds, *, length_capped: bool) -> tuple[str, str]:
    """Apply mismatch checks before the minimum evidence requirements."""
    if diff.failures:
        return VERDICT_FAIL, diff.failures[0]
    if not diff.position_total:
        return VERDICT_INCONCLUSIVE, "both runs produced no tokens; there is nothing to compare"
    if not diff.greedy and diff.exact_rate is not None and diff.exact_rate < thresholds.min_exact_match_rate:
        return VERDICT_FAIL, (
            f"non-greedy exact token match rate {diff.exact_rate:.2%} is below "
            f"--min-exact-match-rate {thresholds.min_exact_match_rate:.0%}"
        )
    if length_capped and diff.tokens_a != diff.tokens_b:
        return VERDICT_FAIL, f"length-capped outputs differ in size ({diff.tokens_a} vs {diff.tokens_b})"
    comparable = diff.comparable_positions
    single_sided_ratio = diff.single_sided_missing_ratio
    if single_sided_ratio is not None and single_sided_ratio > thresholds.max_single_sided_missing_ratio:
        return VERDICT_FAIL, (
            f"single-sided missing logprobs {diff.missing_one_side_logprobs}/{comparable} "
            f"({single_sided_ratio:.2%}) exceed "
            f"--max-single-sided-missing-ratio {thresholds.max_single_sided_missing_ratio:.2%}"
        )
    if comparable < thresholds.min_comparable_positions:
        return VERDICT_INCONCLUSIVE, (
            f"evidence insufficient: only {comparable} comparable position(s), "
            f"--min-comparable-positions is {thresholds.min_comparable_positions}"
        )
    if diff.logprob_coverage is not None and diff.logprob_coverage < thresholds.min_logprob_coverage:
        return VERDICT_INCONCLUSIVE, (
            f"evidence insufficient: logprob coverage {diff.logprob_positions}/{comparable} "
            f"({diff.logprob_coverage:.2%}) < --min-logprob-coverage {thresholds.min_logprob_coverage:.0%} "
            f"(both missing {diff.missing_both_logprobs}, one side missing {diff.missing_one_side_logprobs})"
        )
    return VERDICT_PASS, ""


def _rate(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def compare_record(
    a: Record,
    b: Record,
    max_logprob_delta: float = DEFAULT_MAX_LOGPROB_DELTA,
    greedy_require_exact: bool = True,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> TokenDiff:
    """Use IDs for all comparisons, including archives with decoded display tokens."""
    key = a["id"]
    failures: list[str] = []
    left = comparison_tokens(a, "--a", failures)
    right = comparison_tokens(b, "--b", failures)
    check_pair(a, b, failures)
    greedy = all(finite(r.get("temperature")) and r["temperature"] == 0 for r in (a, b))
    total = max(len(a["tokens"]), len(b["tokens"]))
    matches = sum(x == y for x, y in zip(left, right))
    shared = min(len(left), len(right))
    prefix = next((i for i in range(shared) if left[i] != right[i]), shared)
    divergence = None
    fragment_a = fragment_b = ""
    if left != right and len(left) == len(a["tokens"]) and len(right) == len(b["tokens"]):
        divergence = prefix
        fragment_a, fragment_b = token_fragment(left, prefix), token_fragment(right, prefix)
        if greedy and greedy_require_exact:
            failures.append(f"{key}: greedy generation diverged at token {prefix} (a={fragment_a!r}, b={fragment_b!r})")

    deltas: dict[int, float] = {}
    missing_both = missing_one = 0
    for i in range(prefix):
        x, y = a["logprobs"][i], b["logprobs"][i]
        if x is None and y is None:
            missing_both += 1
        elif x is None or y is None:
            missing_one += 1
        else:
            deltas[i] = abs(float(x) - float(y))
    oversized = [i for i, delta in deltas.items() if delta > max_logprob_delta]
    if oversized:
        i = oversized[0]
        failures.append(
            f"{key}: logprob delta {deltas[i]:.6f} at position {i} exceeds "
            f"--max-logprob-delta {max_logprob_delta} ({len(oversized)} comparable position(s) over threshold)"
        )

    diff = TokenDiff(
        record_id=key,
        greedy=greedy,
        tokens_a=len(a["tokens"]),
        tokens_b=len(b["tokens"]),
        exact_tokens=bool(left) and left == right,
        position_total=total,
        position_matches=matches,
        logprob_positions=len(deltas),
        logprob_delta_sum=sum(deltas.values()),
        max_logprob_delta=max(deltas.values(), default=None),
        parsed_ok=a["parsed_ok"] and b["parsed_ok"],
        exact_rate=_rate(matches, total),
        comparable_ratio=_rate(prefix, total),
        single_sided_missing_ratio=missing_one / prefix if prefix else 0.0,
        logprob_coverage=len(deltas) / prefix if prefix else (0.0 if total else None),
        comparable_positions=prefix,
        missing_both_logprobs=missing_both,
        missing_one_side_logprobs=missing_one,
        divergence_at=divergence,
        fragment_a=fragment_a,
        fragment_b=fragment_b,
        incomparable=[
            IncomparablePosition(i, left[i] if i < len(left) else None, right[i] if i < len(right) else None)
            for i in range(prefix, max(len(left), len(right)))
        ],
        failures=failures,
    )
    diff.verdict, diff.verdict_reason = _record_verdict(
        diff, thresholds, length_capped=a["finish_reason"] == b["finish_reason"] == "length"
    )
    return diff


@dataclass
class ComparisonReport:
    a_path: str
    b_path: str
    max_logprob_delta: float
    greedy_require_exact: bool
    thresholds: Thresholds
    records_a: int
    records_b: int
    label_a: str
    label_b: str
    missing_ids: list[str]
    unexpected_ids: list[str]
    diffs: list[TokenDiff] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """Aggregate the record verdicts: FAIL wins, then INCONCLUSIVE, then PASS."""
        if self.failures or any(diff.verdict == VERDICT_FAIL for diff in self.diffs):
            return VERDICT_FAIL
        if any(diff.verdict == VERDICT_INCONCLUSIVE for diff in self.diffs):
            return VERDICT_INCONCLUSIVE
        return VERDICT_PASS

    @property
    def passed(self) -> bool:
        return self.verdict == VERDICT_PASS


def compare_files(
    path_a: str | Path,
    path_b: str | Path,
    max_logprob_delta: float = DEFAULT_MAX_LOGPROB_DELTA,
    greedy_require_exact: bool = True,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> ComparisonReport:
    a, b = load_by_id(path_a), load_by_id(path_b)
    for path, archive in ((path_a, a), (path_b, b)):
        for record in archive.values():
            validate_record(record, str(path))
    labels_a, labels_b = ({r["backend"] for r in archive.values()} for archive in (a, b))
    report = ComparisonReport(
        str(path_a),
        str(path_b),
        max_logprob_delta,
        greedy_require_exact,
        thresholds,
        records_a=len(a),
        records_b=len(b),
        label_a="/".join(sorted(labels_a)).upper(),
        label_b="/".join(sorted(labels_b)).upper(),
        missing_ids=[key for key in a if key not in b],
        unexpected_ids=[key for key in b if key not in a],
    )
    if len(labels_a) > 1 or len(labels_b) > 1:
        report.failures.append("each input archive must use one backend label; mixed comparison legs are invalid")
    for label, archive in (("--a", a), ("--b", b)):
        mixed = {key: row for key, row in archive.items() if is_glm_mixed_record(row)}
        if mixed and (issue := glm_mixed_error(mixed)):
            report.failures.append(f"{label}: {issue}")
    for ids, source, target in (
        (report.missing_ids, report.label_a, report.label_b),
        (report.unexpected_ids, report.label_b, report.label_a),
    ):
        if ids:
            report.failures.append(
                f"{len(ids)} id(s) collected for {source} but missing from {target}: {', '.join(ids)}"
            )
    for key in a:
        if key in b:
            diff = compare_record(a[key], b[key], max_logprob_delta, greedy_require_exact, thresholds)
            report.diffs.append(diff)
            report.failures.extend(diff.failures)
    if len(a) != len(b):
        report.failures.append(f"record count differs: --a has {len(a)}, --b has {len(b)}")
    return report


def summarize(report: ComparisonReport) -> Record:
    diffs = report.diffs

    def exact(rows: list[TokenDiff]) -> float | None:
        return _rate(sum(d.exact_tokens for d in rows), len(rows))

    failed = [d.record_id for d in diffs if d.verdict == VERDICT_FAIL]
    inconclusive = [d.record_id for d in diffs if d.verdict == VERDICT_INCONCLUSIVE]
    greedy = [d for d in diffs if d.greedy]
    sampled = [d for d in diffs if not d.greedy]
    comparable = sum(d.comparable_positions for d in diffs)
    positions = sum(d.logprob_positions for d in diffs)
    match_rate = _rate(sum(d.position_matches for d in diffs), sum(d.position_total for d in diffs))
    return {
        "records_a": report.records_a,
        "records_b": report.records_b,
        "records_compared": len(diffs),
        "missing_ids": report.missing_ids,
        "unexpected_ids": report.unexpected_ids,
        "exact_token_match_rate": exact(diffs),
        "greedy_records": len(greedy),
        "greedy_exact_token_match_rate": exact(greedy),
        "non_greedy_records": len(sampled),
        "non_greedy_exact_token_match_rate": exact(sampled),
        "mean_token_match_rate": match_rate,
        "incomparable_positions": sum(len(d.incomparable) for d in diffs),
        "max_logprob_delta": max((d.max_logprob_delta for d in diffs if d.max_logprob_delta is not None), default=None),
        "mean_logprob_delta": _rate(sum(d.logprob_delta_sum for d in diffs), positions),
        "parsed_ok_rate": _rate(sum(d.parsed_ok for d in diffs), len(diffs)),
        "records_passed": len(diffs) - len(failed) - len(inconclusive),
        "records_failed": len(failed),
        "records_inconclusive": len(inconclusive),
        "inconclusive_records": inconclusive,
        "failed_records": failed,
        "exact_match_rate": match_rate,
        "comparable_positions_total": comparable,
        "single_sided_missing_ratio": _rate(sum(d.missing_one_side_logprobs for d in diffs), comparable),
        "logprob_coverage": _rate(positions, comparable),
        "thresholds": asdict(report.thresholds),
        "verdict": report.verdict,
        "passed": report.passed,
    }


def report_to_dict(report: ComparisonReport, metrics: Record) -> Record:
    records = []
    for diff in report.diffs:
        row = asdict(diff)
        row["id"] = row.pop("record_id")
        del row["logprob_positions"], row["logprob_delta_sum"]
        records.append(row)
    return {
        "a": report.a_path,
        "b": report.b_path,
        "backend_a": report.label_a.lower(),
        "backend_b": report.label_b.lower(),
        "policy": {"max_logprob_delta": report.max_logprob_delta, "greedy_require_exact": report.greedy_require_exact},
        "metrics": metrics,
        "records": records,
        "failures": report.failures,
        "verdict": report.verdict,
        "thresholds": metrics["thresholds"],
        "passed": report.passed,
    }


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _format_delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def escape_token(token: str) -> str:
    """Render text so it cannot break a Markdown table cell."""
    return token.replace("|", "\\|").replace("\n", "\\n")


def render_markdown(report: ComparisonReport, metrics: Record) -> str:
    lines = [
        f"# {report.label_a} vs {report.label_b} request-level comparison",
        "",
        f"- {report.label_a} input: {report.a_path}",
        f"- {report.label_b} input: {report.b_path}",
        f"- max logprob delta allowed: {report.max_logprob_delta}",
        f"- greedy exact tokens required: {'yes' if report.greedy_require_exact else 'no'}",
    ]
    thresholds = {
        "min exact match rate (non-greedy)": report.thresholds.min_exact_match_rate,
        "min comparable positions": report.thresholds.min_comparable_positions,
        "min logprob coverage": report.thresholds.min_logprob_coverage,
        "max single-sided missing ratio": report.thresholds.max_single_sided_missing_ratio,
    }
    lines.extend(f"- {name}: {value}" for name, value in thresholds.items())
    lines += [
        "",
        "## Summary",
        "",
        "| metric | value |",
        "|---|---|",
        f"| records compared | {metrics['records_compared']} |",
        f"| records PASS / FAIL / INCONCLUSIVE | {metrics['records_passed']} / {metrics['records_failed']} "
        f"/ {metrics['records_inconclusive']} |",
        f"| exact token match rate | {_format_rate(metrics['exact_token_match_rate'])} |",
        f"| greedy exact match rate ({metrics['greedy_records']} record(s)) "
        f"| {_format_rate(metrics['greedy_exact_token_match_rate'])} |",
        f"| non-greedy exact match rate ({metrics['non_greedy_records']} record(s)) "
        f"| {_format_rate(metrics['non_greedy_exact_token_match_rate'])} |",
        f"| mean per-token match rate | {_format_rate(metrics['mean_token_match_rate'])} |",
        f"| non-comparable positions (token or prefix differs) | {metrics['incomparable_positions']} |",
        f"| max logprob delta | {_format_delta(metrics['max_logprob_delta'])} |",
        f"| mean logprob delta | {_format_delta(metrics['mean_logprob_delta'])} |",
        f"| parsed_ok rate | {_format_rate(metrics['parsed_ok_rate'])} |",
        f"| comparable positions (all records) | {metrics['comparable_positions_total']} |",
        f"| single-sided missing ratio (all records) | {_format_rate(metrics['single_sided_missing_ratio'])} |",
        f"| logprob coverage (all records) | {_format_rate(metrics['logprob_coverage'])} |",
    ]
    lines.extend(
        f"| {name} | {value if isinstance(value, int) else _format_rate(value)} |" for name, value in thresholds.items()
    )
    lines += [
        "",
        "Only the shared prefix contributes logprob evidence. Non-greedy records are judged by --min-exact-match-rate.",
        "",
        "## Records",
        "",
        "| id | greedy | tokens (a/b) | exact% | comparable | logprob coverage "
        "| non-comparable | max logprob delta | parsed_ok | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for diff in report.diffs:
        comparable = f"{diff.comparable_positions} pos ({_format_rate(diff.comparable_ratio)} of {diff.position_total})"
        coverage = f"{diff.logprob_positions}/{diff.comparable_positions} ({_format_rate(diff.logprob_coverage)})"
        lines.append(
            f"| `{escape_token(diff.record_id)}` | {'yes' if diff.greedy else 'no'} "
            f"| {diff.tokens_a}/{diff.tokens_b} "
            f"| {_format_rate(diff.exact_rate)} | {comparable} | {coverage} | {len(diff.incomparable)} "
            f"| {_format_delta(diff.max_logprob_delta)} | {'yes' if diff.parsed_ok else 'no'} | {diff.verdict} |"
        )
    lines += ["", "## Token divergences", ""]
    divergent = [d for d in report.diffs if d.divergence_at is not None]
    if divergent:
        lines += ["| id | first divergence | a fragment | b fragment |", "|---|---|---|---|"]
        for d in divergent:
            lines.append(
                f"| `{escape_token(d.record_id)}` | {d.divergence_at} "
                f"| `{escape_token(d.fragment_a)}` | `{escape_token(d.fragment_b)}` |"
            )
    elif not report.diffs or any(not d.exact_tokens for d in report.diffs):
        lines.append("Token evidence is missing for one or more records.")
    else:
        lines.append("No token divergence between the two runs.")
    if metrics["incomparable_positions"]:
        lines += ["", "## Non-comparable positions", "", "| id | position | a token | b token |", "|---|---|---|---|"]
        lines += [
            f"| `{escape_token(d.record_id)}` | {item.position} | `{item.a or 'missing'}` | `{item.b or 'missing'}` |"
            for d in report.diffs
            for item in d.incomparable
        ]
    elif not metrics["comparable_positions_total"]:
        lines.append("No tokens could be aligned.")
    for verdict, title in ((VERDICT_FAIL, "Failed"), (VERDICT_INCONCLUSIVE, "Inconclusive")):
        rows = [d for d in report.diffs if d.verdict == verdict]
        if rows:
            lines += ["", f"## {title} records", "", "| id | reason |", "|---|---|"]
            for d in rows:
                reason = d.verdict_reason.removeprefix(f"{d.record_id}: ")
                lines.append(f"| `{escape_token(d.record_id)}` | {escape_token(reason)} |")
    if report.failures:
        lines += ["", "## Failures", "", *(f"- {failure}" for failure in report.failures)]
    return "\n".join([*lines, "", f"## Verdict: {report.verdict}", ""])


def run_compare(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.suffix.lower() not in (".md", ".json"):
        raise InputError("--out must end with one of .md or .json")
    if args.max_logprob_delta < 0:
        raise InputError("--max-logprob-delta must not be negative")
    if not math.isfinite(args.max_logprob_delta):
        raise InputError("--max-logprob-delta must be a finite number")
    thresholds = Thresholds(**{key: getattr(args, key) for key in asdict(Thresholds())})
    if thresholds.min_comparable_positions < 0:
        raise InputError("--min-comparable-positions must not be negative")
    for key, value in asdict(thresholds).items():
        if key != "min_comparable_positions" and not 0 <= value <= 1:
            raise InputError(f"--{key.replace('_', '-')} must be within [0, 1]")
    report = compare_files(args.a, args.b, args.max_logprob_delta, args.greedy_require_exact, thresholds)
    metrics = summarize(report)
    if out.suffix.lower() == ".json":
        text = json.dumps(report_to_dict(report, metrics), indent=2, ensure_ascii=False) + "\n"
    else:
        text = render_markdown(report, metrics)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"records compared: {len(report.diffs)}, exact match rate {_format_rate(metrics['exact_match_rate'])}")
    for failure in report.failures:
        print(f"  - {failure}")
    for diff in report.diffs:
        if diff.verdict != VERDICT_PASS and not diff.failures:
            print(f"  - {diff.verdict} {diff.record_id}: {diff.verdict_reason}")
    print(f"report: {out}")
    print(f"verdict: {report.verdict}")
    return VERDICT_EXIT_CODES[report.verdict]


def load_requests(path: str | Path) -> list[Record]:
    requests = load_by_id(path)
    for key, request in requests.items():
        if not isinstance(request.get("prompt"), str) or not request["prompt"]:
            raise InputError(f"{path}:{key}: 'prompt' must be a non-empty string")
        for name in SAMPLING_FIELDS:
            value = request.get(name)
            if value is None:
                continue
            if name == "ignore_eos":
                valid = isinstance(value, bool)
            elif name in ("temperature", "top_p"):
                valid = finite(value)
            else:
                valid = type(value) is int
            if not valid:
                raise InputError(f"{path}:{key}: invalid {name} {value!r}")
    return list(requests.values())


def glm_mixed_cohorts() -> list[list[Record]]:
    short = list(GLM_SHORT_IDS)
    common = dict(prompt=short, temperature=0.7, max_tokens=GLM_MIXED_OUTPUT_TOKENS, seed=1024, top_p=0.95)
    cases = {
        "seed-a": common,
        "seed-b": common,
        "long": {
            **common,
            "prompt": short * (GLM_LONG_INPUT_TOKENS // len(short)),
            "top_k": 40,
            "top_p": 0.85,
            "seed": -17,
        },
        "greedy": {**common, "temperature": 0},
    }
    return [[{**case, "id": f"{i}-{name}"} for name, case in cases.items()] for i in range(GLM_MIXED_COHORTS)]


def glm_mixed_error(rows: dict[str, Record]) -> str | None:
    """Catch identical omissions and sampling failures that a cross-run comparison cannot see."""
    cohorts = glm_mixed_cohorts()
    if rows.keys() != {case["id"] for cohort in cohorts for case in cohort}:
        return "GLM mixed workload requires all five groups of four requests"
    for cohort in cohorts:
        group = [rows[case["id"]] for case in cohort]
        for case, row in zip(cohort, group):
            params = {name: case[name] for name in SAMPLING_FIELDS if name in case}
            if row.get("prompt_token_ids") != case["prompt"] or row.get("sampling_params") != {
                **params,
                "ignore_eos": True,
            }:
                return f"GLM mixed {case['id']} has unexpected prompt or sampling parameters"
            if any(type(row.get(key)) is not int for key in ("client_start_ns", "client_finish_ns")):
                return f"GLM mixed {case['id']} lacks client timestamps"
        if max(row["client_start_ns"] for row in group) >= min(row["client_finish_ns"] for row in group):
            return f"GLM mixed requests did not overlap in the group starting with {group[0]['id']}"
        if group[0].get("token_ids") != group[1].get("token_ids"):
            return f"GLM mixed seeded duplicates differ for {group[0]['id']} and {group[1]['id']}"
    return None


def build_completion_payload(request: Record, model: str, *, glm_mixed: bool = False) -> Record:
    payload: Record = {
        "model": model,
        "prompt": request["prompt"],
        "max_tokens": DEFAULT_MAX_TOKENS if request.get("max_tokens") is None else request["max_tokens"],
        "logprobs": LOGPROB_TOP_K,
        "return_tokens_as_token_ids": True,
        "return_token_ids": True,
    }
    if glm_mixed:
        payload.update(ignore_eos=True, logprobs=GLM_MIXED_LOGPROBS)
    elif request.get("ignore_eos") is not None:
        payload["ignore_eos"] = request["ignore_eos"]
    payload["temperature"] = 0.0 if request.get("temperature") is None else float(request["temperature"])
    if request.get("top_p") is not None:
        payload["top_p"] = float(request["top_p"])
    payload.update({key: request[key] for key in ("seed", "top_k") if request.get(key) is not None})
    return payload


def extract_choice(response: Record) -> tuple[list[str], list[float | None], str | None]:
    """Pull aligned token strings, logprobs and finish_reason out of a completion response."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise CollectError("response has no 'choices'")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise CollectError("completion choice must be an object")
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        raise CollectError("completion logprobs must be an object")
    raw_tokens = logprobs.get("tokens")
    raw_values = logprobs.get("token_logprobs")
    if not isinstance(raw_tokens, list) or not isinstance(raw_values, list):
        raise CollectError("completion tokens and token_logprobs must be lists")
    if len(raw_values) > len(raw_tokens):
        raise CollectError("completion contains more token_logprobs than tokens")
    if any(value is not None and not finite(value) for value in raw_values):
        raise CollectError("invalid token logprob")
    aligned = [float(value) if value is not None else None for value in raw_values]
    return list(map(str, raw_tokens)), aligned + [None] * (len(raw_tokens) - len(aligned)), choice.get("finish_reason")


def post_completion(base_url: str, payload: Record, timeout: float) -> Record:
    """POST one completion request and decode the JSON body."""
    url = base_url.rstrip("/") + "/v1/completions"
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        decoded = json.loads(response.read().decode("utf-8"))
    if not isinstance(decoded, dict):
        raise CollectError(f"expected a JSON object from {url}, got {type(decoded).__name__}")
    return decoded


def collect_one(
    request: Record,
    payload: Record,
    backend: str,
    base_url: str,
    timeout: float,
    start_barrier: Barrier | None = None,
    *,
    glm_mixed: bool = False,
) -> Record:
    """Send one request and return the comparable record, failures included."""
    record: Record = {
        "id": request["id"],
        "backend": backend,
        "model": payload["model"],
        "prompt_sha1": prompt_sha1(request["prompt"]),
        "temperature": payload.get("temperature"),
        "sampling_params": {name: payload[name] for name in SAMPLING_FIELDS if name in payload},
        "tokens": [],
        "token_ids": [],
        "logprobs": [],
        "finish_reason": None,
        "parsed_ok": False,
    }
    if glm_mixed:
        record["workload"] = "glm_mixed"
    if valid_token_ids(payload["prompt"]):
        record["prompt_token_ids"] = payload["prompt"]
    try:
        if start_barrier is not None:
            start_barrier.wait(timeout=10)
            record["client_start_ns"] = time.monotonic_ns()
        response = post_completion(base_url, payload, timeout)
        if response.get("model", payload["model"]) != payload["model"]:
            raise CollectError("response model differs from requested model")
        tokens, logprobs, finish_reason = extract_choice(response)
        record.update(tokens=tokens, logprobs=logprobs, finish_reason=finish_reason)
        choice = response["choices"][0]
        ids = choice.get("token_ids")
        if not valid_token_ids(ids):
            raise CollectError("completion is missing a valid token_ids list")
        record.update(
            token_ids=ids, text=choice.get("text"), response_id=response.get("id"), usage=response.get("usage")
        )
        if len(response["choices"]) != 1 or choice.get("index") != 0:
            raise CollectError("expected a single completion at index 0")
        if tokens != [f"token_id:{token}" for token in ids]:
            raise CollectError("completion tokens disagree with the returned token_ids")
        prompt_ids = choice.get("prompt_token_ids")
        if prompt_ids is not None:
            if not valid_token_ids(prompt_ids):
                raise CollectError("completion has an invalid prompt_token_ids list")
            if "prompt_token_ids" in record and prompt_ids != record["prompt_token_ids"]:
                raise CollectError("completion prompt_token_ids disagree with the submitted token IDs")
            record["prompt_token_ids"] = prompt_ids
        if issue := completion_length_error(record):
            raise CollectError(issue)
        if not tokens:
            raise CollectError("response contained no tokens")
        if all(value is None for value in logprobs):
            raise CollectError("response contained no token logprobs")
        if finish_reason not in COMPLETION_FINISH_REASONS:
            raise CollectError(f"unsuccessful or missing finish_reason {finish_reason!r}")
        record["parsed_ok"] = True
    except (HTTPException, OSError, ValueError, CollectError, BrokenBarrierError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    if "client_start_ns" in record:
        record["client_finish_ns"] = time.monotonic_ns()
    return record


def check_backend_env(backend: str) -> str | None:
    if backend in ("baseline", "candidate"):
        return None
    raw = os.environ.get(BACKEND_ENV_VAR)
    if raw is None:
        return f"{BACKEND_ENV_VAR} is unset; use the same value as the historical server"
    if raw.strip().lower() not in BACKEND_ENV_VALUES[backend]:
        return f"{BACKEND_ENV_VAR}={raw!r} contradicts --backend {backend}"
    return None


def run_collect(args: argparse.Namespace) -> int:
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise InputError("--timeout must be a positive number of seconds")
    cohorts = glm_mixed_cohorts() if args.glm_mixed else [[r] for r in load_requests(args.requests)]
    if args.dry_run:
        for cohort in cohorts:
            for request in cohort:
                payload = build_completion_payload(request, args.model, glm_mixed=args.glm_mixed)
                print(json.dumps({"id": request["id"], "payload": payload}, ensure_ascii=False))
        return EXIT_OK
    if problem := check_backend_env(args.backend):
        raise InputError(problem)
    if not args.out:
        raise InputError("--out is required unless --dry-run is set")

    def submit(request: Record, barrier: Barrier | None = None) -> Record:
        payload = build_completion_payload(request, args.model, glm_mixed=args.glm_mixed)
        if barrier is None:
            return collect_one(request, payload, args.backend, args.base_url, args.timeout)
        return collect_one(request, payload, args.backend, args.base_url, args.timeout, barrier, glm_mixed=True)

    records: list[Record] = []
    for cohort in cohorts:
        if args.glm_mixed:
            # Start all requests together and join the cohort before the next.
            barrier = Barrier(len(cohort))
            with ThreadPoolExecutor(max_workers=len(cohort)) as pool:
                records.extend(pool.map(submit, cohort, [barrier] * len(cohort)))
        else:
            records.append(submit(cohort[0]))
    write_jsonl(args.out, records)
    failed = [r["id"] for r in records if not r["parsed_ok"]]
    if failed:
        print(f"failed to collect: {', '.join(failed)}", file=sys.stderr)
        return EXIT_MISMATCH
    if args.glm_mixed and (issue := glm_mixed_error({r["id"]: r for r in records})):
        print(issue, file=sys.stderr)
        return EXIT_MISMATCH
    print(f"wrote {len(records)} record(s) to {args.out}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare current servers or historical MRV1/MRV2 generations.")
    commands = parser.add_subparsers(required=True)
    collect = commands.add_parser("collect", help="replay prompts against a running server")
    collect.set_defaults(handler=run_collect)
    collect.add_argument(
        "--backend", choices=BACKENDS, required=True, help="baseline/candidate or historical mrv1/mrv2"
    )
    collect.add_argument("--base-url", default="http://127.0.0.1:8000", help="server root URL")
    collect.add_argument("--model", required=True, help="served model name")
    workload = collect.add_mutually_exclusive_group(required=True)
    workload.add_argument("--requests", help="prompt JSONL, one {id, prompt, ...} object per line")
    workload.add_argument("--glm-mixed", action="store_true", help="five GLM-5.1 cohorts of four concurrent requests")
    collect.add_argument("--out", help="collected JSONL")
    collect.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds")
    collect.add_argument("--dry-run", action="store_true", help="print payloads without sending requests")

    compare = commands.add_parser(
        "compare", help="compare collected JSONL", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    compare.set_defaults(handler=run_compare)
    compare.add_argument("--a", required=True, help="baseline or mrv1 archive")
    compare.add_argument("--b", required=True, help="candidate or mrv2 archive")
    compare.add_argument("--out", required=True, help="report path (.md or .json)")
    compare.add_argument(
        "--max-logprob-delta", type=float, default=DEFAULT_MAX_LOGPROB_DELTA, help="per-token tolerance"
    )
    compare.add_argument(
        "--greedy-require-exact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require identical greedy tokens",
    )
    for name, default in asdict(Thresholds()).items():
        compare.add_argument(
            "--" + name.replace("_", "-"), type=type(default), default=default, help=name.replace("_", " ")
        )

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (InputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR


if __name__ == "__main__":
    sys.exit(main())
