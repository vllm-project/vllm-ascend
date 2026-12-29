#!/usr/bin/env python3
# Copyright (c) 2026 vLLM Ascend contributors.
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

"""Collect and summarize benchmark artifacts produced by vLLM Ascend CI.

The script reads the standardized ``benchmark_results/*.json`` files that the
nightly and weekly SIT workflows upload as GitHub Actions artifacts.  It can
also read a downloaded artifact, an extracted directory, or a single JSON file
through ``--input`` so the report can be generated without GitHub access.

The output is a machine-readable ``latest.json`` and a compact Markdown table in
``latest.md``.  The script intentionally publishes metrics, not raw logs.

Run it from the repository root as ``python3 -m tools.performance_results``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.aisbench_output_parser import parse_aisbench_archive

API_ROOT = "https://api.github.com"
SCHEMA_VERSION = 2
DEFAULT_REPOSITORY = "vllm-project/vllm-ascend"
DEFAULT_WORKFLOWS = (
    "schedule_nightly_test_a2.yaml",
    "schedule_nightly_test_a3.yaml",
    "schedule_nightly_test_a3_560t.yaml",
    "schedule_nightly_test_a5.yaml",
    "schedule_nightly_test_310p.yaml",
    "schedule_weekly_test_a2.yaml",
    "schedule_weekly_test_a3.yaml",
    "schedule_weekly_test_a3_560t.yaml",
    "schedule_weekly_test_310p.yaml",
)
RESULT_ARTIFACT_PREFIX = "nightly-test-benchmark-results-"
AISBENCH_ARTIFACT_PREFIX = "aisbench-outputs-"
MERGED_ARTIFACT_NAMES = frozenset(
    {
        "nightly-a2",
        "nightly-a3",
        "nightly-a3-560t",
        "nightly-a5",
        "nightly-310p",
        "weekly-a2",
        "weekly-a3",
        "weekly-a3-560t",
        "weekly-a5",
        "weekly-310p",
    }
)
_DYNAMIC_SERVE_FLAGS = frozenset(
    {
        "--port",
        "--host",
        "--data-parallel-address",
        "--data-parallel-rpc-port",
        "--master-addr",
        "--master-port",
    }
)


class GitHubRequestError(RuntimeError):
    """Raised when a GitHub API request fails."""


class _CrossOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not forward GitHub credentials to a redirected object-storage host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_request is not None:
            old_url = urllib.parse.urlparse(req.full_url)
            new_url = urllib.parse.urlparse(newurl)
            if (old_url.scheme, old_url.netloc) != (new_url.scheme, new_url.netloc):
                new_request.remove_header("Authorization")
        return new_request


def _request_bytes(url: str, token: str = "", accept: str = "application/vnd.github+json") -> bytes:
    """Fetch a URL with optional GitHub bearer authentication."""
    headers = {
        "Accept": accept,
        "User-Agent": "vllm-ascend-perf-report",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_CrossOriginRedirectHandler())
    try:
        with opener.open(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise GitHubRequestError(f"GitHub request failed ({exc.code}) for {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise GitHubRequestError(f"GitHub request failed for {url}: {exc.reason}") from exc


def _request_json(url: str, token: str = "") -> dict[str, Any]:
    """Fetch and decode a JSON object from GitHub."""
    payload = json.loads(_request_bytes(url, token=token).decode("utf-8"))
    if not isinstance(payload, dict):
        raise GitHubRequestError(f"Expected a JSON object from {url}")
    return payload


class GitHubActionsClient:
    """Small read-only client for the GitHub Actions API."""

    def __init__(self, repository: str, token: str = "", api_root: str = API_ROOT):
        self.repository = repository
        self.token = token
        self.api_root = api_root.rstrip("/")

    def _repo_url(self, suffix: str) -> str:
        return f"{self.api_root}/repos/{self.repository}{suffix}"

    def get_run(self, run_id: int) -> dict[str, Any]:
        return _request_json(self._repo_url(f"/actions/runs/{run_id}"), self.token)

    def list_workflow_runs(self, workflow: str, limit: int) -> list[dict[str, Any]]:
        workflow_id = Path(workflow).name
        query = urllib.parse.urlencode({"status": "completed", "per_page": min(limit, 100)})
        url = self._repo_url(f"/actions/workflows/{urllib.parse.quote(workflow_id, safe='')}/runs?{query}")
        runs = _request_json(url, self.token).get("workflow_runs", [])
        return [run for run in runs if isinstance(run, dict)][:limit]

    def list_artifacts(self, run_id: int) -> list[dict[str, Any]]:
        artifacts: list[dict[str, Any]] = []
        for page in range(1, 11):
            query = urllib.parse.urlencode({"per_page": 100, "page": page})
            payload = _request_json(self._repo_url(f"/actions/runs/{run_id}/artifacts?{query}"), self.token)
            items = [item for item in payload.get("artifacts", []) if isinstance(item, dict)]
            artifacts.extend(items)
            if len(items) < 100:
                break
        return artifacts

    def download_artifact(self, artifact_id: int) -> bytes:
        return _request_bytes(
            self._repo_url(f"/actions/artifacts/{artifact_id}/zip"),
            token=self.token,
        )


def select_benchmark_artifacts(artifacts: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Prefer the merged benchmark artifact, otherwise use per-case artifacts."""
    available = [artifact for artifact in artifacts if not artifact.get("expired")]
    merged = [artifact for artifact in available if artifact.get("name") in MERGED_ARTIFACT_NAMES]
    if merged:
        return merged
    return [
        artifact
        for artifact in available
        if isinstance(artifact.get("name"), str) and artifact["name"].startswith(RESULT_ARTIFACT_PREFIX)
    ]


def select_aisbench_artifacts(
    artifacts: Sequence[Mapping[str, Any]], *, max_size_bytes: int
) -> list[Mapping[str, Any]]:
    """Select optional raw AISBench outputs within a size budget."""
    selected: list[Mapping[str, Any]] = []
    for artifact in artifacts:
        if artifact.get("expired"):
            continue
        name = artifact.get("name")
        if not isinstance(name, str) or not name.startswith(AISBENCH_ARTIFACT_PREFIX):
            continue
        size = artifact.get("size_in_bytes")
        if isinstance(size, (int, float)) and size > max_size_bytes:
            continue
        selected.append(artifact)
    return selected


def _iter_json_values(value: Any) -> Iterator[tuple[str, Any]]:
    """Yield all ``(relative_path, value)`` pairs from a local input."""
    if isinstance(value, Path):
        if value.is_dir():
            for path in sorted(value.rglob("*.json")):
                yield str(path.relative_to(value)), json.loads(path.read_text(encoding="utf-8"))
            return
        if value.suffix.lower() == ".zip":
            with zipfile.ZipFile(value) as archive:
                for name in sorted(archive.namelist()):
                    if _is_json_member(name):
                        yield name, json.loads(archive.read(name).decode("utf-8"))
            return
        if value.suffix.lower() == ".json":
            yield value.name, json.loads(value.read_text(encoding="utf-8"))
            return
        raise ValueError(f"Unsupported input path: {value}")


def _is_json_member(name: str) -> bool:
    return name.lower().endswith(".json") and not name.startswith("__MACOSX/") and not name.endswith("/")


def iter_archive_json(payload: bytes) -> Iterator[tuple[str, Any]]:
    """Yield JSON documents from an artifact zip without extracting it to disk."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in sorted(archive.namelist()):
            if _is_json_member(name):
                yield name, json.loads(archive.read(name).decode("utf-8"))


def _looks_like_benchmark_result(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("model_name"), str) and isinstance(value.get("tasks"), list)


def find_benchmark_results(document: Any) -> Iterator[dict[str, Any]]:
    """Find standardized benchmark-result objects anywhere in a JSON document."""
    if _looks_like_benchmark_result(document):
        yield document
        return
    if isinstance(document, dict):
        for value in document.values():
            yield from find_benchmark_results(value)
    elif isinstance(document, list):
        for value in document:
            yield from find_benchmark_results(value)


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        for suffix in ("token/s", "tokens/s", "ms", "s"):
            if text.lower().endswith(suffix):
                text = text[: -len(suffix)].strip()
                break
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _strip_cache_prefix(value: str, kind: str) -> str:
    """Strip local ModelScope cache prefixes from model or dataset names."""
    markers = (f"/modelscope/hub/{kind}/", f"modelscope/hub/{kind}/")
    for marker in markers:
        if marker in value:
            return value.split(marker, 1)[1]
    return value


def _normalize_hardware(value: str) -> str:
    """Normalize runner-style hardware labels such as ``linux-...-310p-8``."""
    lower = value.lower()
    if "310p" in lower:
        return "310P"
    for token, label in (("a2", "A2"), ("a3", "A3"), ("a5", "A5")):
        if token in lower:
            return label
    return value


def _infer_case_type(metrics: Mapping[str, Any]) -> str:
    keys = [str(key).lower() for key in metrics]
    if any("throughput" in key or key.startswith("benchmark_duration") for key in keys):
        return "performance"
    if any(key == "accuracy" or key.endswith("_accuracy") for key in keys):
        return "accuracy"
    if any("acceptance_rate" in key for key in keys):
        return "spec_decode"
    return "unknown"


def _normalize_command(command: str) -> list[str]:
    """Drop ephemeral service addresses and ports from a serve command."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    normalized: list[str] = []
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        if token in _DYNAMIC_SERVE_FLAGS:
            skip_next = True
            continue
        normalized.append(token)
    return normalized


def _normalize_serve_cmd(value: Any) -> Any:
    """Canonicalize the nested serve_cmd shapes emitted by SIT runners."""
    if isinstance(value, str):
        return _normalize_command(value)
    if isinstance(value, list):
        return [_normalize_serve_cmd(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _normalize_serve_cmd(value[key]) for key in sorted(value)}
    return value


def _workload_signature(
    *,
    model_name: str,
    hardware: str,
    dtype: str,
    features: Sequence[str],
    task_name: str,
    test_input: Mapping[str, Any],
    serve_cmd: Any,
) -> str:
    """Hash the fields that must match before two measurements are comparable."""
    payload = {
        "model_name": model_name,
        "hardware": hardware,
        "dtype": dtype,
        "features": list(features),
        "task_name": task_name,
        "test_input": dict(test_input),
        "serve_cmd": _normalize_serve_cmd(serve_cmd),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def normalize_benchmark_result(result: Mapping[str, Any], source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert one ``benchmark_results`` document into flat observations."""
    model_name = _strip_cache_prefix(str(result.get("model_name") or "unknown"), "models")
    hardware_raw = str(result.get("hardware") or "unknown")
    hardware = _normalize_hardware(hardware_raw)
    dtype = str(result.get("dtype") or "unknown")
    raw_features = result.get("feature", [])
    features = sorted(str(item) for item in raw_features) if isinstance(raw_features, list) else []
    serve_cmd = result.get("serve_cmd")
    observations: list[dict[str, Any]] = []
    for index, task in enumerate(result.get("tasks", [])):
        if not isinstance(task, dict):
            continue
        task_name = _strip_cache_prefix(str(task.get("name") or f"task-{index}"), "datasets")
        metrics = dict(task.get("metrics")) if isinstance(task.get("metrics"), dict) else {}
        test_input = dict(task.get("test_input")) if isinstance(task.get("test_input"), dict) else {}
        target = dict(task.get("target")) if isinstance(task.get("target"), dict) else {}
        observations.append(
            {
                "model": model_name,
                "hardware": hardware,
                "hardware_raw": hardware_raw,
                "dtype": dtype,
                "features": features,
                "vllm_version": str(result.get("vllm_version") or ""),
                "vllm_ascend_version": str(result.get("vllm_ascend_version") or ""),
                "task": task_name,
                "metrics": metrics,
                "case_type": _infer_case_type(metrics),
                "test_input": test_input,
                "target": target,
                "pass_fail": str(task.get("pass_fail") or result.get("pass_fail") or "unknown"),
                "workload_signature": _workload_signature(
                    model_name=model_name,
                    hardware=hardware,
                    dtype=dtype,
                    features=features,
                    task_name=task_name,
                    test_input=test_input,
                    serve_cmd=serve_cmd,
                ),
                "serve_cmd": serve_cmd,
                "source": dict(source),
            }
        )
    return observations


def _source_for_local(path: Path, file_name: str, repository: str) -> dict[str, Any]:
    return {
        "repository": repository,
        "workflow_name": "local",
        "workflow_path": "",
        "run_id": None,
        "run_attempt": None,
        "run_created_at": "",
        "run_conclusion": "",
        "run_url": "",
        "artifact_id": None,
        "artifact_name": path.name,
        "artifact_created_at": "",
        "file": file_name,
    }


def collect_from_local_inputs(inputs: Sequence[Path], repository: str = "") -> list[dict[str, Any]]:
    """Load benchmark results from local JSON files, directories, or artifact zips."""
    observations: list[dict[str, Any]] = []
    for path in inputs:
        for file_name, document in _iter_json_values(path):
            source = _source_for_local(path, file_name, repository)
            for result in find_benchmark_results(document):
                observations.extend(normalize_benchmark_result(result, source))
    return observations


def _github_source(
    run: Mapping[str, Any], artifact: Mapping[str, Any], file_name: str, repository: str
) -> dict[str, Any]:
    return {
        "repository": repository,
        "workflow_name": str(run.get("name") or ""),
        "workflow_path": str(run.get("path") or ""),
        "run_id": run.get("id"),
        "run_attempt": run.get("run_attempt"),
        "run_created_at": str(run.get("created_at") or ""),
        "run_conclusion": str(run.get("conclusion") or ""),
        "run_url": str(run.get("html_url") or ""),
        "artifact_id": artifact.get("id"),
        "artifact_name": str(artifact.get("name") or ""),
        "artifact_created_at": str(artifact.get("created_at") or ""),
        "file": file_name,
    }


def _task_basename(value: Any) -> str:
    return str(value or "").rstrip("/").rsplit("/", 1)[-1]


def _match_score(observation: Mapping[str, Any], record: Mapping[str, Any]) -> int:
    test_input = observation.get("test_input", {})
    raw_input = record.get("test_input", {})
    if not isinstance(test_input, Mapping) or not isinstance(raw_input, Mapping):
        return 0
    score = 0
    for key in ("num_prompts", "max_out_len", "batch_size", "request_rate"):
        if key in test_input and key in raw_input and float(test_input[key]) == float(raw_input[key]):
            score += 1
    return score


def enrich_with_raw_aisbench(
    observations: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Attach raw AISBench latency/concurrency metrics when a record matches."""
    by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for record in records:
        key = (str(record.get("model") or ""), _task_basename(record.get("task")))
        if all(key):
            by_key.setdefault(key, []).append(record)
    enriched: list[dict[str, Any]] = []
    for observation in observations:
        item = dict(observation)
        key = (str(item.get("model") or ""), _task_basename(item.get("task")))
        candidates = by_key.get(key, [])
        if candidates:
            best = max(candidates, key=lambda record: _match_score(observation, record))
            item["aisbench"] = dict(best.get("metrics") or {})
            if isinstance(best.get("test_input"), Mapping) and best["test_input"]:
                item["aisbench_test_input"] = dict(best["test_input"])
        enriched.append(item)
    return enriched


def _collapse_run_observations(
    observations: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Keep the newest artifact result for each workload within one run."""
    latest: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for observation in observations:
        source = observation.get("source", {})
        key = (
            observation.get("model"),
            observation.get("hardware"),
            observation.get("task"),
            observation.get("workload_signature"),
        )
        rank = (
            str(source.get("artifact_created_at") or ""),
            int(source.get("artifact_id") or 0),
        )
        current = latest.get(key)
        current_rank = (
            (
                str(current.get("source", {}).get("artifact_created_at") or ""),
                int(current.get("source", {}).get("artifact_id") or 0),
            )
            if current is not None
            else ("", 0)
        )
        if current is None or rank > current_rank:
            latest[key] = observation
    return list(latest.values())


def _collect_run(
    client: GitHubActionsClient,
    run: Mapping[str, Any],
    *,
    max_artifacts: int,
    repository: str,
    include_raw_aisbench: bool = False,
    max_raw_artifacts: int = 20,
    max_raw_artifact_mb: int = 20,
) -> list[dict[str, Any]]:
    all_artifacts = client.list_artifacts(int(run["id"]))
    artifacts = select_benchmark_artifacts(all_artifacts)
    observations: list[dict[str, Any]] = []
    for artifact in artifacts[:max_artifacts]:
        payload = client.download_artifact(int(artifact["id"]))
        for file_name, document in iter_archive_json(payload):
            source = _github_source(run, artifact, file_name, repository)
            for result in find_benchmark_results(document):
                observations.extend(normalize_benchmark_result(result, source))
    if include_raw_aisbench and observations:
        raw_artifacts = select_aisbench_artifacts(all_artifacts, max_size_bytes=max_raw_artifact_mb * 1024 * 1024)
        raw_records: list[dict[str, Any]] = []
        for artifact in raw_artifacts[:max_raw_artifacts]:
            raw_records.extend(parse_aisbench_archive(client.download_artifact(int(artifact["id"]))))
        observations = enrich_with_raw_aisbench(observations, raw_records)
    return _collapse_run_observations(observations)


def collect_from_github(
    client: GitHubActionsClient,
    *,
    workflows: Sequence[str],
    run_ids: Sequence[int],
    runs_per_workflow: int,
    max_artifacts_per_run: int,
    include_pr_runs: bool = False,
    include_raw_aisbench: bool = False,
    max_raw_artifacts_per_run: int = 20,
    max_raw_artifact_mb: int = 20,
) -> list[dict[str, Any]]:
    """Download benchmark artifacts for explicit runs or the latest workflow runs."""
    observations: list[dict[str, Any]] = []
    if run_ids:
        for run_id in run_ids:
            run = client.get_run(run_id)
            observations.extend(
                _collect_run(
                    client,
                    run,
                    max_artifacts=max_artifacts_per_run,
                    repository=client.repository,
                    include_raw_aisbench=include_raw_aisbench,
                    max_raw_artifacts=max_raw_artifacts_per_run,
                    max_raw_artifact_mb=max_raw_artifact_mb,
                )
            )
        return observations
    for workflow in workflows:
        found = 0
        for run in client.list_workflow_runs(workflow, 100):
            if not include_pr_runs and "(PR)" in str(run.get("name") or ""):
                continue
            run_observations = _collect_run(
                client,
                run,
                max_artifacts=max_artifacts_per_run,
                repository=client.repository,
                include_raw_aisbench=include_raw_aisbench,
                max_raw_artifacts=max_raw_artifacts_per_run,
                max_raw_artifact_mb=max_raw_artifact_mb,
            )
            if not run_observations:
                continue
            observations.extend(run_observations)
            found += 1
            if found >= runs_per_workflow:
                break
    return observations


def _observation_key(observation: Mapping[str, Any]) -> tuple[Any, ...]:
    source = observation.get("source", {})
    return (
        observation.get("model"),
        observation.get("hardware"),
        observation.get("task"),
        observation.get("workload_signature"),
        source.get("run_id"),
        source.get("run_attempt"),
        source.get("artifact_id"),
        source.get("artifact_name"),
        source.get("file"),
    )


def build_report(observations: Sequence[Mapping[str, Any]], repository: str = "") -> dict[str, Any]:
    """Deduplicate observations and wrap them in a stable report document."""
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for observation in observations:
        key = _observation_key(observation)
        if key not in deduped:
            deduped[key] = dict(observation)
    ordered = sorted(
        deduped.values(),
        key=lambda item: (
            str(item.get("model", "")).lower(),
            str(item.get("hardware", "")),
            str(item.get("task", "")),
            str(item.get("workload_signature", "")),
            str(item.get("source", {}).get("run_created_at", "")),
        ),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "repository": repository,
        "observation_count": len(ordered),
        "observations": ordered,
    }


def _latest_observations(observations: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Keep the newest observation for each model/config workload."""
    latest: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    for observation in observations:
        key = (
            str(observation.get("model", "")),
            str(observation.get("hardware", "")),
            str(observation.get("task", "")),
            str(observation.get("workload_signature", "")),
        )
        source = observation.get("source", {})
        rank = (
            str(source.get("run_created_at", "")),
            str(source.get("artifact_created_at", "")),
            str(source.get("run_id", "")),
            str(source.get("artifact_id", "")),
        )
        current = latest.get(key)
        current_rank = (
            (
                str(current.get("source", {}).get("run_created_at", "")),
                str(current.get("source", {}).get("artifact_created_at", "")),
                str(current.get("source", {}).get("run_id", "")),
                str(current.get("source", {}).get("artifact_id", "")),
            )
            if current is not None
            else ("", "", "", "")
        )
        if current is None or rank > current_rank:
            latest[key] = observation
    return sorted(
        latest.values(),
        key=lambda item: (str(item["model"]).lower(), str(item["hardware"]), str(item["task"])),
    )


def _metric_value(metrics: Mapping[str, Any], keys: Sequence[str]) -> tuple[str, float] | None:
    for key in keys:
        if key in metrics:
            value = _as_number(metrics[key])
            if value is not None:
                return key, value
    return None


def _primary_metric(metrics: Mapping[str, Any]) -> tuple[str, float] | None:
    preferred = ("Output_Token_Throughput(OTT)", "output_tps", "Output Token Throughput")
    found = _metric_value(metrics, preferred)
    if found is not None:
        return found
    for key, value in sorted(metrics.items()):
        lower = key.lower()
        if "output" in lower and "throughput" in lower:
            number = _as_number(value)
            if number is not None:
                return key, number
    return None


def _other_metrics(metrics: Mapping[str, Any], primary_key: str) -> str:
    items: list[str] = []
    for key, value in sorted(metrics.items()):
        if key == primary_key:
            continue
        number = _as_number(value)
        if number is None:
            continue
        if any(token in key.lower() for token in ("throughput", "duration")):
            items.append(f"{key}={number:.2f}")
        if len(items) == 3:
            break
    return ", ".join(items) if items else "-"


def _md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _format_number(value: float) -> str:
    return f"{value:.2f}"


def _source_link(source: Mapping[str, Any]) -> str:
    run_id = source.get("run_id")
    run_url = str(source.get("run_url") or "")
    if run_id and run_url:
        return f"[run {run_id}]({run_url})"
    return _md_escape(source.get("artifact_name") or "local")


def _markdown_row(item: Mapping[str, Any]) -> str:
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
    primary = _primary_metric(metrics)
    if primary is None:
        throughput = "-"
        other = _other_metrics(metrics, "")
    else:
        throughput = _format_number(primary[1])
        other = _other_metrics(metrics, primary[0])
    return (
        "| {model} | {hardware} | {dtype} | {task} | {throughput} | {other} | {passed} | `{signature}` | {source} |"
    ).format(
        model=_md_escape(item.get("model", "")),
        hardware=_md_escape(item.get("hardware", "")),
        dtype=_md_escape(item.get("dtype", "")),
        task=_md_escape(item.get("task", "")),
        throughput=throughput,
        other=_md_escape(other),
        passed=_md_escape(item.get("pass_fail", "unknown")),
        signature=_md_escape(item.get("workload_signature", "")),
        source=_source_link(item.get("source", {})),
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact human-readable report from the normalized document."""
    all_observations = [item for item in report.get("observations", []) if isinstance(item, dict)]
    observations = [item for item in all_observations if item.get("case_type") == "performance"]
    rows = _latest_observations(observations)
    lines = [
        "# vLLM Ascend performance snapshot",
        "",
        f"Generated at: `{report.get('generated_at', '')}`",
        "",
        f"Repository: `{report.get('repository', '')}`  ",
        f"Observations: {report.get('observation_count', 0)}  ",
        f"Performance observations: {len(observations)}  ",
        f"Latest performance rows: {len(rows)}",
        "",
        "> This snapshot is generated from CI benchmark artifacts. Compare rows only when their",
        "> hardware, workload, and configuration are equivalent. `workload_signature` identifies",
        "> observations that share the same model, hardware, task input, and serve configuration.",
        "",
    ]
    if not rows:
        lines.extend(["No benchmark results were found in the selected artifacts.", ""])
        return "\n".join(lines)
    lines.extend(
        [
            "| Model | Hardware | Dtype | Task | Output tok/s | Other metrics | Pass | Signature | Source |",
            "| --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for item in rows:
        lines.append(_markdown_row(item))
    lines.append("")
    return "\n".join(lines)


def _write_report(report: Mapping[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "latest.json"
    markdown_path = output_dir / "latest.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect and summarize vLLM Ascend benchmark artifacts.")
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY, help="GitHub repository in owner/name form.")
    parser.add_argument(
        "--token",
        default=os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or "",
        help="GitHub token. Defaults to GITHUB_TOKEN or GH_TOKEN.",
    )
    parser.add_argument(
        "--workflow",
        action="append",
        dest="workflows",
        help="Workflow file name to inspect. Repeat for multiple workflows. Defaults to nightly and weekly workflows.",
    )
    parser.add_argument(
        "--runs-per-workflow",
        type=int,
        default=1,
        help="Number of recent completed runs with benchmark artifacts to collect per workflow.",
    )
    parser.add_argument("--run-id", action="append", type=int, help="Specific Actions run ID. May be repeated.")
    parser.add_argument(
        "--include-pr-runs",
        action="store_true",
        help="Include runs whose display name contains '(PR)' when scanning workflows.",
    )
    parser.add_argument(
        "--include-raw-aisbench",
        action="store_true",
        help="Also parse aisbench-outputs-* artifacts for concurrency, token lengths, and latency.",
    )
    parser.add_argument(
        "--max-raw-artifacts-per-run",
        type=int,
        default=20,
        help="Maximum raw AISBench artifacts to download per run.",
    )
    parser.add_argument(
        "--max-raw-artifact-mb",
        type=int,
        default=20,
        help="Skip raw AISBench artifacts larger than this size in MB.",
    )
    parser.add_argument("--input", action="append", type=Path, help="Local artifact zip, directory, or JSON file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perf-report"),
        help="Directory for latest.json/latest.md.",
    )
    parser.add_argument("--max-artifacts-per-run", type=int, default=10, help="Safety cap for artifacts per run.")
    parser.add_argument("--api-root", default=API_ROOT, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.runs_per_workflow < 1:
        raise SystemExit("--runs-per-workflow must be >= 1")
    if args.max_artifacts_per_run < 1:
        raise SystemExit("--max-artifacts-per-run must be >= 1")
    if args.max_raw_artifacts_per_run < 1:
        raise SystemExit("--max-raw-artifacts-per-run must be >= 1")
    if args.max_raw_artifact_mb < 1:
        raise SystemExit("--max-raw-artifact-mb must be >= 1")
    observations: list[dict[str, Any]] = []
    try:
        if args.input:
            observations.extend(collect_from_local_inputs(args.input, repository=args.repository))
        if not args.input or args.run_id or args.workflows:
            client = GitHubActionsClient(args.repository, token=args.token, api_root=args.api_root)
            workflows = args.workflows or ([] if args.input else list(DEFAULT_WORKFLOWS))
            observations.extend(
                collect_from_github(
                    client,
                    workflows=workflows,
                    run_ids=args.run_id or [],
                    runs_per_workflow=args.runs_per_workflow,
                    max_artifacts_per_run=args.max_artifacts_per_run,
                    include_pr_runs=args.include_pr_runs,
                    include_raw_aisbench=args.include_raw_aisbench,
                    max_raw_artifacts_per_run=args.max_raw_artifacts_per_run,
                    max_raw_artifact_mb=args.max_raw_artifact_mb,
                )
            )
    except (GitHubRequestError, ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = build_report(observations, repository=args.repository)
    json_path, markdown_path = _write_report(report, args.output_dir)
    print(f"Wrote {json_path} and {markdown_path} ({report['observation_count']} observations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
