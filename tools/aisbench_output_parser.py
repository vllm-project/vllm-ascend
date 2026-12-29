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

"""Parse raw AISBench performance outputs from workflow artifacts.

The raw ``aisbench-outputs-*`` artifacts contain the latency distributions and
concurrency statistics that the small ``benchmark_results`` summary drops.  It
is deliberately separate from the collector so the larger raw artifacts remain
optional.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from typing import Any, Iterator, Mapping

_CSV_TO_STAT = {
    "Average": "average",
    "Min": "min",
    "Max": "max",
    "Median": "median",
    "P75": "p75",
    "P90": "p90",
    "P99": "p99",
}


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text.rstrip("%"))
    except ValueError:
        first = text.split()[0].rstrip("%")
        try:
            return float(first)
        except ValueError:
            return None


def _as_ms(value: Any) -> float | None:
    number = _as_number(value)
    if number is None:
        return None
    parts = str(value).strip().lower().split()
    if parts and parts[-1] in {"s", "sec", "second", "seconds"}:
        return number * 1000
    return number


def _strip_cache_prefix(value: str, kind: str) -> str:
    for marker in (f"/modelscope/hub/{kind}/", f"modelscope/hub/{kind}/"):
        if marker in value:
            return value.split(marker, 1)[1]
    return value


def _task_basename(value: str) -> str:
    return value.rstrip("/").rsplit("/", 1)[-1]


def _quoted_assignments(text: str, key: str) -> Iterator[str]:
    for quote in ("'", '"'):
        needle = f"{key}={quote}"
        start = 0
        while True:
            index = text.find(needle, start)
            if index < 0:
                break
            value_start = index + len(needle)
            value_end = text.find(quote, value_start)
            if value_end < 0:
                break
            yield text[value_start:value_end]
            start = value_end + 1


def _numeric_assignments(text: str, key: str) -> Iterator[float]:
    start = 0
    while True:
        index = text.find(f"{key}=", start)
        if index < 0:
            return
        value_start = index + len(key) + 1
        value_end = value_start
        while value_end < len(text) and text[value_end] not in ",\n\r]}" and text[value_end] not in " \t":
            value_end += 1
        value = text[value_start:value_end].strip().strip("'\"")
        number = _as_number(value)
        if number is not None:
            yield number
        start = value_end + 1


def _parse_config(text: str) -> dict[str, Any]:
    model = next((value for value in _quoted_assignments(text, "model") if value), "")
    dataset = next(
        (value for value in _quoted_assignments(text, "path") if "/datasets/" in value or "datasets/" in value),
        "",
    )
    numbers: dict[str, float | None] = {}
    for key in ("batch_size", "max_out_len", "request_rate", "num_prompts"):
        numbers[key] = next(iter(reversed(list(_numeric_assignments(text, key)))), None)
    return {
        "model": _strip_cache_prefix(model, "models"),
        "task": _task_basename(dataset),
        "test_input": {key: value for key, value in numbers.items() if value is not None},
    }


def _metric_total(document: Mapping[str, Any], key: str) -> Any:
    value = document.get(key)
    if isinstance(value, Mapping):
        return value.get("total")
    return value


def _parse_perf_json(document: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "requests": {
            "total": _as_number(_metric_total(document, "Total Requests")),
            "success": _as_number(_metric_total(document, "Success Requests")),
            "failed": _as_number(_metric_total(document, "Failed Requests")),
        },
        "concurrency": {
            "average": _as_number(_metric_total(document, "Concurrency")),
            "max": _as_number(_metric_total(document, "Max Concurrency")),
        },
        "duration_ms": _as_ms(_metric_total(document, "Benchmark Duration")),
        "throughput": {
            "request_per_s": _as_number(_metric_total(document, "Request Throughput")),
            "input_token_per_s": _as_number(_metric_total(document, "Input Token Throughput")),
            "output_token_per_s": _as_number(_metric_total(document, "Output Token Throughput")),
            "total_token_per_s": _as_number(_metric_total(document, "Total Token Throughput")),
        },
        "tokens": {
            "input_total": _as_number(_metric_total(document, "Total Input Tokens")),
            "output_total": _as_number(_metric_total(document, "Total Generated Tokens")),
        },
    }


def _parse_stat_row(row: Mapping[str, str], *, latency: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column, key in _CSV_TO_STAT.items():
        value = row.get(column)
        result[key] = _as_ms(value) if latency else _as_number(value)
    result["n"] = _as_number(row.get("N"))
    return result


def _parse_perf_csv(text: str) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    metrics: dict[str, Any] = {}
    for row in reader:
        name = (row.get("Performance Parameters") or "").strip()
        if name in {"E2EL", "TTFT", "TPOT", "ITL"}:
            metrics[f"{name.lower()}_ms"] = _parse_stat_row(row, latency=True)
        elif name in {"InputTokens", "OutputTokens"}:
            key = "input_tokens" if name == "InputTokens" else "output_tokens"
            metrics[key] = _parse_stat_row(row)
    return metrics


def _find_member(names: list[str], member: str) -> str | None:
    return member if member in names else None


def _config_for_performance(names: list[str], performance_member: str) -> str | None:
    prefix = performance_member.split("/performances/", 1)[0]
    configs = sorted(name for name in names if name.startswith(prefix + "/configs/") and name.endswith(".py"))
    return configs[0] if configs else None


def parse_aisbench_archive(payload: bytes) -> list[dict[str, Any]]:
    """Extract performance observations and latency distributions from an artifact."""
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        name_set = set(names)
        for member in sorted(names):
            if "/performances/" not in member or not member.endswith(".json"):
                continue
            csv_member = _find_member(name_set, member[:-5] + ".csv")
            config_member = _config_for_performance(names, member)
            if csv_member is None or config_member is None:
                continue
            config = _parse_config(archive.read(config_member).decode("utf-8", errors="replace"))
            if not config["model"] or not config["task"]:
                continue
            document = json.loads(archive.read(member).decode("utf-8"))
            metrics = _parse_perf_json(document)
            metrics.update(_parse_perf_csv(archive.read(csv_member).decode("utf-8-sig", errors="replace")))
            records.append({**config, "metrics": metrics})
    return records
