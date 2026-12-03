# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sample server scheduler gauges during the timed benchmark window.

These observations describe running/waiting requests at polling instants, not
the exact batch size of every device step. Missing observations stay missing.
"""

import json
import math
import statistics
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

DEFAULT_INTERVAL_SECONDS = 0.5
DEFAULT_TIMEOUT_SECONDS = 2.0
GAUGE_NAMES = ("vllm:num_requests_running", "vllm:num_requests_waiting")
CACHE_CONFIG_NAME = "vllm:cache_config_info"
SCOPE = (
    "Sampled server scheduler running/waiting requests, summed across DP engines; "
    "arithmetic means over valid snapshots, not exact per-step device batch sizes. "
    "Sampled peaks can miss activity between polls."
)


def _parse_labels(text):
    labels = {}
    position = 0
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        name_start = position
        while position < len(text) and (
            text[position].isascii() and (text[position].isalnum() or text[position] == "_")
        ):
            position += 1
        name = text[name_start:position]
        if not name or name[0].isdigit() or name in labels:
            raise ValueError("Malformed or duplicate Prometheus label")
        if text[position : position + 2] != '="':
            raise ValueError("Malformed Prometheus label assignment")
        position += 2
        value = []
        while position < len(text) and text[position] != '"':
            character = text[position]
            if character == "\\":
                position += 1
                if position == len(text) or text[position] not in ("\\", '"', "n"):
                    raise ValueError("Unsupported Prometheus label escape")
                character = "\n" if text[position] == "n" else text[position]
            elif character in ("\n", "\r"):
                raise ValueError("Unescaped newline in Prometheus label")
            value.append(character)
            position += 1
        if position == len(text):
            raise ValueError("Unterminated Prometheus label")
        labels[name] = "".join(value)
        position += 1
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text):
            if text[position] != ",":
                raise ValueError("Malformed Prometheus label separator")
            position += 1
    return labels


def _parse_sample(line, name):
    suffix = line[len(name) :]
    labels = {}
    if suffix.startswith("{"):
        label_text, closing, suffix = suffix[1:].rpartition("}")
        if not closing:
            raise ValueError("Unclosed Prometheus label set")
        labels = _parse_labels(label_text)
    if not suffix or not suffix[0].isspace():
        raise ValueError("Missing separator before Prometheus sample value")
    fields = suffix.split()
    if len(fields) not in (1, 2):
        raise ValueError("Malformed Prometheus sample")
    return labels, fields[0]


def parse_metrics(text, model, *, expected_engines=1):
    """Parse a complete target-model snapshot; never sum another model's gauges."""
    if type(expected_engines) is not int or expected_engines < 1:
        raise ValueError("expected_engines must be a positive integer")
    if not isinstance(model, str) or not model:
        raise ValueError("A nonempty target model name is required")
    expected = {str(index) for index in range(expected_engines)}
    gauges = {name: {} for name in GAUGE_NAMES}
    configs = {}
    errors = []
    observed_models = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name = stripped.partition("{")[0].split(maxsplit=1)[0]
        if name not in (*GAUGE_NAMES, CACHE_CONFIG_NAME):
            continue
        try:
            labels, raw_value = _parse_sample(stripped, name)
            engine = labels.get("engine")
            observed_model = labels.get("model_name")
            if observed_model is not None:
                observed_models.add(observed_model)
            if name in GAUGE_NAMES and observed_model != model:
                continue
            if name == CACHE_CONFIG_NAME and observed_model not in (None, model):
                continue
            if engine not in expected:
                raise ValueError(f"Unexpected or missing engine label: {engine!r}")
            value = float(raw_value)
            if not math.isfinite(value) or value < 0 or not value.is_integer():
                raise ValueError(f"Invalid gauge value: {raw_value!r}")
            if name == CACHE_CONFIG_NAME:
                if value != 1:
                    raise ValueError("cache_config_info value must equal one")
                if engine in configs:
                    raise ValueError(f"Duplicate cache_config_info for engine {engine}")
                configs[engine] = labels
            else:
                if engine in gauges[name]:
                    raise ValueError(f"Duplicate {name} for engine {engine}")
                gauges[name][engine] = int(value)
        except ValueError as error:
            errors.append(f"{name}: {error}")
    for name, values in gauges.items():
        if set(values) != expected:
            errors.append(f"{name}: missing engines {sorted(expected - set(values))} for model {model!r}")
    valid = not errors
    per_engine = {
        engine: {"running": gauges[GAUGE_NAMES[0]][engine], "waiting": gauges[GAUGE_NAMES[1]][engine]}
        for engine in sorted(expected)
        if all(engine in gauges[name] for name in GAUGE_NAMES)
    }
    # CacheConfig info has no model_name in vLLM v0.30.0. Associate it only
    # after the target model's engine gauges have established its identity.
    associated_configs = configs if valid else {}
    prefix_flags = {item.get("enable_prefix_caching", "").lower() for item in associated_configs.values()}
    prefix_enabled = None
    if len(associated_configs) == expected_engines and len(prefix_flags) == 1:
        flag = next(iter(prefix_flags))
        prefix_enabled = {"true": True, "false": False, "1": True, "0": False}.get(flag)
    common_config = {}
    for key in ("block_size", "max_model_len"):
        values = {item.get(key) for item in associated_configs.values()}
        if len(associated_configs) == expected_engines and len(values) == 1:
            value = next(iter(values))
            if value is not None and value.isdigit() and int(value) > 0:
                common_config[key] = int(value)
    return {
        "valid": valid,
        "errors": errors,
        "observed_models": sorted(observed_models),
        "running": sum(item["running"] for item in per_engine.values()) if valid else None,
        "waiting": sum(item["waiting"] for item in per_engine.values()) if valid else None,
        "per_engine": per_engine,
        "cache_config": {
            "enable_prefix_caching": prefix_enabled,
            **common_config,
            "per_engine": associated_configs,
        },
    }


def fetch_metrics(base_url, timeout=DEFAULT_TIMEOUT_SECONDS):
    url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    with urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8")


class MetricsSampler:
    """Context-managed polling with optional raw JSONL evidence on disk.

    Start this context after warmup and stop it after timed requests. Pass their
    perf_counter() boundaries to summary() when an exact window is available.
    """

    def __init__(
        self,
        base_url,
        model,
        *,
        expected_engines=1,
        interval=DEFAULT_INTERVAL_SECONDS,
        timeout=DEFAULT_TIMEOUT_SECONDS,
        snapshot_path=None,
        fetcher=fetch_metrics,
        clock=time.perf_counter,
    ):
        if not isinstance(model, str) or not model or type(expected_engines) is not int or expected_engines < 1:
            raise ValueError("A model and positive expected_engines are required")
        if not all(math.isfinite(value) and value > 0 for value in (interval, timeout)):
            raise ValueError("interval and timeout must be finite positive seconds")
        self.base_url = base_url
        self.model = model
        self.expected_engines = expected_engines
        self.interval = interval
        self.timeout = timeout
        self.snapshot_path = Path(snapshot_path) if snapshot_path is not None else None
        self.fetcher = fetcher
        self.clock = clock
        self.samples = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._output = None

    def sample_once(self):
        started = self.clock()
        record = {"started": started, "utc": datetime.now(UTC).isoformat()}
        try:
            raw = self.fetcher(self.base_url, self.timeout)
            record["raw"] = raw
            record["metrics"] = parse_metrics(raw, self.model, expected_engines=self.expected_engines)
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        finished = self.clock()
        record.update({"finished": finished, "timestamp": (started + finished) / 2})
        with self._lock:
            if self._output is not None:
                try:
                    self._output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    self._output.flush()
                except OSError as error:
                    record["error"] = f"Snapshot write failed: {type(error).__name__}: {error}"
                    self.samples.append(record)
                else:
                    self.samples.append({key: value for key, value in record.items() if key != "raw"})
            else:
                self.samples.append(record)
        return record

    def _poll(self):
        while not self._stop.wait(self.interval):
            self.sample_once()

    def start(self):
        if self._thread is not None:
            raise RuntimeError("MetricsSampler cannot be restarted")
        if self.snapshot_path is not None:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            self._output = self.snapshot_path.open("x", encoding="utf-8")
        try:
            self.sample_once()
            self._thread = threading.Thread(target=self._poll, name="benchmark-metrics", daemon=True)
            self._thread.start()
        except BaseException:
            if self._output is not None:
                self._output.close()
                self._output = None
            raise
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._output is not None:
            self._output.close()
            self._output = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def summary(self, started=None, ended=None):
        if started is not None and ended is not None and ended < started:
            raise ValueError("ended must not precede started")
        with self._lock:
            samples = [
                item
                for item in self.samples
                if (started is None or item["timestamp"] >= started) and (ended is None or item["timestamp"] <= ended)
            ]
        valid = [item["metrics"] for item in samples if item.get("metrics", {}).get("valid") and "error" not in item]
        errors = [
            {
                "timestamp": item["timestamp"],
                "errors": [item["error"]] if "error" in item else item["metrics"]["errors"],
            }
            for item in samples
            if "error" in item or not item.get("metrics", {}).get("valid")
        ]
        result = {
            "availability": "unavailable" if not valid else ("partial" if errors else "available"),
            "sample_count": len(valid),
            "attempt_count": len(samples),
            "error_count": len(errors),
            "interval_seconds": self.interval,
            "mean_method": "arithmetic_mean_of_valid_snapshots",
            "scope": SCOPE,
            "snapshot_file": str(self.snapshot_path) if self.snapshot_path is not None else None,
            "errors": errors,
            "cache_config": valid[-1]["cache_config"] if valid else None,
            "per_engine": {},
        }
        for kind in ("running", "waiting"):
            values = [item[kind] for item in valid]
            result[f"server_{kind}_mean"] = statistics.mean(values) if values else None
            result[f"server_{kind}_peak"] = max(values) if values else None
        for index in range(self.expected_engines):
            engine = str(index)
            row = {}
            for kind in ("running", "waiting"):
                values = [item["per_engine"][engine][kind] for item in valid]
                row[f"{kind}_mean"] = statistics.mean(values) if values else None
                row[f"{kind}_peak"] = max(values) if values else None
            result["per_engine"][engine] = row
        return result
