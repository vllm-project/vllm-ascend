# Adapted from https://github.com/vllm-project/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py

# SPDX-License-Identifier: Apache-2.0
#
# Tutorial: Using the Load Balance Proxy Server Example
#
# This proxy server is designed to distribute requests between multiple
# "prefiller" and "decoder" backend servers for large language model inference.
# It is useful for scaling out inference workloads and balancing load across
# multiple backend instances.
#
# Features:
# - Load balances requests to multiple prefiller and decoder servers.
# - Supports OpenAI-compatible /v1/completions and /v1/chat/completions endpoints.
# - Streams responses from backend servers to clients.
#
# Prerequisites:
# - Python 3.10+
# - Install dependencies:
#     pip install fastapi<0.124.0 httpx uvicorn vllm
#
# Step 1: Start Your Backend Servers
# ----------------------------------
# You need to have at least one prefiller and one decoder backend running.
# These can be mock servers or actual vLLM servers.
#
# For testing, you can use the provided mock server:
#
#   vllm serve --host 0.0.0.0 --port 8100 ... # Prefiller 1
#   vllm serve --host 0.0.0.0 --port 8101 ... # Prefiller 2
#   vllm serve --host 0.0.0.0 --port 8200 ... # Decoder 1
#   vllm serve --host 0.0.0.0 --port 8201 ... # Decoder 2
#
# Step 2: Start the Proxy Server
# ------------------------------
# Run the proxy server, specifying the host/port for each prefiller and decoder:
#
#   python load_balance_proxy_server_example.py \
#     --host 0.0.0.0 --port 9000 --workers 2 \
#     --prefiller-hosts 127.0.0.1 127.0.0.1 \
#     --prefiller-ports 8100 8101 \
#     --decoder-hosts 127.0.0.1 127.0.0.1 \
#     --decoder-ports 8200 8201
#
# This will start the proxy on port 9000, load balancing between two prefiller
# and two decoder servers.
#
# Step 3: Send a Request to the Proxy
# -----------------------------------
# You can now send OpenAI-compatible requests to the proxy. For example:
#
#   curl -X POST http://localhost:9000/v1/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#           "model": "your-model",
#           "prompt": "The quick brown fox jumps over the lazy dog",
#           "max_tokens": 16
#         }'
#
# Or for chat completions:
#
#   curl -X POST http://localhost:9000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#           "model": "your-model",
#           "messages": [{"role": "user", "content": "Hello!"}],
#           "max_tokens": 16
#         }'
#
# Step 4: Health Check
# --------------------
# To check if the proxy is running and see how many backend instances are
# connected, use:
#
#   curl http://localhost:9000/healthcheck
#
# This will return a JSON object with the status and the number of prefiller
# and decoder instances.
#
# Step 5: Add or Remove Prefiller or Decoder Instances (Optional)
# ---------------------------------------------------------------
# You can add or remove prefiller or decoder instances after the proxy is started.
# For example, add 2 prefiller instances:
#
#   curl -X POST http://localhost:9000/instances/add \
#     -H "Content-Type: application/json" \
#     -d '{
#           "type": "prefill",
#           "instances": ["127.0.0.1:8102", "127.0.0.1:8103"]
#         }'
#
# or remove 1 decoder instance:
#
#   curl -X POST http://localhost:9000/instances/remove \
#     -H "Content-Type: application/json" \
#     -d '{
#           "type": "decode",
#           "instances": "127.0.0.1:8201"
#         }'
#
# This will return a JSON object with the adding or removing info
# and the current prefiller and decoder instances.
#
# When adding instances, if the instances are not started,
# the proxy will wait and try until the instances to be started
# or exceeding the number of attempts
#
# Step 6: Prometheus Metrics
# --------------------------
# The proxy exposes Prometheus metrics in text exposition format on:
#
#   curl http://localhost:9000/metrics
#
# They cover the proxy-level signals that the backends cannot report: scheduling
# load per instance, in-flight requests, recompute fallbacks and the timing split
# between the prefiller leg and the KV-transfer leg of a request. All values are
# aggregated inside the shared scheduler, so they stay correct with
# `--workers > 1` and no PROMETHEUS_MULTIPROC_DIR setup is required.
#
# Every admitted request is counted once in `pd_proxy_requests_total`, including
# one that fails in the prefiller leg or before the decode stream is opened, and
# `pd_proxy_requests_failed_total{stage}` says where it stopped.
#
# A typical scrape configuration looks like:
#
#   - job_name: pd-proxy
#     static_configs:
#       - targets: ["127.0.0.1:9000"]
#         labels: {role: proxy}
#
# The response also merges the `vllm:*` metrics of every registered prefiller
# and decoder (relabelled with `role` and `instance`) so Prometheus does not need
# to know how many backend instances exist or where they are. The merge is
# refreshed in the background every `--metrics-scrape-interval` seconds (default
# 5, 0 disables it). Hardware and runtime namespaces such as `npu_*`, `node_*`,
# `process_*` and `python_*` are dropped before merging; see
# `--metrics-exclude-prefix`. NPU metrics still come from npu-exporter (port
# 8082) on every node.
#
# Notes:
# - You can scale the number of prefiller and decoder servers as needed.
# - The proxy will round-robin requests to balance load.
# - For production, ensure your backend servers are robust and secure.
#
# For more details, see the code and comments in this file.

import argparse
import asyncio
import base64
import functools
import hashlib
import heapq
import inspect
import ipaddress
import json
import logging
import math
import os
import select
import socket
import stat
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import ExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any, NamedTuple, cast

import httpx
import regex as re
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client.parser import text_string_to_metric_families
from uvicorn.supervisors import Multiprocess

SSE_FRAME_SEPARATOR = re.compile(rb"\r?\n\r?\n")


class SSEFrame(NamedTuple):
    payload: dict | None
    is_sse: bool
    raw: bytes


class SSEFrameParser:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self._is_sse: bool | None = None
        self._done = False

    @property
    def pending(self) -> bytes:
        return bytes(self._buffer)

    def feed(self, chunk: bytes) -> list[SSEFrame]:
        if self._done:
            return []
        self._buffer.extend(chunk)
        if self._is_sse is None:
            prefix = self._buffer.lstrip()
            if not prefix:
                return []
            # JSON responses start with an object/array. All other prefixes
            # may be partial SSE field names (data, event, id, or a comment).
            self._is_sse = prefix[:1] not in (b"{", b"[")
        if not self._is_sse:
            return []

        frames = []
        start = 0
        while match := SSE_FRAME_SEPARATOR.search(self._buffer, start):
            raw = bytes(self._buffer[start : match.end()])
            start = match.end()
            frame = self._decode_frame(raw)
            if frame is not None:
                frames.append(frame)
            if self._done:
                self._buffer.clear()
                return frames
        # Compact once per network chunk, rather than copying the remaining
        # buffer for every frame in a coalesced read.
        if start:
            del self._buffer[:start]
        return frames

    def flush(self) -> SSEFrame | None:
        raw = bytes(self._buffer)
        self._buffer.clear()
        if not raw.strip():
            return None
        if not self._is_sse:
            # A truncated or non-object plain JSON body is not a complete
            # document; the caller decides what an EOF without one means.
            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None
            if not isinstance(payload, dict):
                return None
            return SSEFrame(payload, False, raw)
        # Preserve the existing tolerance for a valid final event without a
        # blank line, but never expose a partial JSON event to the client.
        return self._decode_frame(raw.rstrip(b"\r\n") + b"\n\n")

    def _decode_frame(self, raw: bytes) -> SSEFrame | None:
        data = []
        for line in raw.splitlines():
            if line.startswith(b"data:"):
                value = line[5:]
                data.append(value[1:] if value.startswith(b" ") else value)
        if not data:
            return SSEFrame(None, True, raw)
        value = b"\n".join(data).strip()
        if value == b"[DONE]":
            self._done = True
            return SSEFrame(None, True, raw)
        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        return SSEFrame(payload, True, raw)


async def iter_response_frames(source: AsyncGenerator[bytes, None]) -> AsyncGenerator[SSEFrame, None]:
    """Yield complete events, and flush non-streaming JSON at clean EOF only."""
    parser = SSEFrameParser()
    async with aclosing(source):
        async for chunk in source:
            for frame in parser.feed(chunk):
                yield frame
        final_frame = parser.flush()
        if final_frame is not None:
            yield final_frame


logger = logging.getLogger(__name__)

_PROBE_CONNECTIONS = 32
_PROBE_TIMEOUT = 1

try:
    import uvloop  # type: ignore[import-not-found]
    from uvloop import Loop as _Loop  # type: ignore[import-not-found]

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    from asyncio import SelectorEventLoop as _Loop


class ServerRole(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass
class InstanceInfo:
    request_id: str
    prefiller_key: str
    prefiller_score: float
    decoder_key: str
    decoder_score: float
    decoder_host: str
    decoder_port: int
    prefiller_cached_tokens: int | None = None
    decoder_released: bool = False


TAINT_PRIORITY = 1e15
# Adding and releasing several loads can leave a balance a few rounding steps
# below the released load; only a larger excess is reported as an over-release.
LOAD_ROUNDING_TOLERANCE = 1e-6


def extract_cached_tokens(response_json: dict) -> int | None:
    usage = response_json.get("usage") or {}
    prompt_tokens_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = prompt_tokens_details.get("cached_tokens")
    return cached_tokens if isinstance(cached_tokens, int) else 0


def update_cached_tokens_in_chunk(chunk_json: dict, cached_tokens: int | None) -> bool:
    if cached_tokens is None:
        return False
    usage = chunk_json.get("usage")
    if not isinstance(usage, dict):
        return False
    prompt_tokens_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_tokens_details, dict):
        prompt_tokens_details = {}
    usage["prompt_tokens_details"] = prompt_tokens_details
    prompt_tokens_details["cached_tokens"] = cached_tokens
    return True


def encode_response_chunk(chunk_json: dict, is_sse: bool) -> bytes:
    chunk = json.dumps(chunk_json, ensure_ascii=False).encode("utf-8")
    return b"data: " + chunk + b"\n\n" if is_sse else chunk


class IncompleteNonStreamResponseError(RuntimeError):
    """Raised when a non-streaming decode backend ends its response without a
    complete JSON document (empty, sentinel-only or truncated body)."""


global_args: argparse.Namespace | None = None
shared_scheduler: "SharedProxyScheduler | None" = None
runtime: "WorkerRuntime | None" = None


@dataclass
class BackendServer:
    host: str
    port: int
    ordinal: int
    active_tokens: float = 0.0
    active_kv_cache: float = 0.0
    heap_seq: int = 0


@dataclass
class RolePools:
    """Per-role scheduling state: live servers, priority heap, and drain-isolated keys."""

    servers: dict[str, BackendServer] = field(default_factory=dict)
    heap: list[tuple[float, int, int, str]] = field(default_factory=list)
    tainted: set[str] = field(default_factory=set)


PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Counter families: name -> (help text, label names). Counters without labels
# are pre-registered with a zero sample so that rate()/increase() have a series
# from the very first scrape.
PROXY_COUNTERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "pd_proxy_requests_total": ("Client requests handled by the proxy, by final result.", ("result",)),
    "pd_proxy_requests_failed_total": (
        "Client requests that failed, by pipeline stage.",
        ("stage",),
    ),
    "pd_proxy_recompute_total": ("Recompute fallbacks triggered by stop_reason=recomputed.", ()),
    "pd_proxy_completion_tokens_total": ("Completion tokens streamed back to clients.", ()),
    "pd_proxy_instance_pick_total": ("Scheduling decisions per backend instance.", ("role", "instance")),
    "pd_proxy_instances_added_total": ("Backend instances added at runtime.", ("role",)),
    "pd_proxy_instances_removed_total": ("Backend instances removed at runtime.", ("role",)),
}

# Histogram families: name -> (help text, bucket upper bounds).
# ``pd_proxy_request_seconds`` deliberately carries no ``result`` label: it
# measures every admitted request, failures included, while the outcome split
# comes from ``pd_proxy_requests_total`` without multiplying histogram series.
PROXY_HISTOGRAMS: dict[str, tuple[str, tuple[float, ...]]] = {
    "pd_proxy_prefill_seconds": (
        "Proxy scheduling plus prefiller round trip, measured on the first attempt of a request.",
        (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    ),
    "pd_proxy_kv_wait_seconds": (
        "Time from the prefiller reply to the first decode chunk, i.e. decoder queueing plus KV transfer.",
        (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    ),
    "pd_proxy_request_seconds": (
        "End-to-end time a client request spends inside the proxy, including recompute retries.",
        (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
    ),
}


@dataclass
class HistogramState:
    """Cumulative bucket counts for one histogram family."""

    upper_bounds: tuple[float, ...]
    counts: list[int]
    total: float = 0.0
    observations: int = 0

    def observe(self, value: float) -> None:
        self.total += value
        self.observations += 1
        for index, upper_bound in enumerate(self.upper_bounds):
            if value <= upper_bound:
                self.counts[index] += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "upper_bounds": list(self.upper_bounds),
            "counts": list(self.counts),
            "total": self.total,
            "observations": self.observations,
        }


class ProxyMetrics:
    """Counters and histograms owned by the parent process.

    The state lives next to ``SharedProxyScheduler`` so that every uvicorn worker
    reports into the same instance. Workers only send observations over the
    existing manager RPC channel, and ``/metrics`` reads one picklable snapshot,
    which keeps the numbers consistent without PROMETHEUS_MULTIPROC_DIR.
    All mutating methods are called while holding the scheduler lock.
    """

    def __init__(self) -> None:
        self._counters: dict[str, dict[tuple[str, ...], float]] = {
            name: {(): 0.0} for name, (_, labelnames) in PROXY_COUNTERS.items() if not labelnames
        }
        self._histograms: dict[str, HistogramState] = {
            name: HistogramState(bounds, [0] * len(bounds)) for name, (_, bounds) in PROXY_HISTOGRAMS.items()
        }

    def inc(self, name: str, amount: float = 1.0, **labels: str) -> None:
        labelnames = PROXY_COUNTERS[name][1]
        key = tuple(labels[label] for label in labelnames)
        series = self._counters.setdefault(name, {})
        series[key] = series.get(key, 0.0) + amount

    def observe(self, name: str, value: float) -> None:
        self._histograms[name].observe(value)

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": {name: dict(series) for name, series in self._counters.items()},
            "histograms": {name: state.snapshot() for name, state in self._histograms.items()},
        }


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    rendered = ",".join(f'{name}="{_escape_label_value(value)}"' for name, value in labels.items())
    return "{" + rendered + "}"


def _format_value(value: float) -> str:
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return repr(value)


def render_metrics(snapshot: dict[str, Any]) -> bytes:
    """Render a scheduler snapshot in the Prometheus text exposition format."""
    lines: list[str] = []

    def emit(name: str, help_text: str, metric_type: str, samples: list[tuple[dict[str, str], float]]) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {metric_type}")
        for labels, value in samples:
            lines.append(f"{name}{_format_labels(labels)} {_format_value(value)}")

    emit(
        "pd_proxy_inflight_requests",
        "Client requests currently tracked by the proxy.",
        "gauge",
        [({}, snapshot["inflight_requests"])],
    )
    emit(
        "pd_proxy_waiting_instances",
        "Backend instances registered but not healthy yet.",
        "gauge",
        [({}, snapshot["waiting_instances"])],
    )
    for name, field_name, help_text in (
        ("pd_proxy_instance_active_tokens", "active_tokens", "Token load reserved by the scheduler per instance."),
        ("pd_proxy_instance_active_kv_cache", "active_kv_cache", "KV pressure reserved by the scheduler per instance."),
    ):
        emit(
            name,
            help_text,
            "gauge",
            [
                ({"role": item["role"], "instance": item["instance"]}, item[field_name])
                for item in snapshot["instances"]
            ],
        )
    emit(
        "pd_proxy_instance_tainted",
        "1 when the instance is draining and no longer receives new requests.",
        "gauge",
        [
            ({"role": item["role"], "instance": item["instance"]}, 1.0 if item["tainted"] else 0.0)
            for item in snapshot["instances"]
        ],
    )

    for name, (help_text, labelnames) in PROXY_COUNTERS.items():
        samples = [
            ({labelnames[index]: label_value for index, label_value in enumerate(key)}, value)
            for key, value in snapshot["counters"].get(name, {}).items()
        ]
        emit(name, help_text, "counter", samples)

    for name, (help_text, _) in PROXY_HISTOGRAMS.items():
        state = snapshot["histograms"][name]
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} histogram")
        for upper_bound, count in zip(state["upper_bounds"], state["counts"]):
            lines.append(f'{name}_bucket{{le="{_format_value(upper_bound)}"}} {_format_value(count)}')
        lines.append(f'{name}_bucket{{le="+Inf"}} {_format_value(state["observations"])}')
        lines.append(f"{name}_sum {_format_value(state['total'])}")
        lines.append(f"{name}_count {_format_value(state['observations'])}")

    backend = snapshot.get("backend_metrics")
    if backend is not None:
        emit(
            "pd_proxy_backend_up",
            "1 when the last background scrape of this backend's /metrics succeeded.",
            "gauge",
            [
                ({"role": role, "instance": instance}, value)
                for (role, instance), value in sorted((backend.get("up") or {}).items())
            ],
        )
        emit(
            "pd_proxy_backend_scrape_timestamp_seconds",
            "Unix time when the last backend metrics scrape round finished (0 before the first round).",
            "gauge",
            [({}, float(backend.get("timestamp") or 0.0))],
        )
        emit(
            "pd_proxy_backend_scrape_seconds",
            "Duration of the last backend metrics scrape round.",
            "gauge",
            [({}, float(backend.get("scrape_seconds") or 0.0))],
        )
        backend_text = (backend.get("text") or "").strip()
        if backend_text:
            lines.append(backend_text)

    return ("\n".join(lines) + "\n").encode("utf-8")


# Hardware and runtime namespaces are deliberately not re-exported by the proxy.
# npu_/node_/dcgm_/dcmi_/container_/machine_ come from hardware exporters rather
# than vllm serve; process_/python_ are prometheus_client's per-process default
# collectors and only add duplicate series once merged across backends; pd_proxy_
# belongs to the proxy itself.
DEFAULT_METRICS_EXCLUDE_PREFIXES: tuple[str, ...] = (
    "npu_",
    "node_",
    "dcgm_",
    "dcmi_",
    "container_",
    "machine_",
    "process_",
    "python_",
    # The proxy's own namespace; a backend must never collide with it inside the
    # same exposition (duplicate HELP/TYPE would fail the whole scrape).
    "pd_proxy_",
)
MAX_BACKEND_SCRAPE_CONCURRENCY = 16
_TYPED_METRIC_FAMILIES = frozenset({"counter", "gauge", "histogram", "summary", "untyped"})


def _backend_metrics_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}


def _escape_help_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _with_backend_identity_labels(labels: dict[str, str], role: str, instance: str) -> dict[str, str]:
    """Attach proxy-assigned ``role``/``instance`` labels to a backend sample.

    ``instance`` is what keeps two backends distinguishable after their series
    are merged into a single scrape target. A backend that already emits either
    name keeps its value under ``exported_<label>``, following Prometheus'
    honor_labels convention.
    """
    identity = {"role": role, "instance": instance}
    relabelled = {f"exported_{key}" if key in identity else key: value for key, value in labels.items()}
    relabelled.update(identity)
    return relabelled


async def fetch_backend_metrics(
    client: httpx.AsyncClient,
    role: str,
    host: str,
    port: int,
    timeout: float,
) -> dict[str, Any]:
    """GET one backend's ``/metrics``; never raises so one failure cannot sink a round."""
    instance = instance_label(host, port)
    try:
        response = await client.get(
            f"{build_server_url(host, port)}/metrics",
            headers=_backend_metrics_headers(),
            timeout=timeout,
        )
        response.raise_for_status()
        return {"role": role, "instance": instance, "ok": True, "text": response.text}
    except Exception as exc:  # noqa: BLE001 - one broken backend must not break the whole round
        logger.warning("Scraping /metrics from %s (%s) failed: %s", instance, role, exc)
        return {"role": role, "instance": instance, "ok": False, "text": "", "error": str(exc)}


async def scrape_backend_metrics(
    targets: list[tuple[str, str, int]],
    *,
    timeout: float = 3.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Fetch ``/metrics`` from every target with bounded concurrency.

    Uses its own short-lived client rather than the data-plane ``WorkerRuntime``
    clients: those are bound to ``/v1`` and shared with inference requests, while
    a scrape must neither disturb nor be blocked by them.
    """
    if not targets:
        return []
    concurrency = max(1, min(MAX_BACKEND_SCRAPE_CONCURRENCY, len(targets)))
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(limits=limits, transport=transport) as client:

        async def bounded(role: str, host: str, port: int) -> dict[str, Any]:
            async with semaphore:
                return await fetch_backend_metrics(client, role, host, port, timeout)

        return list(await asyncio.gather(*(bounded(role, host, port) for role, host, port in targets)))


def _normalize_family_type(metric_type: str) -> str:
    return metric_type if metric_type in _TYPED_METRIC_FAMILIES else "untyped"


def _metric_is_excluded(name: str, exclude_prefixes: tuple[str, ...]) -> bool:
    # ``*_created`` samples carry backend wall-clock creation times that are
    # meaningless once several backends are merged; the parser exposes them as
    # their own untyped families.
    return name.endswith("_created") or name.startswith(exclude_prefixes)


def merge_backend_metrics(
    results: list[dict[str, Any]],
    *,
    exclude_prefixes: tuple[str, ...] = DEFAULT_METRICS_EXCLUDE_PREFIXES,
) -> dict[str, Any]:
    """Merge scraped backend expositions into one relabelled, Prometheus-valid slice.

    Series stay per backend (``instance`` label) instead of being summed here:
    Prometheus aggregates at query time, so no per-instance attribution is lost.
    HELP/TYPE metadata is preserved so histogram and counter semantics survive
    the round trip.
    """
    merged: dict[str, dict[str, Any]] = {}
    seen: dict[str, set[tuple[str, tuple[tuple[str, str], ...]]]] = {}
    up: dict[tuple[str, str], float] = {}
    failed: list[str] = []

    for result in results:
        role, instance = result["role"], result["instance"]
        up[(role, instance)] = 0.0
        if not result["ok"]:
            failed.append(f"{role}:{instance}")
            continue
        try:
            families = list(text_string_to_metric_families(result["text"]))
        except ValueError as exc:
            logger.warning("Malformed /metrics exposition from %s (%s): %s", instance, role, exc)
            failed.append(f"{role}:{instance}")
            continue
        up[(role, instance)] = 1.0
        for family in families:
            if _metric_is_excluded(family.name, exclude_prefixes):
                continue
            metric_type = _normalize_family_type(family.type)
            existing = merged.get(family.name)
            if existing is None:
                existing = {
                    "name": family.name,
                    "help": family.documentation,
                    "type": metric_type,
                    "samples": [],
                }
                merged[family.name] = existing
            elif existing["type"] != metric_type:
                logger.warning(
                    "Dropping %s from %s (%s): type %s conflicts with %s",
                    family.name,
                    instance,
                    role,
                    metric_type,
                    existing["type"],
                )
                continue
            for sample in family.samples:
                if sample.name.endswith("_created"):
                    continue
                labels = _with_backend_identity_labels(sample.labels, role, instance)
                dedupe_key = (sample.name, tuple(sorted(labels.items())))
                family_seen = seen.setdefault(family.name, set())
                if dedupe_key in family_seen:
                    logger.warning("Dropping duplicate sample %s from %s (%s)", sample.name, instance, role)
                    continue
                family_seen.add(dedupe_key)
                existing["samples"].append((sample.name, labels, float(sample.value)))

    return {
        "families": [merged[name] for name in sorted(merged) if merged[name]["samples"]],
        "up": up,
        "failed": failed,
    }


def render_backend_families(families: list[dict[str, Any]]) -> str:
    """Serialize merged backend families back to the Prometheus text format."""
    lines: list[str] = []
    for family in families:
        help_text = _escape_help_text(family["help"])
        if help_text:
            lines.append(f"# HELP {family['name']} {help_text}")
        lines.append(f"# TYPE {family['name']} {family['type']}")
        for sample_name, labels, value in family["samples"]:
            lines.append(f"{sample_name}{_format_labels(labels)} {_format_value(value)}")
    return "\n".join(lines) + ("\n" if lines else "")


async def collect_backend_metrics(
    scheduler: "SharedProxyScheduler",
    *,
    timeout: float,
    exclude_prefixes: tuple[str, ...],
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Scrape every registered backend once and return a payload for ``set_backend_metrics``."""
    snapshot = scheduler.get_snapshot()
    targets = [("prefill", server["host"], server["port"]) for server in snapshot["prefill_instances"]]
    targets += [("decode", server["host"], server["port"]) for server in snapshot["decode_instances"]]
    results = await scrape_backend_metrics(targets, timeout=timeout, transport=transport)
    payload = merge_backend_metrics(results, exclude_prefixes=exclude_prefixes)
    payload["text"] = render_backend_families(payload.pop("families"))
    return payload


class BackendMetricsPoller:
    """Background job that merges every backend's ``/metrics`` into one exposition.

    Runs in the process that owns ``SharedProxyScheduler`` (the parent when
    ``--workers > 1``, otherwise the single worker), so the fan-out stays one
    round per ``--metrics-scrape-interval`` regardless of the worker count or how
    many Prometheus servers scrape the proxy. Workers only read the published
    payload through ``metrics_snapshot``; they never talk to backends for metrics.
    """

    def __init__(self, scheduler: "SharedProxyScheduler", args: argparse.Namespace) -> None:
        self.scheduler = scheduler
        self.interval = float(args.metrics_scrape_interval)
        self.timeout = float(args.metrics_scrape_timeout)
        self.exclude_prefixes = (
            tuple(args.metrics_exclude_prefix)
            if args.metrics_exclude_prefix is not None
            else DEFAULT_METRICS_EXCLUDE_PREFIXES
        )
        self.thread = threading.Thread(target=self._run, name="pd-proxy-backend-metrics", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            started = time.monotonic()
            try:
                payload = asyncio.run(self.scrape_once())
            except Exception:
                logger.exception("Backend metrics scrape round failed")
            else:
                payload["scrape_seconds"] = time.monotonic() - started
                payload["timestamp"] = time.time()
                self.scheduler.set_backend_metrics(payload)
            time.sleep(max(0.0, self.interval - (time.monotonic() - started)))

    async def scrape_once(self) -> dict[str, Any]:
        return await collect_backend_metrics(
            self.scheduler,
            timeout=self.timeout,
            exclude_prefixes=self.exclude_prefixes,
        )


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )
    logger.setLevel(getattr(logging, log_level.upper()))


def conversation_affinity_key(req_data: dict) -> str | None:
    """Identify a conversation without hashing its growing message history."""
    user = req_data.get("user")
    if isinstance(user, str) and user:
        identity = [req_data.get("model"), "session", user]
    else:
        messages = req_data.get("messages") or []
        first_user_index = next((i for i, message in enumerate(messages) if message.get("role") == "user"), None)
        if first_user_index is None:
            return None
        instructions = [m for m in messages[:first_user_index] if m.get("role") in ("system", "developer")]
        identity = [req_data.get("model"), instructions, messages[first_user_index]]
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def next_req_id() -> str:
    return str(uuid.uuid4())


def calculate_prefill_score(request_length: int) -> float:
    length_score = request_length / 4.0
    return length_score * 0.0345 + 120.0745


def calculate_decode_score(request_length: int) -> float:
    return request_length


def normalize_host(host: str) -> str:
    return host.replace("localhost", "0.0.0.0").replace("127.0.0.1", "0.0.0.0")


def server_key(host: str, port: int) -> str:
    return f"{normalize_host(host)}:{int(port)}"


def instance_label(host: str, port: int) -> str:
    """Human readable instance identity used as a Prometheus label value."""
    return f"{host}:{int(port)}"


def build_server_url(host: str, port: int) -> str:
    url = f"http://{host}:{port}"
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address):
            url = f"http://[{host}]:{port}"
    except Exception:
        pass
    return url


def build_base_url(host: str, port: int) -> str:
    return f"{build_server_url(host, port)}/v1"


class SharedProxyScheduler:
    """Centralized mutable scheduling state shared by all uvicorn workers.

    Uses lazy-deletion min-heap: on priority change, push a new entry and
    bump the server's ``heap_seq`` counter; stale entries (whose seq does
    not match) are skipped on pop.
    """

    def __init__(self, prefiller_instances, decoder_instances):
        self._lock = threading.RLock()
        self.request_num = 0
        self.waiting_nodes: dict[str, tuple[str, tuple[str, int], int]] = {}
        self._pools: dict[ServerRole, RolePools] = {
            ServerRole.PREFILL: RolePools(),
            ServerRole.DECODE: RolePools(),
        }
        self._ordinal = 0
        self.metrics = ProxyMetrics()
        # Last merged backend /metrics payload, filled by BackendMetricsPoller.
        self._backend_metrics: dict[str, Any] | None = None

        for host, port in prefiller_instances:
            self._add_server_no_lock(ServerRole.PREFILL, host, port)
        for host, port in decoder_instances:
            self._add_server_no_lock(ServerRole.DECODE, host, port)

    def _pool(self, role: ServerRole) -> RolePools:
        return self._pools[role]

    @property
    def prefillers(self) -> dict[str, BackendServer]:
        return self._pool(ServerRole.PREFILL).servers

    @property
    def decoders(self) -> dict[str, BackendServer]:
        return self._pool(ServerRole.DECODE).servers

    def _next_ordinal(self) -> int:
        ordinal = self._ordinal
        self._ordinal += 1
        return ordinal

    def _priority(self, role: ServerRole, entry: BackendServer, key: str) -> float:
        if key in self._pool(role).tainted:
            return TAINT_PRIORITY
        if role is ServerRole.PREFILL:
            return entry.active_tokens + entry.active_kv_cache * 0.3
        return entry.active_tokens

    def _push_heap(self, role: ServerRole, key: str) -> None:
        pool = self._pool(role)
        entry = pool.servers[key]
        entry.heap_seq += 1
        heapq.heappush(pool.heap, (self._priority(role, entry, key), entry.ordinal, entry.heap_seq, key))
        if len(pool.heap) > 2 * len(pool.servers):
            self._reset_heap(role)

    def _pop_valid(self, role: ServerRole) -> str:
        pool = self._pool(role)
        while pool.heap:
            _, _, seq, key = heapq.heappop(pool.heap)
            if key not in pool.servers:
                continue
            entry = pool.servers[key]
            if entry.heap_seq == seq:
                return key
        raise RuntimeError(f"No available {role.value} servers")

    def _reset_heap(self, role: ServerRole, *, bump_seq: bool = False) -> None:
        pool = self._pool(role)
        heap = []
        for key, entry in pool.servers.items():
            if bump_seq:
                entry.heap_seq += 1
            heap.append((self._priority(role, entry, key), entry.ordinal, entry.heap_seq, key))
        heapq.heapify(heap)
        pool.heap = heap

    def _add_server_no_lock(self, role: ServerRole, host: str, port: int) -> bool:
        key = server_key(host, port)
        pool = self._pool(role)
        if key in pool.servers:
            return False
        pool.servers[key] = BackendServer(host, int(port), self._next_ordinal())
        self._push_heap(role, key)
        return True

    def get_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return {
                "prefill_instances": [
                    {"host": e.host, "port": e.port}
                    for _, e in sorted(self.prefillers.items(), key=lambda item: item[1].ordinal)
                ],
                "decode_instances": [
                    {"host": e.host, "port": e.port}
                    for _, e in sorted(self.decoders.items(), key=lambda item: item[1].ordinal)
                ],
            }

    def log_status(self, msg: str) -> None:
        snapshot = self.get_snapshot()
        logger.info(
            "%s prefill=%s decode=%s",
            msg,
            [f"{s['host']}:{s['port']}" for s in snapshot["prefill_instances"]],
            [f"{s['host']}:{s['port']}" for s in snapshot["decode_instances"]],
        )

    def healthcheck(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "prefill_instances": len(self.prefillers),
                "decode_instances": len(self.decoders),
                "request_num": self.request_num,
            }

    def set_backend_metrics(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._backend_metrics = payload

    def metrics_snapshot(self) -> dict[str, Any]:
        """Picklable view of scheduling state plus proxy metrics, for /metrics."""
        with self._lock:
            snapshot: dict[str, Any] = {
                "inflight_requests": self.request_num,
                "waiting_instances": len(self.waiting_nodes),
                "backend_metrics": self._backend_metrics,
                "instances": [
                    {
                        "role": role.value,
                        "instance": instance_label(entry.host, entry.port),
                        "active_tokens": entry.active_tokens,
                        "active_kv_cache": entry.active_kv_cache,
                        "tainted": key in self._pool(role).tainted,
                    }
                    for role in ServerRole
                    for key, entry in sorted(self._pool(role).servers.items(), key=lambda item: item[1].ordinal)
                ],
            }
            snapshot.update(self.metrics.snapshot())
            return snapshot

    def _record_metrics_no_lock(self, metrics: dict[str, Any] | None) -> None:
        if not metrics:
            return
        recompute = int(metrics.get("recompute") or 0)
        if recompute > 0:
            self.metrics.inc("pd_proxy_recompute_total", float(recompute))
        completion_tokens = int(metrics.get("completion_tokens") or 0)
        if completion_tokens > 0:
            self.metrics.inc("pd_proxy_completion_tokens_total", float(completion_tokens))

        failed_stage = metrics.get("failed_stage")
        if failed_stage == "cancelled":
            result = "cancelled"
        elif failed_stage:
            result = "error"
            self.metrics.inc("pd_proxy_requests_failed_total", stage=str(failed_stage))
        else:
            result = "ok"
        self.metrics.inc("pd_proxy_requests_total", result=result)

        for field_name, metric_name in (
            ("prefill_seconds", "pd_proxy_prefill_seconds"),
            ("kv_wait_seconds", "pd_proxy_kv_wait_seconds"),
            ("e2e_seconds", "pd_proxy_request_seconds"),
        ):
            value = metrics.get(field_name)
            if value is not None:
                self.metrics.observe(metric_name, max(0.0, float(value)))

    def _pick_server(
        self,
        role: ServerRole,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
        affinity_key: str | None = None,
    ) -> dict[str, Any]:
        if affinity_key and role is ServerRole.PREFILL:
            pool = self._pool(role)
            candidates = pool.servers.keys() - pool.tainted
            if not candidates:
                raise RuntimeError("No available prefill servers for session affinity")
            # Rendezvous hashing is stable across workers/restarts and only
            # remaps conversations whose chosen endpoint is removed.
            key = max(
                candidates,
                key=lambda k: (hashlib.sha256((affinity_key + "\0" + k).encode("utf-8")).digest(), k),
            )
            logger.debug("Prefill affinity key=%s backend=%s", affinity_key[:16], key)
        else:
            key = self._pop_valid(role)
        entry = self._pool(role).servers[key]
        if active_tokens:
            entry.active_tokens += load
        if kv_cache:
            entry.active_kv_cache += load
        self._push_heap(role, key)
        self.metrics.inc(
            "pd_proxy_instance_pick_total", role=role.value, instance=instance_label(entry.host, entry.port)
        )
        return {"key": key, "host": entry.host, "port": entry.port}

    def _release_load(
        self,
        role: ServerRole,
        key: str | None,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
    ) -> None:
        if not key or key not in self._pool(role).servers:
            return
        entry = self._pool(role).servers[key]
        if active_tokens:
            if load > entry.active_tokens + LOAD_ROUNDING_TOLERANCE:
                # The clamp hides the over-release from the balance, so report it.
                logger.warning(
                    "%s %s released %.1f more load than it holds; a release is probably duplicated",
                    role.value,
                    key,
                    load - entry.active_tokens,
                )
            entry.active_tokens = max(0.0, entry.active_tokens - load)
        if kv_cache:
            entry.active_kv_cache = max(0.0, entry.active_kv_cache - load)
        self._push_heap(role, key)

    def begin_request(self, load: float, affinity_key: str | None = None) -> dict[str, Any]:
        """Pick a prefiller, reserve KV pressure, and count this as an active request."""
        with self._lock:
            picked = self._pick_server(ServerRole.PREFILL, load, kv_cache=True, affinity_key=affinity_key)
            self.request_num += 1
            return picked

    def reserve_prefill_kv(self, load: float, affinity_key: str | None = None) -> dict[str, Any]:
        """Pick a prefiller for recompute without bumping the active request count."""
        with self._lock:
            return self._pick_server(ServerRole.PREFILL, load, kv_cache=True, affinity_key=affinity_key)

    def pick_decoder(self, load: float) -> dict[str, Any]:
        with self._lock:
            return self._pick_server(ServerRole.DECODE, load, active_tokens=True)

    def release_prefill_kv(self, key: str, load: float) -> None:
        with self._lock:
            self._release_load(ServerRole.PREFILL, key, load, kv_cache=True)

    def release_decoder(self, key: str, load: float) -> None:
        with self._lock:
            self._release_load(ServerRole.DECODE, key, load, active_tokens=True)

    def finish_request(
        self,
        prefiller_key: str | None,
        prefiller_load: float,
        decoder_key: str | None,
        decoder_load: float,
        release_prefill_kv: bool,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if release_prefill_kv:
                self._release_load(ServerRole.PREFILL, prefiller_key, prefiller_load, kv_cache=True)
            self._release_load(ServerRole.DECODE, decoder_key, decoder_load, active_tokens=True)
            self.request_num = max(0, self.request_num - 1)
            self._record_metrics_no_lock(metrics)

    def get_waiting_nodes(self) -> dict[str, tuple[str, tuple[str, int], int]]:
        with self._lock:
            return dict(self.waiting_nodes)

    def add_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> list[str]:
        waiting_nodes: list[str] = []
        with self._lock:
            servers = self._pool(role).servers
            for host, port in instances:
                key = server_key(host, port)
                if key in servers or key in self.waiting_nodes:
                    continue
                self.waiting_nodes[key] = (role.value, (host, int(port)), 0)
                waiting_nodes.append(f"{host}:{port}")
        return waiting_nodes

    def mark_waiting_retry(self, key: str, retry_count: int) -> None:
        with self._lock:
            if key not in self.waiting_nodes:
                return
            instance_type, server, _ = self.waiting_nodes[key]
            self.waiting_nodes[key] = (instance_type, server, retry_count)

    def activate_waiting_instance(self, role: ServerRole, host: str, port: int) -> None:
        with self._lock:
            key = server_key(host, port)
            self.waiting_nodes.pop(key, None)
            pool = self._pool(role)
            if key in pool.tainted:
                pool.tainted.discard(key)
                self._push_heap(role, key)
                return
            if self._add_server_no_lock(role, host, port):
                self.metrics.inc("pd_proxy_instances_added_total", role=role.value)
                self.log_status(f"Add {role.value} instance: {host}:{port}.")

    def drop_waiting_instance(self, key: str) -> None:
        with self._lock:
            self.waiting_nodes.pop(key, None)

    def remove_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> bool:
        if not instances:
            return False
        keys = {server_key(host, port) for host, port in instances}
        with self._lock:
            pool = self._pool(role)
            if self.request_num > 0:
                pool.tainted.update(keys)
                self._reset_heap(role, bump_seq=True)
                logger.warning("Start to taint %s instances %s.", role.value, sorted(keys))
                return True

            removed = False
            for key in keys:
                removed = pool.servers.pop(key, None) is not None or removed
                self.waiting_nodes.pop(key, None)
            pool.tainted.difference_update(keys)
            if removed:
                self.metrics.inc("pd_proxy_instances_removed_total", float(len(keys)), role=role.value)
                self._reset_heap(role, bump_seq=True)
                self.log_status(f"Remove {role.value} instances: {sorted(keys)}.")
            return False

    def finalize_tainted_instances(self) -> None:
        with self._lock:
            if self.request_num != 0:
                return
            for role in ServerRole:
                pool = self._pool(role)
                if not pool.tainted:
                    continue
                keys = list(pool.tainted)
                for key in keys:
                    pool.servers.pop(key, None)
                pool.tainted.clear()
                self.metrics.inc("pd_proxy_instances_removed_total", float(len(keys)), role=role.value)
                self._reset_heap(role, bump_seq=True)
                self.log_status(f"Remove {role.value} instances after drain: {keys}.")


class SchedulerManager(BaseManager):
    """Multiprocessing RPC bridge; body is empty but required by BaseManager."""


def _shared_scheduler_proxy() -> "SharedProxyScheduler":
    if shared_scheduler is None:
        raise RuntimeError("shared scheduler is not initialized")
    return shared_scheduler


SchedulerManager.register("get_scheduler", callable=_shared_scheduler_proxy)


class WorkerRuntime:
    def __init__(self, scheduler: Any):
        self.scheduler = scheduler
        self._clients: dict[ServerRole, dict[str, httpx.AsyncClient]] = {
            ServerRole.PREFILL: {},
            ServerRole.DECODE: {},
        }
        self._async_lock = asyncio.Lock()

    async def schedule(self, method: str, /, *args, **kwargs) -> Any:
        async with self._async_lock:
            return getattr(self.scheduler, method)(*args, **kwargs)

    async def get_client(self, role: ServerRole, key: str) -> httpx.AsyncClient:
        clients = self._clients[role]
        if key not in clients:
            await self.sync_clients()
        return clients[key]

    async def sync_clients(self) -> None:
        snapshot = self.scheduler.get_snapshot()
        role_targets = {
            ServerRole.PREFILL: {
                server_key(s["host"], s["port"]): (s["host"], s["port"]) for s in snapshot["prefill_instances"]
            },
            ServerRole.DECODE: {
                server_key(s["host"], s["port"]): (s["host"], s["port"]) for s in snapshot["decode_instances"]
            },
        }
        for role, targets in role_targets.items():
            await self._sync_clients(role, targets)

    async def _sync_clients(self, role: ServerRole, targets: dict[str, tuple[str, int]]) -> None:
        clients = self._clients[role]
        for key in [key for key in clients if key not in targets]:
            await clients.pop(key).aclose()
        for key, (host, port) in targets.items():
            if key in clients:
                continue
            clients[key] = httpx.AsyncClient(
                timeout=None,
                base_url=build_base_url(host, port),
                limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
            )

    async def close(self) -> None:
        for role in ServerRole:
            for client in list(self._clients[role].values()):
                await client.aclose()
            self._clients[role].clear()


def get_runtime() -> WorkerRuntime:
    if runtime is None:
        raise RuntimeError("worker runtime is not initialized")
    return runtime


class NodeListener:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            args = get_global_args()
            for key, (instance_type, server, retries) in list(self.scheduler.get_waiting_nodes().items()):
                host, port = server
                is_valid = asyncio.run(self.check_instance_status(host, port))
                print(f"Checking instance {key}...")
                retries += 1
                if is_valid:
                    self.scheduler.activate_waiting_instance(ServerRole(instance_type), host, port)
                elif retries >= args.max_waiting_retries:
                    print(f"Instance {key} was not added to the proxy.")
                    self.scheduler.drop_waiting_instance(key)
                else:
                    self.scheduler.mark_waiting_retry(key, retries)

            self.scheduler.finalize_tainted_instances()
            time.sleep(args.waiting_retry_interval)

    @staticmethod
    async def check_instance_status(host: str, port: int) -> bool:
        endpoint = "/models"
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        try:
            async with httpx.AsyncClient(timeout=5.0, base_url=build_base_url(host, port)) as client:
                response = await client.get(endpoint, headers=headers)
                response.raise_for_status()
                return True
        except (httpx.RequestError, httpx.HTTPStatusError):
            return False


def _manager_config_dir() -> Path:
    getuid = getattr(os, "getuid", None)
    owner = str(getuid()) if getuid is not None else "user"
    return Path(tempfile.gettempdir()) / f"vllm_lb_proxy_manager_{owner}"


def _ensure_private_manager_config_dir() -> Path:
    directory = _manager_config_dir()
    directory.mkdir(mode=0o700, exist_ok=True)
    if os.name != "nt" and hasattr(os, "geteuid"):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise RuntimeError(f"Refusing unsafe manager config directory: {directory}")
        os.chmod(directory, 0o700)
    return directory


def manager_config_path(proxy_port: int) -> Path:
    return _manager_config_dir() / f"vllm_lb_proxy_manager_{proxy_port}.json"


def write_manager_config(proxy_port: int, host: str, manager_port: int, authkey: bytes) -> None:
    _ensure_private_manager_config_dir()
    path = manager_config_path(proxy_port)
    # The config carries the multiprocessing manager authkey. Keep it in an
    # owner-only directory and create a fresh 0o600 file without following
    # symlinks or reusing a pre-existing path.
    path.unlink(missing_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            json.dump(
                {
                    "host": host,
                    "port": manager_port,
                    "authkey": base64.b64encode(authkey).decode("ascii"),
                },
                f,
            )
    finally:
        if fd >= 0:
            os.close(fd)


def read_manager_config(proxy_port: int) -> dict[str, Any]:
    _ensure_private_manager_config_dir()
    path = manager_config_path(proxy_port)
    try:
        info = path.lstat()
    except FileNotFoundError:
        info = None
    if info is None or not stat.S_ISREG(info.st_mode):
        raise RuntimeError(
            f"Manager config not found at {path}. "
            "Start the proxy from __main__ with --workers > 1 before worker processes connect."
        )
    if os.name != "nt" and hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise RuntimeError(f"Refusing manager config not owned by the current user: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def cleanup_manager_config(proxy_port: int) -> None:
    manager_config_path(proxy_port).unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8001])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8002])
    parser.add_argument(
        "--enable-prefill-affinity",
        action="store_true",
        help="Route conversations to stable prefill endpoints to reuse prefix cache; decode remains load balanced.",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests")
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    parser.add_argument(
        "--max-waiting-retries", type=int, default=3, help="Maximum number of retries for waiting nodes to be started"
    )
    parser.add_argument(
        "--waiting-retry-interval",
        type=float,
        default=10,
        help="Check interval (seconds) for waiting nodes to be started",
    )
    parser.add_argument(
        "--metrics-scrape-interval",
        type=float,
        default=5.0,
        help=(
            "Seconds between background scrapes of every backend's /metrics merged into this proxy's /metrics. "
            "Set to 0 to disable backend aggregation and expose proxy-only series."
        ),
    )
    parser.add_argument(
        "--metrics-scrape-timeout",
        type=float,
        default=3.0,
        help="Per-backend timeout in seconds for the background /metrics scrape.",
    )
    parser.add_argument(
        "--metrics-exclude-prefix",
        type=str,
        nargs="*",
        default=None,
        metavar="PREFIX",
        help=(
            "Metric name prefixes dropped from merged backend metrics. "
            f"Defaults to: {', '.join(DEFAULT_METRICS_EXCLUDE_PREFIXES)}. "
            "Pass the flag with no value to keep every backend metric."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Worker count. Uses independent listeners when supported; backend scheduling state is shared.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Log level for the proxy server.",
    )
    args = parser.parse_args()
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


def get_global_args() -> argparse.Namespace:
    global global_args
    if global_args is None:
        global_args = parse_args()
    return global_args


def connect_shared_scheduler(proxy_port: int):
    manager_cfg = read_manager_config(proxy_port)
    manager = SchedulerManager(
        address=(manager_cfg["host"], manager_cfg["port"]),
        authkey=base64.b64decode(manager_cfg["authkey"]),
    )
    manager.connect()
    return manager.get_scheduler()  # type: ignore[attr-defined]


def bootstrap_parent_process(args: argparse.Namespace) -> None:
    """Initialize cross-worker shared state in the parent process before uvicorn spawns workers."""
    global shared_scheduler
    if args.workers <= 1:
        return

    shared_scheduler = SharedProxyScheduler(args.prefiller_instances, args.decoder_instances)
    NodeListener(shared_scheduler)
    if args.metrics_scrape_interval > 0:
        BackendMetricsPoller(shared_scheduler, args)

    authkey = os.urandom(16)
    manager = SchedulerManager(address=("127.0.0.1", 0), authkey=authkey)
    server = manager.get_server()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = cast(tuple[str, int], server.address)
    write_manager_config(args.port, host, port, authkey)


def _ensure_scheduler(args) -> SharedProxyScheduler:
    global shared_scheduler
    if shared_scheduler is not None:
        return shared_scheduler
    shared_scheduler = SharedProxyScheduler(args.prefiller_instances, args.decoder_instances)
    NodeListener(shared_scheduler)
    if args.metrics_scrape_interval > 0:
        BackendMetricsPoller(shared_scheduler, args)
    return shared_scheduler


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global runtime
    args = get_global_args()
    if args.workers > 1:
        scheduler = connect_shared_scheduler(args.port)
    else:
        scheduler = _ensure_scheduler(args)
    runtime = WorkerRuntime(scheduler)
    await runtime.sync_clients()
    snapshot = scheduler.get_snapshot()
    logger.info(
        "Initialized %s prefill clients and %s decode clients in worker %s.",
        len(snapshot["prefill_instances"]),
        len(snapshot["decode_instances"]),
        os.getpid(),
    )
    yield
    await runtime.close()
    runtime = None


app = FastAPI(lifespan=lifespan)


def create_app():
    setup_logging(get_global_args().log_level)
    return app


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        done, pending = await asyncio.wait([handler_task, cancellation_task], return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if handler_task in done:
            return handler_task.result()
        return None

    return wrapper


def auth_headers(request_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


def build_prefill_request(req_data: dict) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    return payload


async def send_request_to_service(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    req_data = build_prefill_request(req_data)
    headers = auth_headers(request_id)
    max_attempts = max(1, max_retries)
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.post(endpoint, json=req_data, headers=headers)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, exc)
        except httpx.RequestError as exc:
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def stream_service_response(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    headers = auth_headers(request_id)
    max_attempts = max(1, max_retries)
    req_data = req_data.copy()
    if not req_data.get("stream", False):
        req_data.pop("stream_options", None)
    for attempt in range(1, max_attempts + 1):
        first_chunk_sent = False
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                if response.status_code >= 400:
                    # Buffer the upstream error body so callers can forward the real
                    # cause (e.g. vLLM's "maximum context length" message) instead of
                    # dropping it into an empty 200. The body is unreadable once this
                    # streaming context exits, so read it before raising.
                    await response.aread()
                    response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    first_chunk_sent = True
                    yield chunk
                return
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except httpx.RequestError as exc:
            if first_chunk_sent:
                logger.error("Streaming to client interrupted after response started: %s", exc)
                return
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except Exception as exc:
            if first_chunk_sent:
                logger.error("Streaming to client interrupted after response started: %s", exc)
                return
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def _abort_prefill_selection(
    runtime: WorkerRuntime,
    prefiller_key: str,
    prefiller_score: float,
    *,
    is_initial_request: bool,
    metrics: dict[str, Any] | None = None,
) -> None:
    if is_initial_request:
        # A failed initial request still has to leave the in-flight gauge and be
        # counted in pd_proxy_requests_total, so its metrics payload is recorded
        # by the same finish_request call that releases its reservations.
        await runtime.schedule(
            "finish_request",
            prefiller_key,
            prefiller_score,
            None,
            0.0,
            release_prefill_kv=True,
            metrics=metrics,
        )
    else:
        # A recompute is part of a request that is already being tracked, so its
        # failure is reported once by that request's own finish_request.
        await runtime.schedule("release_prefill_kv", prefiller_key, prefiller_score)


def _failure_metrics(stage: str, request_started_at: float | None) -> dict[str, Any]:
    """Metrics payload for a request that fails before its decode stream starts."""
    metrics: dict[str, Any] = {"failed_stage": stage}
    if request_started_at is not None:
        metrics["e2e_seconds"] = time.monotonic() - request_started_at
    return metrics


async def _finish_instance(
    runtime: WorkerRuntime,
    info: InstanceInfo,
    *,
    release_prefill_kv: bool,
    metrics: dict[str, Any] | None = None,
) -> None:
    await runtime.schedule(
        "finish_request",
        info.prefiller_key,
        info.prefiller_score,
        None if info.decoder_released else info.decoder_key,
        info.decoder_score,
        release_prefill_kv,
        metrics,
    )
    info.decoder_released = True


async def _release_decoder_once(runtime: WorkerRuntime, info: InstanceInfo) -> None:
    if info.decoder_released:
        return
    await runtime.schedule("release_decoder", info.decoder_key, info.decoder_score)
    info.decoder_released = True


async def assign_instances(
    api: str,
    req_data: Any,
    request_length: int,
    *,
    is_initial_request: bool,
    request_started_at: float | None = None,
) -> InstanceInfo:
    runtime = get_runtime()
    args = get_global_args()
    prefiller_score = calculate_prefill_score(request_length)
    decoder_score = calculate_decode_score(request_length)
    request_id = req_data.get("request_id") or next_req_id()
    pick_prefill = "begin_request" if is_initial_request else "reserve_prefill_kv"
    if args.enable_prefill_affinity:
        prefiller = await runtime.schedule(pick_prefill, prefiller_score, conversation_affinity_key(req_data))
    else:
        prefiller = await runtime.schedule(pick_prefill, prefiller_score)
    prefiller_key = prefiller["key"]

    try:
        response = await send_request_to_service(
            await runtime.get_client(ServerRole.PREFILL, prefiller_key),
            api,
            req_data,
            request_id,
            max_retries=args.max_retries,
            base_delay=args.retry_delay,
        )
    except (Exception, asyncio.CancelledError) as exc:
        stage = "cancelled" if isinstance(exc, asyncio.CancelledError) else "prefill"
        await _abort_prefill_selection(
            runtime,
            prefiller_key,
            prefiller_score,
            is_initial_request=is_initial_request,
            metrics=_failure_metrics(stage, request_started_at) if is_initial_request else None,
        )
        raise

    response_json = response.json()
    kv_transfer_params = response_json.get("kv_transfer_params", {})
    if kv_transfer_params:
        req_data["kv_transfer_params"] = kv_transfer_params
    prefiller_cached_tokens = extract_cached_tokens(response_json)

    decoder_key = None
    try:
        decoder = await runtime.schedule("pick_decoder", decoder_score)
        decoder_key = decoder["key"]
        prefiller_client = await runtime.get_client(ServerRole.PREFILL, prefiller_key)
        decoder_client = await runtime.get_client(ServerRole.DECODE, decoder_key)
    except (Exception, asyncio.CancelledError) as exc:
        stage = "cancelled" if isinstance(exc, asyncio.CancelledError) else "decode_pick"
        await _abort_prefill_selection(
            runtime,
            prefiller_key,
            prefiller_score,
            is_initial_request=is_initial_request,
            metrics=_failure_metrics(stage, request_started_at) if is_initial_request else None,
        )
        if decoder_key is not None:
            await runtime.schedule("release_decoder", decoder_key, decoder_score)
        raise

    logger.debug("Using %s %s", prefiller_client.base_url, decoder_client.base_url)
    return InstanceInfo(
        request_id=request_id,
        prefiller_key=prefiller_key,
        prefiller_score=prefiller_score,
        decoder_key=decoder_key,
        decoder_score=decoder_score,
        decoder_host=decoder["host"],
        decoder_port=decoder["port"],
        prefiller_cached_tokens=prefiller_cached_tokens,
    )


async def reassign_instances(
    api: str,
    req_data: Any,
    request_length: int,
    previous_instance: InstanceInfo,
    *,
    previous_prefiller_kv_released: bool,
) -> InstanceInfo:
    runtime = get_runtime()
    if not previous_prefiller_kv_released:
        await runtime.schedule("release_prefill_kv", previous_instance.prefiller_key, previous_instance.prefiller_score)
    await _release_decoder_once(runtime, previous_instance)
    return await assign_instances(api, req_data, request_length, is_initial_request=False)


async def _replay_first_chunk(first_chunk: bytes, gen: Any):
    """Replay a pre-read first chunk, then stream the rest of ``gen``.

    ``handle_completions_impl`` pre-reads the first chunk of the decode stream
    before committing the ASGI response head so an initial decode error can be
    returned with the real HTTP status; this replays that chunk so the client
    still receives the full stream.
    """
    async with aclosing(gen):
        if first_chunk:
            yield first_chunk
        async for chunk in gen:
            yield chunk


async def handle_completions_impl(api: str, request: Request):
    runtime = get_runtime()
    args = get_global_args()
    request_released = False
    # Timings used to split end-to-end TTFT into a prefiller leg and a KV leg.
    request_started_at = time.monotonic()
    prefill_done_at: float | None = None
    try:
        req_data = await request.json()
        if args.enable_prefill_affinity and (session_id := request.headers.get("X-Session-Id")):
            req_data["user"] = session_id
        if request_id := request.headers.get("X-Request-Id"):
            req_data["request_id"] = request_id
        req_body = await request.body()
        request_length = len(req_body)
        instance_info = await assign_instances(
            api,
            req_data,
            request_length,
            is_initial_request=True,
            request_started_at=request_started_at,
        )
        prefill_done_at = time.monotonic()
        stream_flag = bool(req_data.get("stream", False))
        chat_flag = "messages" in req_data
        # A streaming frame may carry several tokens (--stream-interval > 1),
        # while the non-streaming count comes from usage.completion_tokens, so
        # the unit is spelled out in the log field name.
        completion_count = "completion_frames" if stream_flag else "completion_tokens"

        if "prompt" in req_data:
            origin_prompt = req_data["prompt"]
        elif chat_flag:
            messages = req_data["messages"]
            origin_prompt = messages[0].get("content", "")
        else:
            origin_prompt = ""
        origin_max_tokens = req_data.get("max_tokens", 16)

        # Pre-open the decode response BEFORE committing the ASGI 200 head so an
        # initial decode 4xx/5xx/connection failure can be returned with the real
        # HTTP status code instead of an empty 200. On success the opened stream
        # (first chunk already read) is handed to generate_stream via these vars.
        preopened_gen = None
        preopened_first = b""
        decoder_client = await runtime.get_client(ServerRole.DECODE, instance_info.decoder_key)
        preopened_gen = stream_service_response(
            decoder_client,
            api,
            req_data,
            request_id=instance_info.request_id,
            max_retries=args.max_retries,
            base_delay=args.retry_delay,
        )
        try:
            preopened_first = await preopened_gen.__anext__()
        except asyncio.CancelledError:
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
            request_released = True
            raise
        except StopAsyncIteration:
            preopened_first = b""
        except httpx.HTTPStatusError as exc:
            await _finish_instance(
                runtime,
                instance_info,
                release_prefill_kv=True,
                metrics=_failure_metrics("decode_status", request_started_at),
            )
            request_released = True
            return Response(
                content=exc.response.content, status_code=exc.response.status_code, media_type="application/json"
            )
        except httpx.RequestError as exc:
            await _finish_instance(
                runtime,
                instance_info,
                release_prefill_kv=True,
                metrics=_failure_metrics("decode_connect", request_started_at),
            )
            request_released = True
            # Log details server-side only: the exception text can carry
            # request-controlled data and must not be echoed to the client.
            logger.warning("Decode backend request to %s failed: %s", api, exc)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": f"Decode backend request to {api} failed",
                        "type": "upstream_error",
                        "code": "decode_backend_unavailable",
                    }
                },
            )

        async def generate_stream():
            nonlocal instance_info
            nonlocal request_released
            nonlocal preopened_gen, preopened_first
            generated_token = ""
            released_kv = False
            retry_count = 0
            retry = True
            completion_tokens = 0
            first_chunk_at: float | None = None
            failed_stage: str | None = None
            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens
            # Non-streaming replies are assembled into one document instead of
            # one JSON object per frame, so the accumulated document and whether
            # a frame with choices ever arrived are tracked per decoder attempt.
            received_document = False
            final_document = None

            async def release_prefill_kv_once() -> None:
                nonlocal released_kv
                if not released_kv:
                    await runtime.schedule(
                        "release_prefill_kv", instance_info.prefiller_key, instance_info.prefiller_score
                    )
                    released_kv = True

            try:
                while retry:
                    retry = False
                    # Each decoder attempt emits a self-contained stream, so the
                    # partially merged non-streaming document must be reset at
                    # every attempt boundary.
                    received_document = False
                    final_document = None
                    if preopened_gen is not None:
                        # First iteration: consume the decode stream pre-opened by the
                        # caller so initial 4xx/5xx could be returned with the real status.
                        gen = _replay_first_chunk(preopened_first, preopened_gen)
                        preopened_gen = None
                    else:
                        decoder_client = await runtime.get_client(ServerRole.DECODE, instance_info.decoder_key)
                        gen = stream_service_response(
                            decoder_client,
                            api,
                            req_data,
                            request_id=instance_info.request_id,
                            max_retries=args.max_retries,
                            base_delay=args.retry_delay,
                        )
                    async with aclosing(iter_response_frames(gen)) as frames:
                        async for frame in frames:
                            if not released_kv and frame.raw:
                                if first_chunk_at is None:
                                    first_chunk_at = time.monotonic()
                                await release_prefill_kv_once()
                            if frame.payload is None:
                                if stream_flag:
                                    yield frame.raw
                                continue
                            chunk_json = frame.payload
                            is_sse = frame.is_sse
                            choices = chunk_json.get("choices", [])
                            # A frame is re-encoded only when the proxy has to
                            # rewrite its payload (cached-token injection).
                            # Otherwise the original bytes are forwarded unchanged.
                            out_chunk = frame.raw
                            if not choices:
                                if not stream_flag:
                                    # Non-streaming: merge usage and other
                                    # non-choice fields into the final document
                                    # instead of emitting a second JSON body.
                                    if final_document is None:
                                        final_document = dict(chunk_json)
                                    else:
                                        for k, v in chunk_json.items():
                                            if k != "choices":
                                                final_document[k] = v
                                    continue
                                if update_cached_tokens_in_chunk(chunk_json, reported_prefiller_cached_tokens):
                                    out_chunk = encode_response_chunk(chunk_json, is_sse)
                                yield out_chunk
                                continue
                            if not stream_flag:
                                # The merged document is emitted once at the end
                                # of the attempt; a retry may still rewrite the
                                # accumulated content.
                                received_document = True

                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            message = choice.get("message") or {}
                            content = delta.get("content") or message.get("content") or choice.get("text") or ""
                            generated_token += content

                            stop_reason = choice.get("stop_reason")
                            usage = chunk_json.get("usage", {})
                            completion_tokens = (
                                (completion_tokens + 1)
                                if stream_flag
                                else (completion_tokens + usage.get("completion_tokens", 0))
                            )
                            if stop_reason == "recomputed":
                                retry = True
                                retry_count += 1
                                previous_request_id = instance_info.request_id
                                previous_max_tokens = req_data.get("max_tokens", origin_max_tokens)
                                if chat_flag:
                                    messages[0]["content"] = (
                                        origin_prompt
                                        + ([{"type": "text", "text": generated_token}] if generated_token else [])
                                        if isinstance(origin_prompt, list)
                                        else (origin_prompt or "") + generated_token
                                    )
                                else:
                                    req_data["prompt"] = origin_prompt + generated_token
                                req_data["max_tokens"] = origin_max_tokens - completion_tokens + retry_count
                                tmp_request_length = len(json.dumps(req_data).encode("utf-8"))
                                instance_info = await reassign_instances(
                                    api,
                                    req_data,
                                    tmp_request_length,
                                    instance_info,
                                    previous_prefiller_kv_released=released_kv,
                                )
                                released_kv = False
                                logger.info(
                                    "[PD-RECOMPUTE] request goes back to P: request_id=%s->%s, prefiller=%s, "
                                    "retry_count=%d, generated_chars=%d, %s=%d, max_tokens=%s->%s",
                                    previous_request_id,
                                    instance_info.request_id,
                                    instance_info.prefiller_key,
                                    retry_count,
                                    len(generated_token),
                                    completion_count,
                                    completion_tokens,
                                    previous_max_tokens,
                                    req_data["max_tokens"],
                                )
                                break
                            if not stream_flag:
                                # Non-streaming: merge into final_document instead
                                # of yielding a separate JSON object per frame.
                                if retry_count > 0:
                                    if chat_flag:
                                        choice["message"]["content"] = generated_token
                                    else:
                                        choice["text"] = generated_token
                                if final_document is None:
                                    final_document = dict(chunk_json)
                                else:
                                    final_document["choices"] = choices
                                    if "usage" in chunk_json:
                                        final_document["usage"] = chunk_json["usage"]
                                continue
                            yield out_chunk
                    if not stream_flag and not retry:
                        # A frame that only becomes complete at EOF (no trailing
                        # blank line) is flushed by iter_response_frames, so its
                        # content and retry signal are merged by the loop above.
                        # The merged reply is complete only when a frame with
                        # choices was received: a choices-less body (metadata or
                        # usage only) still means the decode backend never
                        # produced a document, so it goes down the 502 path
                        # below. Emit exactly one merged JSON document here,
                        # after injecting the prefiller cached-token accounting
                        # that streaming clients get per frame.
                        if received_document and final_document is not None:
                            update_cached_tokens_in_chunk(final_document, reported_prefiller_cached_tokens)
                            yield encode_response_chunk(final_document, False)
                        else:
                            # EOF arrived before any complete document: the decode
                            # backend returned an empty, sentinel-only or truncated
                            # body. Surface an upstream error instead of an empty 200.
                            raise IncompleteNonStreamResponseError(
                                f"decode backend returned no complete non-streaming response "
                                f"for request {instance_info.request_id}"
                            )
            except asyncio.CancelledError:
                failed_stage = "cancelled"
                logger.warning(
                    "Streaming from decoder %s:%s was cancelled; releasing request %s resources",
                    instance_info.decoder_host,
                    instance_info.decoder_port,
                    instance_info.request_id,
                )
                raise
            except IncompleteNonStreamResponseError:
                failed_stage = "decode_incomplete"
                # Propagate so the caller can answer with a 502 instead of an
                # empty 200 body.
                raise
            except Exception as exc:
                failed_stage = "decode_stream"
                logger.error(
                    "Error during streaming from decoder %s:%s: %s while handling request %s; releasing prefiller KV",
                    instance_info.decoder_host,
                    instance_info.decoder_port,
                    exc,
                    instance_info.request_id,
                )
                if not stream_flag:
                    # A non-streaming reply is one assembled document: swallowing
                    # the error here would answer with a truncated JSON body, or
                    # an empty 200 when the response never started. Let the
                    # caller surface the upstream status code or a 5xx instead.
                    raise
            finally:
                # Mark the request as released before awaiting: if this generator is
                # cancelled mid-await, the shielded release still completes and the
                # outer handler does not release the same request twice.
                request_released = True
                metrics: dict[str, Any] = {
                    "prefill_seconds": None if prefill_done_at is None else prefill_done_at - request_started_at,
                    "kv_wait_seconds": (
                        None if prefill_done_at is None or first_chunk_at is None else first_chunk_at - prefill_done_at
                    ),
                    "e2e_seconds": time.monotonic() - request_started_at,
                    "recompute": retry_count,
                    "completion_tokens": completion_tokens,
                    "failed_stage": failed_stage,
                }
                await asyncio.shield(
                    _finish_instance(
                        runtime,
                        instance_info,
                        release_prefill_kv=not released_kv,
                        metrics=metrics,
                    )
                )
                released_kv = True

        if stream_flag:
            return StreamingResponse(generate_stream(), media_type="text/event-stream; charset=utf-8")
        # Non-streaming: assemble the single JSON document and return it with a
        # Content-Length instead of a chunked streaming response.
        full_response = b""
        async for chunk in generate_stream():
            full_response += chunk
        return Response(content=full_response, media_type="application/json")
    except Exception as e:
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print("".join(traceback.format_exception(*exc_info)))
        if not request_released and "instance_info" in locals():
            await _finish_instance(
                runtime,
                instance_info,
                release_prefill_kv=True,
                metrics=_failure_metrics("proxy_error", request_started_at),
            )
            request_released = True
        if isinstance(e, IncompleteNonStreamResponseError):
            # The exception message stays server-side (already printed above);
            # the client gets a static message so no internal detail leaks out.
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Decode backend returned an incomplete response",
                        "type": "upstream_error",
                        "code": "decode_backend_incomplete",
                    }
                },
            )
        if isinstance(e, httpx.HTTPStatusError) and e.response is not None:
            try:
                err_body = e.response.json()
            except Exception:
                err_body = {"error": {"message": e.response.text or "upstream error"}}
            return JSONResponse(err_body, status_code=e.response.status_code)
        raise


async def adjust_instances_impl(adjust_mode: str, request: Request):
    req_data = await request.json()
    instance_type = req_data.get("type", "")
    instances = req_data.get("instances", [])
    if isinstance(instances, str):
        instances = [instances]
    parsed_instances = parse_server_addresses(instances)
    all_msg = f"{adjust_mode} {instance_type} instances: {[f'{host}:{port}' for host, port in parsed_instances]}."

    try:
        role = ServerRole(instance_type)
    except ValueError:
        return {
            "error": (
                f"Instance type {instance_type!r} is not supported. "
                f"Only '{ServerRole.PREFILL.value}' and '{ServerRole.DECODE.value}' are allowed."
            )
        }

    scheduler = get_runtime().scheduler

    if adjust_mode == "add":
        waiting_nodes = scheduler.add_instances(role, parsed_instances)
        if waiting_nodes:
            all_msg = f"Instances {waiting_nodes} are waiting to be added."
    elif adjust_mode == "remove":
        need_waiting = scheduler.remove_instances(role, parsed_instances)
        if need_waiting:
            all_msg = (
                f"Instances {[f'{host}:{port}' for host, port in parsed_instances]} "
                "are isolated and waiting to be removed."
            )

    snapshot = scheduler.get_snapshot()
    return {
        "message": all_msg,
        "current_prefill_instances": [f"{server['host']}:{server['port']}" for server in snapshot["prefill_instances"]],
        "current_decode_instances": [f"{server['host']}:{server['port']}" for server in snapshot["decode_instances"]],
    }


def parse_server_addresses(instances: list[str]) -> list[tuple[str, int]]:
    return [(host, int(port)) for host, port in (instance.split(":") for instance in instances)]


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await handle_completions_impl("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
async def handle_chat_completions(request: Request):
    return await handle_completions_impl("/chat/completions", request)


async def handle_models_impl():
    runtime = get_runtime()
    request_id = next_req_id()
    await runtime.sync_clients()
    snapshot = runtime.scheduler.get_snapshot()
    candidates = [(ServerRole.PREFILL, s) for s in snapshot["prefill_instances"]] + [
        (ServerRole.DECODE, s) for s in snapshot["decode_instances"]
    ]
    if not candidates:
        return JSONResponse(status_code=503, content={"error": "No available backend instances"})
    failures: list[str] = []
    for role, server in candidates:
        host, port = server["host"], server["port"]
        key = server_key(host, port)
        try:
            client = await runtime.get_client(role, key)
            response = await client.get("/models", headers=auth_headers(request_id), timeout=3.0)
            response.raise_for_status()
            return Response(content=response.content, media_type="application/json")
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("GET /models from %s:%s failed: %s", host, port, exc)
            failures.append(f"{host}:{port}")
    return JSONResponse(
        status_code=503,
        content={
            "error": "All backend instances failed to serve /v1/models",
            "failed": failures,
        },
    )


@app.get("/v1/models")
async def handle_models():
    return await handle_models_impl()


@app.post("/reset_prefix_cache")
async def reset_prefix_cache(request: Request):
    params = dict(request.query_params)
    runtime = get_runtime()
    await runtime.sync_clients()
    snapshot = runtime.scheduler.get_snapshot()
    backend_instances = [(ServerRole.PREFILL, server) for server in snapshot["prefill_instances"]] + [
        (ServerRole.DECODE, server) for server in snapshot["decode_instances"]
    ]
    failures: list[str] = []
    for role, server in backend_instances:
        base_url = build_server_url(server["host"], server["port"])
        try:
            client = await runtime.get_client(role, server_key(server["host"], server["port"]))
            resp = await client.post(f"{base_url}/reset_prefix_cache", params=params)
            resp.raise_for_status()
        except Exception as e:
            logger.error("reset_prefix_cache failed for %s: %s", base_url, e)
            failures.append(base_url)
    if failures:
        return JSONResponse(status_code=500, content={"failed": failures})
    return Response(status_code=200)


@app.get("/healthcheck")
async def healthcheck():
    return get_runtime().scheduler.healthcheck()


@app.get("/metrics")
async def metrics():
    snapshot = get_runtime().scheduler.metrics_snapshot()
    return Response(content=render_metrics(snapshot), media_type=PROMETHEUS_CONTENT_TYPE)


@app.post("/instances/add")
async def handle_add_instances(request: Request):
    return await adjust_instances_impl("add", request)


@app.post("/instances/remove")
async def handle_remove_instances(request: Request):
    return await adjust_instances_impl("remove", request)


class _WorkerLoop(_Loop):
    async def create_server(self, *args, **kwargs):
        # Each child binds its own listener; SO_REUSEPORT distributes new TCP
        # connections, not subsequent HTTP requests on a keep-alive connection.
        if kwargs.get("sock") is None:
            kwargs["reuse_port"] = True
        return await super().create_server(*args, **kwargs)


class _WorkerLoopPolicy(asyncio.DefaultEventLoopPolicy):
    def new_event_loop(self):
        return _WorkerLoop()


class _WorkerConfig(uvicorn.Config):
    def setup_event_loop(self):
        # Uvicorn before the loop-factory API uses an asyncio policy.
        asyncio.set_event_loop_policy(_WorkerLoopPolicy())

    def get_loop_factory(self):
        return _WorkerLoop


def supports_worker_listeners(host: str) -> bool:
    """Check that independent listeners can both receive new TCP connections."""
    reuse_port = getattr(socket, "SO_REUSEPORT", None)
    if reuse_port is None:
        return False
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    address = ("::1" if family == socket.AF_INET6 else "127.0.0.1", 0)
    # A successful bind alone does not establish connection-distribution support.
    try:
        with ExitStack() as stack:
            listeners = [stack.enter_context(socket.socket(family, socket.SOCK_STREAM)) for _ in range(2)]
            for listener in listeners:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.setsockopt(socket.SOL_SOCKET, reuse_port, 1)
                listener.bind(address)
                listener.listen()
                listener.settimeout(_PROBE_TIMEOUT)
                address = listener.getsockname()
            seen = set()
            for _ in range(_PROBE_CONNECTIONS):
                with socket.socket(family, socket.SOCK_STREAM) as client:
                    client.settimeout(_PROBE_TIMEOUT)
                    client.connect(address)
                    ready, _, _ = select.select(listeners, [], [], _PROBE_TIMEOUT)
                    if not ready:
                        return False
                    with ready[0].accept()[0]:
                        seen.add(ready[0])
                if len(seen) == len(listeners):
                    return True
    except OSError:
        return False
    return False


def run_worker_listeners(app: str, *, host: str, port: int, workers: int, app_dir: str | None = None):
    """Use independent listeners when supported, otherwise share Uvicorn's socket."""
    # Reject an occupied port instead of joining another proxy's reuse group.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
        probe.bind((host, port))
        probe.listen()
        port = probe.getsockname()[1]

    if workers <= 1 or not supports_worker_listeners(host):
        uvicorn.run(app, host=host, port=port, workers=workers, factory=True, app_dir=app_dir)
        return

    if app_dir is not None:
        sys.path.insert(0, app_dir)

    config = _WorkerConfig(app, host=host, port=port, workers=workers, factory=True)
    # None takes Server.startup's host/port path instead of sharing an inherited
    # socket. Older Uvicorn supervisors also require an explicit server target.
    if "target" in inspect.signature(Multiprocess).parameters:
        Multiprocess(config, target=uvicorn.Server(config).run, sockets=None).run()
    else:
        Multiprocess(config, sockets=None).run()


if __name__ == "__main__":
    global_args = parse_args()
    setup_logging(global_args.log_level)
    bootstrap_parent_process(global_args)

    module_name = Path(__file__).stem
    try:
        run_worker_listeners(
            f"{module_name}:create_app",
            host=global_args.host,
            port=global_args.port,
            workers=global_args.workers,
            app_dir=str(Path(__file__).resolve().parent),
        )
    finally:
        cleanup_manager_config(global_args.port)
