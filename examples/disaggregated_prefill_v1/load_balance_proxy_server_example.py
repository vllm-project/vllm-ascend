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
# - Forwards Anthropic /v1/messages and OpenAI /v1/responses APIs.
# - Streams responses from backend servers to clients.
#
# Prerequisites:
# - Python 3.10+
# - Both backends must expose any Messages/Responses API used through the proxy.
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
from dataclasses import dataclass, field, fields
from enum import Enum, IntEnum
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any, NamedTuple, cast

import httpx
import regex as re
import uvicorn
from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send
from uvicorn.supervisors import Multiprocess

SSE_FRAME_SEPARATOR = re.compile(rb"\r?\n\r?\n|\r\r")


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
DEFAULT_HEALTH_FAILURE_THRESHOLD = 2
DEFAULT_HEALTH_SUCCESS_THRESHOLD = 2
DEFAULT_CB_FAILURE_THRESHOLD = 3
DEFAULT_CB_SUCCESS_THRESHOLD = 2
DEFAULT_CB_RECOVERY_TIMEOUT_SECS = 10.0
DEFAULT_FAILOVER_MAX_RETRIES = 3
DEFAULT_FAILOVER_MAX_DECODERS = 3


class CBState(IntEnum):
    """Circuit-breaker states (mirrors vllm-router 0.1.15)."""

    CLOSED = 0  # normal, requests allowed
    OPEN = 1  # tripped, can_execute() == False
    HALF_OPEN = 2  # trial period, limited requests allowed


_CB_NAME = {CBState.CLOSED: "closed", CBState.OPEN: "open", CBState.HALF_OPEN: "half_open"}


def _cb_name(state) -> str:
    if state is None:
        return "disabled"
    return _CB_NAME.get(state, str(state))


class CircuitBreaker:
    """Three-state circuit breaker mirroring vllm-router 0.1.15 semantics.

    State machine:
      CLOSED    --(consecutive failures >= failure_threshold)--> OPEN
      OPEN      --(after recovery_timeout, lazily on can_execute)--> HALF_OPEN
      HALF_OPEN --(any failure)--> OPEN
      HALF_OPEN --(consecutive successes >= success_threshold)--> CLOSED

    4xx client errors are NOT counted as failures (only 5xx / network errors).

    Thread-safety: a threading.Lock guards all mutations. In normal operation
    everything runs on the single event-loop thread, so contention is nil; the
    lock is defensive (keeps correctness if called from another thread, e.g.
    the NodeListener probe path). The on_transition/on_outcome callbacks run
    while the lock is held and must NOT re-acquire the scheduler RLock (to
    avoid lock-order inversion: callers always take RLock -> cb lock).
    """

    def __init__(
        self,
        failure_threshold: int = DEFAULT_CB_FAILURE_THRESHOLD,
        success_threshold: int = DEFAULT_CB_SUCCESS_THRESHOLD,
        recovery_timeout: float = DEFAULT_CB_RECOVERY_TIMEOUT_SECS,
        enabled: bool = True,
        name: str = "",
        on_transition=None,  # callback(name, old_state, new_state)
        on_outcome=None,  # callback(name, outcome_str)
    ):
        self.failure_threshold = failure_threshold
        self.success_threshold = success_threshold
        self.recovery_timeout = recovery_timeout
        self.enabled = enabled
        self.name = name
        self._state = CBState.CLOSED
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_state_change = time.monotonic()
        self._lock = threading.Lock()
        self._on_transition = on_transition
        self._on_outcome = on_outcome

    def _transition(self, new_state: CBState) -> None:
        old_state = self._state
        self._state = new_state
        self._last_state_change = time.monotonic()
        if new_state == CBState.OPEN:
            self._consecutive_failures = 0
        elif new_state == CBState.CLOSED:
            self._consecutive_successes = 0
        if old_state != new_state and self._on_transition is not None:
            self._on_transition(self.name, old_state, new_state)

    def can_execute(self) -> bool:
        """Whether a request may be sent to this node. Lazily transitions
        OPEN -> HALF_OPEN once recovery_timeout has elapsed."""
        if not self.enabled:
            return True
        with self._lock:
            if self._state == CBState.OPEN:
                if time.monotonic() - self._last_state_change >= self.recovery_timeout:
                    self._transition(CBState.HALF_OPEN)
                    return True  # allow one trial request
                if self._on_outcome is not None:
                    self._on_outcome(self.name, "rejected")
                return False
            return True

    def record_success(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._on_outcome is not None:
                self._on_outcome(self.name, "success")
            self._consecutive_failures = 0
            if self._state == CBState.HALF_OPEN:
                self._consecutive_successes += 1
                if self._consecutive_successes >= self.success_threshold:
                    self._transition(CBState.CLOSED)

    def record_failure(self, status_code: int | None = None) -> None:
        if not self.enabled:
            return
        # 4xx client errors are not failures (mirror vllm-router).
        if status_code is not None and 400 <= status_code < 500:
            return
        with self._lock:
            if self._on_outcome is not None:
                self._on_outcome(self.name, "failure")
            self._consecutive_successes = 0
            self._consecutive_failures += 1
            if self._state == CBState.HALF_OPEN or (
                self._state == CBState.CLOSED and self._consecutive_failures >= self.failure_threshold
            ):
                self._transition(CBState.OPEN)

    @property
    def state(self) -> CBState:
        with self._lock:
            return self._state


class NoAvailableNodeError(RuntimeError):
    """Raised when no node is available for selection.

    Subclasses ``RuntimeError`` because it replaces the scheduler's own
    ``RuntimeError`` ("No available ... servers") at the request level.
    """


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


class RecomputeError(ValueError):
    """A proxy validation error whose message is safe to send to the client."""


class IncompleteNonStreamResponseError(RuntimeError):
    """Raised when a non-streaming decode backend ends its response without a
    complete JSON document (empty, sentinel-only or truncated body)."""


def extract_cached_tokens_for_api(api: str, response_json: dict) -> int | None:
    if api == "/messages":
        usage = response_json.get("usage") or {}
        cached = usage.get("cache_read_input_tokens")
        return cached if isinstance(cached, int) else 0
    if api == "/responses":
        details = (response_json.get("usage") or {}).get("input_tokens_details") or {}
        cached = details.get("cached_tokens")
        return cached if isinstance(cached, int) else 0
    return extract_cached_tokens(response_json)


def write_cached_tokens_for_api(api: str, chunk_json: dict, cached_tokens: int | None) -> bool:
    if cached_tokens is None:
        return False
    usage = chunk_json.get("usage")
    if not isinstance(usage, dict):
        response_obj = chunk_json.get("response" if api == "/responses" else "message")
        usage = response_obj.get("usage") if isinstance(response_obj, dict) else None
    if not isinstance(usage, dict):
        return False
    if api == "/messages":
        input_tokens = usage.get("input_tokens")
        previous_cached = usage.get("cache_read_input_tokens", 0)
        if isinstance(input_tokens, int) and isinstance(previous_cached, int):
            # Messages input_tokens excludes cache reads; preserve total input.
            usage["input_tokens"] = input_tokens + previous_cached - cached_tokens
        usage["cache_read_input_tokens"] = cached_tokens
        return True
    details = usage.get("input_tokens_details")
    if not isinstance(details, dict):
        details = usage["input_tokens_details"] = {}
    details["cached_tokens"] = cached_tokens
    cached_per_turn = details.get("cached_tokens_per_turn")
    # An empty list means per-turn accounting is unavailable; preserve it.
    if isinstance(cached_per_turn, list) and cached_per_turn:
        # Only the first turn is prefetched by P. Later tool turns run on D.
        details["cached_tokens_per_turn"] = [cached_tokens, *cached_per_turn[1:]]
        details["cached_tokens"] = sum(details["cached_tokens_per_turn"])
    return True


def _replace_sse_data(frame: bytes, payload: dict) -> bytes:
    """Replace the JSON while preserving the other SSE fields and delimiters."""
    lines = frame.splitlines(keepends=True)
    first = next(i for i, line in enumerate(lines) if line.startswith(b"data:"))
    ending = lines[first][len(lines[first].rstrip(b"\r\n")) :]
    lines[first] = b"data: " + json.dumps(payload, ensure_ascii=False).encode() + ending
    return b"".join(line for i, line in enumerate(lines) if i <= first or not line.startswith(b"data:"))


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
    # --- dual-layer health state (mirrors vllm-router 0.1.15) ---
    # Layer 1: passive /health probe result (maintained by NodeListener)
    healthy: bool = True
    consecutive_health_failures: int = 0
    consecutive_health_successes: int = 0
    # Layer 2: active circuit breaker driven by real request outcomes
    circuit_breaker: CircuitBreaker | None = None

    def is_available(self) -> bool:
        """Dual-layer availability: passive health AND active circuit breaker.

        Used by _pop_valid to hard-filter nodes out of the candidate pool.
        ``can_execute`` lazily transitions OPEN -> HALF_OPEN past recovery_timeout.
        """
        if not self.healthy:
            return False
        if self.circuit_breaker is None:
            return True
        return self.circuit_breaker.can_execute()


@dataclass
class RolePools:
    """Per-role scheduling state: live servers, priority heap, and drain-isolated keys."""

    servers: dict[str, BackendServer] = field(default_factory=dict)
    heap: list[tuple[float, int, int, str]] = field(default_factory=list)
    tainted: set[str] = field(default_factory=set)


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


class MetricsCollector:
    """Zero-dependency Prometheus metrics collector living in the scheduler
    process so counters aggregate across all uvicorn workers (which reach it
    via RPC). /metrics renders the current snapshot as Prometheus text.
    """

    def __init__(self, scheduler=None):
        self.scheduler = scheduler
        # Guards all counter dicts: MetricsCollector is mutated by background
        # health probes and per-request RPC handlers, and read by /metrics
        # scrapes — all from different threads in the scheduler process.
        self._lock = threading.Lock()
        self._cb_transitions: dict[tuple, int] = {}
        self._cb_outcomes: dict[tuple, int] = {}
        self._prefill_errors: dict[tuple, int] = {}
        self._decode_errors: dict[tuple, int] = {}
        self._failovers: dict[str, int] = {}
        self._requests = 0

    def record_cb_transition(self, role: str, instance: str, old_state, new_state) -> None:
        key = (role, instance, _cb_name(old_state), _cb_name(new_state))
        with self._lock:
            self._cb_transitions[key] = self._cb_transitions.get(key, 0) + 1

    def record_cb_outcome(self, role: str, instance: str, outcome: str) -> None:
        key = (role, instance, outcome)
        with self._lock:
            self._cb_outcomes[key] = self._cb_outcomes.get(key, 0) + 1

    def record_health_transition(self, role: str, instance: str, healthy: bool) -> None:
        # health is a live gauge rendered from ServerState; nothing to accumulate
        pass

    def record_prefill_error(self, instance: str, reason: str) -> None:
        key = (instance, reason or "unknown")
        with self._lock:
            self._prefill_errors[key] = self._prefill_errors.get(key, 0) + 1

    def record_decode_error(self, instance: str, reason: str) -> None:
        key = (instance, reason or "unknown")
        with self._lock:
            self._decode_errors[key] = self._decode_errors.get(key, 0) + 1

    def record_failover(self, role: str) -> None:
        with self._lock:
            self._failovers[role] = self._failovers.get(role, 0) + 1

    def record_request(self) -> None:
        with self._lock:
            self._requests += 1

    def render(self) -> str:
        # Take the scheduler snapshot OUTSIDE the metrics lock to avoid a
        # lock-order inversion (scheduler.RLock -> metrics._lock elsewhere).
        snapshot = self.scheduler.get_health_snapshot() if self.scheduler is not None else []
        with self._lock:
            lines: list[str] = []
            if snapshot:
                lines.append("# HELP pd_proxy_worker_health 1 if node passed /health probe, else 0")
                lines.append("# TYPE pd_proxy_worker_health gauge")
                lines.append("# HELP pd_proxy_cb_state Circuit breaker state: -1=none,0=closed,1=open,2=half_open")
                lines.append("# TYPE pd_proxy_cb_state gauge")
                lines.append("# HELP pd_proxy_worker_available 1 if node is selectable, else 0")
                lines.append("# TYPE pd_proxy_worker_available gauge")
                for role, inst, healthy, cb_state, available in snapshot:
                    lines.append(f'pd_proxy_worker_health{{role="{role}",instance="{inst}"}} {1 if healthy else 0}')
                    cb_value = int(cb_state) if cb_state is not None else -1
                    lines.append(f'pd_proxy_cb_state{{role="{role}",instance="{inst}"}} {cb_value}')
                    lines.append(
                        f'pd_proxy_worker_available{{role="{role}",instance="{inst}"}} {1 if available else 0}'
                    )
            if self._cb_transitions:
                lines.append("# HELP pd_proxy_cb_state_transitions_total Circuit breaker state transitions")
                lines.append("# TYPE pd_proxy_cb_state_transitions_total counter")
                for (role, inst, frm, to), cnt in sorted(self._cb_transitions.items()):
                    lines.append(
                        f'pd_proxy_cb_state_transitions_total{{role="{role}",instance="{inst}",'
                        f'from="{frm}",to="{to}"}} {cnt}'
                    )
            if self._cb_outcomes:
                lines.append("# HELP pd_proxy_cb_outcomes_total Circuit breaker outcomes")
                lines.append("# TYPE pd_proxy_cb_outcomes_total counter")
                for (role, inst, outcome), cnt in sorted(self._cb_outcomes.items()):
                    lines.append(
                        f'pd_proxy_cb_outcomes_total{{role="{role}",instance="{inst}",outcome="{outcome}"}} {cnt}'
                    )
            if self._prefill_errors:
                lines.append("# HELP pd_proxy_prefill_errors_total Prefill failures")
                lines.append("# TYPE pd_proxy_prefill_errors_total counter")
                for (inst, reason), cnt in sorted(self._prefill_errors.items()):
                    lines.append(f'pd_proxy_prefill_errors_total{{prefiller="{inst}",reason="{reason}"}} {cnt}')
            if self._decode_errors:
                lines.append("# HELP pd_proxy_decode_errors_total Decode failures")
                lines.append("# TYPE pd_proxy_decode_errors_total counter")
                for (inst, reason), cnt in sorted(self._decode_errors.items()):
                    lines.append(f'pd_proxy_decode_errors_total{{decoder="{inst}",reason="{reason}"}} {cnt}')
            if self._failovers:
                lines.append("# HELP pd_proxy_failover_attempts_total Node-level failover attempts")
                lines.append("# TYPE pd_proxy_failover_attempts_total counter")
                for role, cnt in sorted(self._failovers.items()):
                    lines.append(f'pd_proxy_failover_attempts_total{{role="{role}"}} {cnt}')
            lines.append("# HELP pd_proxy_requests_total Total requests handled")
            lines.append("# TYPE pd_proxy_requests_total counter")
            lines.append(f"pd_proxy_requests_total {self._requests}")
            return "\n".join(lines) + "\n"


class SharedProxyScheduler:
    """Centralized mutable scheduling state shared by all uvicorn workers.

    Uses lazy-deletion min-heap: on priority change, push a new entry and
    bump the server's ``heap_seq`` counter; stale entries (whose seq does
    not match) are skipped on pop.
    """

    def __init__(
        self,
        prefiller_instances,
        decoder_instances,
        *,
        health_failure_threshold: int = DEFAULT_HEALTH_FAILURE_THRESHOLD,
        health_success_threshold: int = DEFAULT_HEALTH_SUCCESS_THRESHOLD,
        cb_failure_threshold: int = DEFAULT_CB_FAILURE_THRESHOLD,
        cb_success_threshold: int = DEFAULT_CB_SUCCESS_THRESHOLD,
        cb_recovery_timeout: float = DEFAULT_CB_RECOVERY_TIMEOUT_SECS,
        disable_circuit_breaker: bool = False,
    ):
        self._lock = threading.RLock()
        self.request_num = 0
        self.waiting_nodes: dict[str, tuple[str, tuple[str, int], int]] = {}
        self._pools: dict[ServerRole, RolePools] = {
            ServerRole.PREFILL: RolePools(),
            ServerRole.DECODE: RolePools(),
        }
        self._ordinal = 0
        self._health_failure_threshold = health_failure_threshold
        self._health_success_threshold = health_success_threshold
        self._cb_failure_threshold = cb_failure_threshold
        self._cb_success_threshold = cb_success_threshold
        self._cb_recovery_timeout = cb_recovery_timeout
        self._disable_circuit_breaker = disable_circuit_breaker
        self.metrics = MetricsCollector(self)

        for host, port in prefiller_instances:
            self._add_server_no_lock(ServerRole.PREFILL, host, port)
        for host, port in decoder_instances:
            self._add_server_no_lock(ServerRole.DECODE, host, port)

    def _wire_circuit_breaker(self, role: ServerRole, entry: BackendServer) -> None:
        """Attach a configured CircuitBreaker with metrics hooks to a server."""
        entry.circuit_breaker = CircuitBreaker(
            failure_threshold=self._cb_failure_threshold,
            success_threshold=self._cb_success_threshold,
            recovery_timeout=self._cb_recovery_timeout,
            enabled=not self._disable_circuit_breaker,
            name=f"{role.value}:{server_key(entry.host, entry.port)}",
            on_transition=self._on_cb_transition,
            on_outcome=self._on_cb_outcome,
        )

    def _on_cb_transition(self, name: str, old_state, new_state) -> None:
        try:
            role, instance = name.split(":", 1)
        except ValueError:
            return
        self.metrics.record_cb_transition(role, instance, old_state, new_state)

    def _on_cb_outcome(self, name: str, outcome: str) -> None:
        try:
            role, instance = name.split(":", 1)
        except ValueError:
            return
        self.metrics.record_cb_outcome(role, instance, outcome)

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

    def _pop_valid(self, role: ServerRole, *, exclude: set[str] | None = None) -> str:
        """Pop the lowest-priority *available* server key.

        Hard-isolates nodes that are not ``is_available()`` (unhealthy or
        circuit open) and any key in ``exclude`` (per-request failover
        exclusions): such entries are collected and pushed back so recovered
        nodes rejoin the pool automatically. Tainted (draining) nodes are NOT
        skipped here -- the taint mechanism is for manual /instances/remove.
        """
        pool = self._pool(role)
        exclude = exclude or set()
        skipped: list[tuple[float, int, int, str]] = []
        key: str | None = None
        while pool.heap:
            entry_tuple = heapq.heappop(pool.heap)
            _, _, seq, k = entry_tuple
            if k not in pool.servers:
                continue
            entry = pool.servers[k]
            if entry.heap_seq != seq:
                continue
            if k in exclude or not entry.is_available():
                skipped.append(entry_tuple)
                continue
            key = k
            break
        for item in skipped:
            heapq.heappush(pool.heap, item)
        if key is None:
            raise RuntimeError(f"No available {role.value} servers")
        return key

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
        entry = BackendServer(host, int(port), self._next_ordinal())
        self._wire_circuit_breaker(role, entry)
        pool.servers[key] = entry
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

    def _node_info(self, role: ServerRole, key: str, entry: BackendServer) -> dict[str, Any]:
        cb_state = entry.circuit_breaker.state if entry.circuit_breaker is not None else None
        return {
            "instance": key,
            "healthy": entry.healthy,
            "cb": _cb_name(cb_state),
            "available": entry.is_available(),
        }

    def get_health_snapshot(self) -> list[tuple[str, str, bool, CBState | None, bool]]:
        """Return per-node health/cb/availability for /metrics rendering.

        Tuple: (role_value, key, healthy, cb_state_or_None, available).
        Runs under the lock so the snapshot is consistent.
        """
        with self._lock:
            out: list[tuple[str, str, bool, CBState | None, bool]] = []
            for role in ServerRole:
                for key, entry in sorted(self._pool(role).servers.items(), key=lambda i: i[1].ordinal):
                    cb_state = entry.circuit_breaker.state if entry.circuit_breaker is not None else None
                    out.append((role.value, key, entry.healthy, cb_state, entry.is_available()))
            return out

    def healthcheck(self) -> dict[str, Any]:
        with self._lock:
            prefillers = [
                self._node_info(ServerRole.PREFILL, k, e)
                for k, e in sorted(self.prefillers.items(), key=lambda i: i[1].ordinal)
            ]
            decoders = [
                self._node_info(ServerRole.DECODE, k, e)
                for k, e in sorted(self.decoders.items(), key=lambda i: i[1].ordinal)
            ]
            if not any(n["available"] for n in prefillers) or not any(n["available"] for n in decoders):
                status = "unavailable"
            elif any(not n["available"] for n in prefillers + decoders):
                status = "degraded"
            else:
                status = "ok"
            return {
                "status": status,
                "prefill_instances": len(self.prefillers),
                "decode_instances": len(self.decoders),
                "request_num": self.request_num,
                "prefillers": prefillers,
                "decoders": decoders,
            }

    def _pick_server(
        self,
        role: ServerRole,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
        affinity_key: str | None = None,
        exclude: set[str] | None = None,
    ) -> dict[str, Any]:
        if affinity_key and role is ServerRole.PREFILL:
            pool = self._pool(role)
            exclude = exclude or set()
            # Affinity only narrows the candidates: tainted, unavailable
            # (unhealthy / circuit-open) and per-request excluded nodes stay isolated.
            candidates = {
                candidate
                for candidate, server in pool.servers.items()
                if candidate not in pool.tainted and candidate not in exclude and server.is_available()
            }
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
            key = self._pop_valid(role, exclude=exclude)
        entry = self._pool(role).servers[key]
        if active_tokens:
            entry.active_tokens += load
        if kv_cache:
            entry.active_kv_cache += load
        self._push_heap(role, key)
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
            self.metrics.record_request()
            return picked

    def reserve_prefill_kv(self, load: float, affinity_key: str | None = None) -> dict[str, Any]:
        """Pick a prefiller for recompute without bumping the active request count."""
        with self._lock:
            return self._pick_server(ServerRole.PREFILL, load, kv_cache=True, affinity_key=affinity_key)

    def pick_decoder(self, load: float) -> dict[str, Any]:
        with self._lock:
            return self._pick_server(ServerRole.DECODE, load, active_tokens=True)

    def pick_prefiller_excluding(self, load: float, exclude_keys: list[str]) -> dict[str, Any]:
        """Pick an available prefiller for recompute/failover, excluding given keys."""
        with self._lock:
            return self._pick_server(ServerRole.PREFILL, load, kv_cache=True, exclude=set(exclude_keys))

    def pick_decoder_excluding(self, load: float, exclude_keys: list[str]) -> dict[str, Any]:
        """Pick an available decoder, excluding given (failed) keys for failover."""
        with self._lock:
            return self._pick_server(ServerRole.DECODE, load, active_tokens=True, exclude=set(exclude_keys))

    def is_node_available(self, role: ServerRole, key: str) -> bool:
        with self._lock:
            entry = self._pool(role).servers.get(key)
            if entry is None:
                return False
            return entry.is_available()

    def record_outcome(self, role: ServerRole, key: str, success: bool, status_code: int = 0) -> None:
        """Feed a real request outcome into a node's circuit breaker.

        Called by workers via runtime.schedule (RPC in multi-process mode).
        Only scalar args cross the wire; the CircuitBreaker object never leaves
        the scheduler process.
        """
        with self._lock:
            entry = self._pool(role).servers.get(key)
            if entry is None or entry.circuit_breaker is None:
                return
            if success:
                entry.circuit_breaker.record_success()
            else:
                entry.circuit_breaker.record_failure(status_code=status_code or None)

    def apply_health_result(self, role: ServerRole, key: str, healthy: bool) -> None:
        """Apply a passive /health probe result, flipping ``healthy`` at the
        configured success/failure thresholds. Called by NodeListener in the
        scheduler's own process."""
        with self._lock:
            entry = self._pool(role).servers.get(key)
            if entry is None:
                return
            if healthy:
                entry.consecutive_health_failures = 0
                entry.consecutive_health_successes += 1
                if not entry.healthy and entry.consecutive_health_successes >= self._health_success_threshold:
                    entry.healthy = True
                    logger.info("[health] %s %s recovered (healthy=True)", role.value, key)
                    self.metrics.record_health_transition(role.value, key, True)
            else:
                entry.consecutive_health_successes = 0
                entry.consecutive_health_failures += 1
                if entry.healthy and entry.consecutive_health_failures >= self._health_failure_threshold:
                    entry.healthy = False
                    logger.warning("[health] %s %s marked unhealthy (healthy=False)", role.value, key)
                    self.metrics.record_health_transition(role.value, key, False)

    def record_prefill_error(self, key: str, reason: str) -> None:
        self.metrics.record_prefill_error(key, reason)

    def record_decode_error(self, key: str, reason: str) -> None:
        self.metrics.record_decode_error(key, reason)

    def record_failover(self, role: str) -> None:
        self.metrics.record_failover(role)

    def render_metrics(self) -> str:
        return self.metrics.render()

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
    ) -> None:
        with self._lock:
            if release_prefill_kv:
                self._release_load(ServerRole.PREFILL, prefiller_key, prefiller_load, kv_cache=True)
            self._release_load(ServerRole.DECODE, decoder_key, decoder_load, active_tokens=True)
            self.request_num = max(0, self.request_num - 1)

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
            # Passive /health probing of active nodes (mirrors vllm-router).
            if not args.disable_health_check:
                try:
                    asyncio.run(self._probe_all())
                except Exception as e:  # noqa: BLE001
                    logger.error("health probe cycle error: %s", e)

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
            interval = args.health_check_interval if not args.disable_health_check else args.waiting_retry_interval
            time.sleep(interval)

    async def _probe_all(self) -> None:
        """Concurrently probe /health of every active prefiller/decoder and
        feed results into ``apply_health_result``. Uses a bare-host URL (NOT
        the server client's base_url=.../v1, which would turn /health into
        /v1/health -> 404 on mock/real vLLM)."""
        snapshot = self.scheduler.get_snapshot()
        targets: list[tuple[ServerRole, str, str, int]] = []
        for s in snapshot["prefill_instances"]:
            targets.append((ServerRole.PREFILL, server_key(s["host"], s["port"]), s["host"], s["port"]))
        for s in snapshot["decode_instances"]:
            targets.append((ServerRole.DECODE, server_key(s["host"], s["port"]), s["host"], s["port"]))

        async def probe(role: ServerRole, key: str, host: str, port: int) -> None:
            ok = await self.check_instance_status(host, port)
            self.scheduler.apply_health_result(role, key, ok)

        await asyncio.gather(*[probe(*t) for t in targets], return_exceptions=True)

    @staticmethod
    async def check_instance_status(host: str, port: int) -> bool:
        """Probe the node's health endpoint at the ROOT path (not /v1/...).

        2xx => healthy. Uses a bare-host client so /health resolves correctly
        instead of being mangled into /v1/health (which 404s).
        """
        args = get_global_args()
        endpoint = args.health_check_endpoint
        url = f"{build_server_url(host, port)}{endpoint}"
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        try:
            async with httpx.AsyncClient(timeout=args.health_check_timeout) as client:
                response = await client.get(url, headers=headers)
                return response.status_code < 400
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
        "--workers",
        type=int,
        default=4,
        help="Worker count. Uses independent listeners when supported; backend scheduling state is shared.",
    )
    # --- health check (passive /health probing; mirrors vllm-router) ---
    parser.add_argument(
        "--health-check-interval",
        type=float,
        default=5,
        help="Seconds between /health probes of active nodes",
    )
    parser.add_argument(
        "--health-check-timeout",
        type=float,
        default=2,
        help="Timeout (seconds) for a single /health probe",
    )
    parser.add_argument(
        "--health-failure-threshold",
        type=int,
        default=DEFAULT_HEALTH_FAILURE_THRESHOLD,
        help="Consecutive probe failures to mark a node unhealthy",
    )
    parser.add_argument(
        "--health-success-threshold",
        type=int,
        default=DEFAULT_HEALTH_SUCCESS_THRESHOLD,
        help="Consecutive probe successes to mark a node healthy again",
    )
    parser.add_argument(
        "--health-check-endpoint",
        type=str,
        default="/health",
        help="Health probe endpoint (root path, not /v1/...)",
    )
    parser.add_argument(
        "--disable-health-check",
        action="store_true",
        help="Disable passive /health probing of active nodes",
    )
    # --- circuit breaker (active, driven by request outcomes) ---
    parser.add_argument(
        "--cb-failure-threshold",
        type=int,
        default=DEFAULT_CB_FAILURE_THRESHOLD,
        help="Consecutive request failures to open a node's circuit",
    )
    parser.add_argument(
        "--cb-success-threshold",
        type=int,
        default=DEFAULT_CB_SUCCESS_THRESHOLD,
        help="Half-open consecutive successes to close a circuit",
    )
    parser.add_argument(
        "--cb-recovery-timeout-secs",
        type=float,
        default=DEFAULT_CB_RECOVERY_TIMEOUT_SECS,
        help="Seconds in OPEN before lazily transitioning to HALF_OPEN",
    )
    parser.add_argument(
        "--disable-circuit-breaker",
        action="store_true",
        help="Disable the circuit breaker (can_execute always True)",
    )
    # --- request-level failover (the gap vllm-router leaves open in PD mode) ---
    parser.add_argument(
        "--failover-max-retries",
        type=int,
        default=DEFAULT_FAILOVER_MAX_RETRIES,
        help="Max distinct prefiller nodes tried on prefill failure",
    )
    parser.add_argument(
        "--failover-max-decoders",
        type=int,
        default=DEFAULT_FAILOVER_MAX_DECODERS,
        help="Max distinct decoder nodes tried on decode failure",
    )
    parser.add_argument(
        "--disable-failover",
        action="store_true",
        help="Disable node-level failover (fall back to same-node retries)",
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


def scheduler_reliability_options(args: argparse.Namespace) -> dict[str, Any]:
    """Map the health-check and circuit-breaker CLI flags onto scheduler kwargs."""
    return {
        "health_failure_threshold": args.health_failure_threshold,
        "health_success_threshold": args.health_success_threshold,
        "cb_failure_threshold": args.cb_failure_threshold,
        "cb_success_threshold": args.cb_success_threshold,
        "cb_recovery_timeout": args.cb_recovery_timeout_secs,
        "disable_circuit_breaker": args.disable_circuit_breaker,
    }


def failover_settings(args: argparse.Namespace) -> tuple[bool, int, int]:
    """Return whether failover is enabled and the limits for prefillers and decoders.

    Each option is looked up with its default because unit tests may pass an
    ``argparse.Namespace`` that only holds the options they exercise.
    """
    return (
        not getattr(args, "disable_failover", False),
        getattr(args, "failover_max_retries", DEFAULT_FAILOVER_MAX_RETRIES),
        getattr(args, "failover_max_decoders", DEFAULT_FAILOVER_MAX_DECODERS),
    )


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

    shared_scheduler = SharedProxyScheduler(
        args.prefiller_instances, args.decoder_instances, **scheduler_reliability_options(args)
    )
    NodeListener(shared_scheduler)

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
    shared_scheduler = SharedProxyScheduler(
        args.prefiller_instances, args.decoder_instances, **scheduler_reliability_options(args)
    )
    NodeListener(shared_scheduler)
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


def build_prefill_request(req_data: dict, api: str = "/chat/completions") -> dict:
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
    if api == "/responses":
        payload["max_output_tokens"] = 1
        for key in ("max_tokens", "min_tokens", "max_completion_tokens"):
            payload.pop(key, None)
    return payload


async def send_request_to_service(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    req_data = build_prefill_request(req_data, endpoint)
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
            if first_chunk_sent or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except Exception as exc:
            # Propagate an interrupted read so the frame parser flushes only on clean EOF.
            if first_chunk_sent or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def _abort_prefill_selection(
    runtime: WorkerRuntime,
    prefiller_key: str,
    prefiller_score: float,
    *,
    is_initial_request: bool,
) -> None:
    if is_initial_request:
        await runtime.schedule("finish_request", prefiller_key, prefiller_score, None, 0.0, release_prefill_kv=True)
    else:
        await runtime.schedule("release_prefill_kv", prefiller_key, prefiller_score)


async def _finish_instance(runtime: WorkerRuntime, info: InstanceInfo, *, release_prefill_kv: bool) -> None:
    await runtime.schedule(
        "finish_request",
        info.prefiller_key,
        info.prefiller_score,
        None if info.decoder_released else info.decoder_key,
        info.decoder_score,
        release_prefill_kv,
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
    excluded_prefillers: set[str] | None = None,
) -> InstanceInfo:
    """Pick a prefiller, run the prefill request, then pick a decoder.

    Request-level failover: each prefiller gets the regular same-node retries.
    When they are exhausted and failover is enabled, the failed prefiller is
    excluded and a different one is selected, for up to ``failover_max_retries``
    other nodes. Each outcome is fed to the node's circuit breaker.
    """
    runtime = get_runtime()
    args = get_global_args()
    prefiller_score = calculate_prefill_score(request_length)
    decoder_score = calculate_decode_score(request_length)
    request_id = req_data.get("request_id") or next_req_id()
    failover_enabled, max_prefillers, _ = failover_settings(args)

    excluded = set(excluded_prefillers) if excluded_prefillers else set()
    began = False  # did begin_request bump request_num?
    affinity_key = conversation_affinity_key(req_data) if args.enable_prefill_affinity else None
    prefill_error: Exception | None = None
    pick_error: RuntimeError | None = None

    response = None
    prefiller_key = ""
    attempt = 0
    while True:
        # --- pick a prefiller (with exclusion on failover attempts) ---
        try:
            if attempt == 0:
                if is_initial_request:
                    prefiller = await runtime.schedule("begin_request", prefiller_score, affinity_key)
                    began = True
                else:
                    prefiller = await runtime.schedule("reserve_prefill_kv", prefiller_score, affinity_key)
            else:
                prefiller = await runtime.schedule("pick_prefiller_excluding", prefiller_score, list(excluded))
        except RuntimeError as exc:
            # The scheduler raises when no prefiller is (left) available:
            # every one is unhealthy, circuit-open or excluded.
            pick_error = exc
            break
        prefiller_key = prefiller["key"]
        attempt += 1

        # --- send the prefill request ---
        try:
            response = await send_request_to_service(
                await runtime.get_client(ServerRole.PREFILL, prefiller_key),
                api,
                req_data,
                request_id,
                max_retries=args.max_retries,
                base_delay=args.retry_delay,
            )
            await runtime.schedule("record_outcome", ServerRole.PREFILL, prefiller_key, True, 200)
            break  # success
        except asyncio.CancelledError:
            # Finish the release even though the request was cancelled.
            with CancelScope(shield=True):
                await _abort_prefill_selection(
                    runtime, prefiller_key, prefiller_score, is_initial_request=is_initial_request
                )
            raise
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None) or 0
            await runtime.schedule("record_outcome", ServerRole.PREFILL, prefiller_key, False, status_code)
            await runtime.schedule("release_prefill_kv", prefiller_key, prefiller_score)
            response = None
            prefill_error = exc
            # Stop at the first 4xx (every node would answer the same), when
            # failover is disabled, or when failover_max_retries other nodes
            # were tried.
            tried_enough = attempt > max_prefillers
            if not failover_enabled or 400 <= status_code < 500 or tried_enough:
                break
            excluded.add(prefiller_key)
            await runtime.schedule("record_failover", "prefill")
            # A fixed label keeps exception texts out of /metrics and the
            # metric's label values bounded.
            reason = f"http{status_code}" if status_code else "network"
            await runtime.schedule("record_prefill_error", prefiller_key, reason)
            logger.warning("[failover] prefiller %s failed (%s); trying another", prefiller_key, reason)

    if response is None:
        # Undo the request_num bump from begin_request before failing the request.
        if began:
            await runtime.schedule("finish_request", None, 0.0, None, 0.0, False)
        if prefill_error is None:
            # No prefiller could be selected: every one is unhealthy, circuit-open
            # or excluded.
            raise NoAvailableNodeError(f"no available prefiller: {pick_error}")
        if isinstance(prefill_error, httpx.HTTPStatusError) or attempt == 1:
            # Forward the last prefiller's answer with its status and body. It is
            # also what a 4xx deserves when it followed an excluded prefiller:
            # the request itself was rejected, not the backend. Without failover,
            # keep raising the original error.
            raise prefill_error
        # Failover moved on to other prefillers and the last one did not answer.
        raise NoAvailableNodeError(f"prefill failed on all tried prefillers {sorted(excluded)}")

    response_json = response.json()
    kv_transfer_params = response_json.get("kv_transfer_params", {})
    if kv_transfer_params:
        req_data["kv_transfer_params"] = kv_transfer_params
    prefiller_cached_tokens = extract_cached_tokens_for_api(api, response_json)

    decoder_key = None
    try:
        decoder = await runtime.schedule("pick_decoder", decoder_score)
        decoder_key = decoder["key"]
        prefiller_client = await runtime.get_client(ServerRole.PREFILL, prefiller_key)
        decoder_client = await runtime.get_client(ServerRole.DECODE, decoder_key)
    except RuntimeError as exc:
        # No decoder can be selected: every decoder is unhealthy or circuit-open.
        await _abort_prefill_selection(runtime, prefiller_key, prefiller_score, is_initial_request=is_initial_request)
        if decoder_key is not None:
            await runtime.schedule("release_decoder", decoder_key, decoder_score)
        raise NoAvailableNodeError(f"no available decoder: {exc}") from exc
    except (Exception, asyncio.CancelledError):
        with CancelScope(shield=True):
            await _abort_prefill_selection(
                runtime, prefiller_key, prefiller_score, is_initial_request=is_initial_request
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


class DecodeStreamingResponse(StreamingResponse):
    def __init__(self, frames: AsyncGenerator[bytes, None], media_type: str):
        super().__init__(frames, media_type=media_type)
        self.frames = frames

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self.frames.aclose()


async def open_decode_stream(
    api: str,
    req_data: dict,
    info: InstanceInfo,
    request_length: int,
) -> tuple[AsyncGenerator[bytes, None], bytes]:
    """Open the decode stream and read its first chunk, failing over on early errors.

    ``handle_completions_impl`` pre-reads the first chunk so an initial decode
    failure can be answered with the real HTTP status. When node-level failover
    is enabled, a decoder that fails before producing any data is replaced
    first: another decoder serves the request while the prefiller is still
    available (its KV is reused), otherwise the request is prefilled again on a
    fresh prefiller/decoder pair.

    The original ``httpx`` error is raised when failover is disabled, when the
    request itself was rejected (4xx) or when no decoder is left to try, so the
    caller forwards it unchanged.

    ``info`` is updated in place whenever the request moves to another
    prefiller/decoder pair, so the caller's cleanup releases the pair that
    holds the request's reservations even if this function then fails.

    Returns:
        The opened stream and its first chunk (empty when the decoder ended
        the response without any data).
    """
    runtime = get_runtime()
    args = get_global_args()
    failover_enabled, _, max_decoders = failover_settings(args)
    excluded_decoders: set[str] = set()
    while True:
        decoder_client = await runtime.get_client(ServerRole.DECODE, info.decoder_key)
        stream = stream_service_response(
            decoder_client,
            api,
            req_data,
            request_id=info.request_id,
            max_retries=args.max_retries,
            base_delay=args.retry_delay,
        )
        try:
            first_chunk = await stream.__anext__()
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            error = exc
            status_code = getattr(getattr(exc, "response", None), "status_code", None) or 0
            await runtime.schedule("record_outcome", ServerRole.DECODE, info.decoder_key, False, status_code)
            await _release_decoder_once(runtime, info)
            await runtime.schedule("record_decode_error", info.decoder_key, "early")
            no_decoder_left = len(excluded_decoders) >= max_decoders
            if not failover_enabled or 400 <= status_code < 500 or no_decoder_left:
                raise
            excluded_decoders.add(info.decoder_key)
            await runtime.schedule("record_failover", "decode")
            logger.warning(
                "[failover] decoder %s failed (%s); trying another decoder",
                info.decoder_key,
                f"http{status_code}" if status_code else "network",
            )
        except StopAsyncIteration:
            return stream, b""
        else:
            return stream, first_chunk

        if await runtime.schedule("is_node_available", ServerRole.PREFILL, info.prefiller_key):
            try:
                decoder = await runtime.schedule("pick_decoder_excluding", info.decoder_score, list(excluded_decoders))
            except RuntimeError:
                # Every other decoder is excluded, unhealthy or circuit-open.
                raise error from None
            info.decoder_key = decoder["key"]
            info.decoder_host = decoder["host"]
            info.decoder_port = decoder["port"]
            info.decoder_released = False
        else:
            # The KV is lost with the prefiller, so prefill again on a fresh
            # pair. The previous prefiller's KV is released only after the new
            # pair is reserved: if the assignment fails, the caller's regular
            # cleanup still releases it exactly once.
            new_info = await assign_instances(api, req_data, request_length, is_initial_request=False)
            previous_prefiller = (info.prefiller_key, info.prefiller_score)
            for attribute in fields(InstanceInfo):
                setattr(info, attribute.name, getattr(new_info, attribute.name))
            await runtime.schedule("release_prefill_kv", *previous_prefiller)


async def handle_completions_impl(api: str, request: Request):
    runtime = get_runtime()
    args = get_global_args()
    request_released = False
    try:
        req_data = await request.json()
        if api == "/responses":
            # Reject before scheduling: P must finish before D starts, and
            # response history is local to each backend instance.
            for param, unsupported in (
                ("background", req_data.get("background")),
                ("previous_response_id", req_data.get("previous_response_id") is not None),
            ):
                if unsupported:
                    raise HTTPException(
                        status_code=400,
                        detail=f"PD proxy does not support {param}. Use explicit input history and background=false.",
                    )
        if args.enable_prefill_affinity and (session_id := request.headers.get("X-Session-Id")):
            req_data["user"] = session_id
        if request_id := request.headers.get("X-Request-Id"):
            req_data["request_id"] = request_id
        req_body = await request.body()
        request_length = len(req_body)
        instance_info = await assign_instances(api, req_data, request_length, is_initial_request=True)
        stream_flag = bool(req_data.get("stream", False))
        native = api in ("/messages", "/responses")
        chat_flag = api in ("/chat/completions", "/messages")
        # Legacy streaming choices count frames, while native APIs report generated tokens.
        completion_count = "completion_frames" if stream_flag and not native else "completion_tokens"

        if "prompt" in req_data and not native:
            origin_prompt = req_data["prompt"]
        elif chat_flag:
            messages = req_data.get("messages") or []
            origin_prompt = messages[0].get("content", "") if messages else ""
        elif api == "/responses":
            response_input = req_data.get("input", "")
            origin_prompt = (
                response_input
                if isinstance(response_input, str)
                else response_input[0].get("content", "")
                if response_input
                else ""
            )
        else:
            origin_prompt = ""
        token_limit = "max_output_tokens" if api == "/responses" else "max_tokens"
        origin_max_tokens = req_data.get(token_limit)
        if api in ("/chat/completions", "/completions"):
            origin_max_tokens = req_data.get("max_tokens", 16)

        # Pre-open the decode response BEFORE committing the ASGI 200 head so an
        # initial decode 4xx/5xx/connection failure can be returned with the real
        # HTTP status code instead of an empty 200. On success the opened stream
        # (first chunk already read) is handed to generate_stream via these vars.
        # open_decode_stream switches to another decoder first when that is possible.
        preopened_gen = None
        preopened_first = b""
        try:
            preopened_gen, preopened_first = await open_decode_stream(api, req_data, instance_info, request_length)
        except asyncio.CancelledError:
            with CancelScope(shield=True):
                await _finish_instance(runtime, instance_info, release_prefill_kv=True)
                request_released = True
            raise
        except httpx.HTTPStatusError as exc:
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
            request_released = True
            return Response(
                content=exc.response.content, status_code=exc.response.status_code, media_type="application/json"
            )
        except httpx.RequestError as exc:
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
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
            previous_items: list[dict] = []
            sequence_number = 0
            response_id = None
            index_key = "index" if api == "/messages" else "output_index"
            next_index = 0
            backend_gen = preopened_gen
            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens
            reassignment_error: BaseException | None = None

            async def release_prefill_kv_once() -> None:
                nonlocal released_kv
                if not released_kv:
                    await runtime.schedule(
                        "release_prefill_kv", instance_info.prefiller_key, instance_info.prefiller_score
                    )
                    released_kv = True

            try:
                # Register cleanup before returning the response, including a disconnect at the response head.
                yield b""
                while retry:
                    retry = False
                    attempt_text = ""
                    attempt_items: list[dict] = []
                    completed_items: dict[int, dict] = {}
                    index_offset = next_index
                    structured_output = False
                    final_document: dict | None = None
                    final_body: bytes | None = None
                    if preopened_gen is not None:
                        backend_gen = preopened_gen
                        gen = _replay_first_chunk(preopened_first, preopened_gen)
                        preopened_gen = None
                    else:
                        decoder_client = await runtime.get_client(ServerRole.DECODE, instance_info.decoder_key)
                        backend_gen = stream_service_response(
                            decoder_client,
                            api,
                            req_data,
                            request_id=instance_info.request_id,
                            max_retries=args.max_retries,
                            base_delay=args.retry_delay,
                        )
                        gen = backend_gen
                    async with aclosing(iter_response_frames(gen)) as frames:
                        async for frame in frames:
                            chunk = frame.raw
                            if not released_kv and chunk:
                                await release_prefill_kv_once()
                            if frame.payload is None:
                                if stream_flag:
                                    yield chunk
                                continue
                            chunk_json = frame.payload
                            is_sse = frame.is_sse
                            event_type = chunk_json.get("type")
                            content = ""
                            stop_reason = None
                            used_tokens: int | None = None
                            token_credit = 0
                            rewrite = False

                            if native and is_sse and index_key in chunk_json:
                                index = chunk_json[index_key] + index_offset
                                next_index = max(next_index, index + 1)
                                if index_offset:
                                    chunk_json[index_key] = index
                                    rewrite = True

                            if api == "/messages":
                                result = chunk_json.get("delta", {}) if event_type == "message_delta" else chunk_json
                                if event_type == "message_start" and retry_count:
                                    continue
                                if event_type == "content_block_start":
                                    block = chunk_json.get("content_block", {})
                                    attempt_items.append(block)
                                    structured_output |= block.get("type") != "text"
                                    attempt_text += block.get("text", "")
                                elif event_type == "content_block_delta":
                                    delta = chunk_json.get("delta", {})
                                    structured_output |= delta.get("type") != "text_delta"
                                    attempt_text += delta.get("text", "")
                                if not is_sse:
                                    attempt_items = chunk_json.get("content", [])
                                    structured_output = any(item.get("type") != "text" for item in attempt_items)
                                    attempt_text = "".join(item.get("text", "") for item in attempt_items)
                                    if retry_count and "content" in chunk_json:
                                        chunk_json["content"] = previous_items + attempt_items
                                        rewrite = True
                                if not is_sse or event_type == "message_delta":
                                    content = attempt_text
                                    stop_reason = result.get("stop_reason")
                                    if (
                                        stop_reason == "stop_sequence"
                                        and result.get("stop_sequence") == "recomputed"
                                        and "recomputed" not in (req_data.get("stop_sequences") or [])
                                    ):
                                        stop_reason = "recomputed"
                                    usage = chunk_json.get("usage") or result.get("usage") or {}
                                    used_tokens = usage.get("output_tokens")

                            elif api == "/responses":
                                response_obj = chunk_json.get("response")
                                result = response_obj if isinstance(response_obj, dict) else chunk_json
                                if retry_count and event_type in ("response.created", "response.in_progress"):
                                    continue
                                if is_sse and not response_id:
                                    response_id = chunk_json.get("response_id")
                                    if isinstance(response_obj, dict):
                                        response_id = response_obj.get("id") or response_id
                                if retry_count and response_id:
                                    # Some backends also include a response ID on individual item events.
                                    if "response_id" in chunk_json:
                                        chunk_json["response_id"] = response_id
                                        rewrite = True
                                    if isinstance(response_obj, dict):
                                        result["id"] = response_id
                                        rewrite = True
                                if event_type == "response.output_text.delta":
                                    attempt_text += chunk_json.get("delta", "")
                                elif event_type in ("response.output_item.added", "response.output_item.done"):
                                    item = chunk_json["item"]
                                    structured_output |= item.get("type") != "message"
                                    if event_type == "response.output_item.done":
                                        completed_items[chunk_json["output_index"]] = item
                                elif event_type in ("response.content_part.added", "response.content_part.done"):
                                    structured_output |= chunk_json["part"].get("type") != "output_text"
                                if not is_sse or event_type in ("response.completed", "response.incomplete"):
                                    attempt_items = result.get("output") or [
                                        completed_items[i] for i in sorted(completed_items)
                                    ]
                                    structured_output |= any(
                                        item.get("type") != "message"
                                        or any(part.get("type") != "output_text" for part in item.get("content", []))
                                        for item in attempt_items
                                    )
                                    content = (
                                        "".join(
                                            part.get("text", "")
                                            for item in attempt_items
                                            for part in item.get("content", [])
                                        )
                                        or attempt_text
                                    )
                                    stop_reason = result.get("stop_reason")
                                    usage = result.get("usage") or {}
                                    used_tokens = usage.get("output_tokens")
                                    if retry_count and (is_sse or "output" in result):
                                        result["output"] = previous_items + attempt_items
                                        rewrite = True

                            else:
                                # Preserve Chat/Completions text continuation and token accounting.
                                choices = chunk_json.get("choices", [])
                                if choices:
                                    choice = choices[0]
                                    delta, message = choice.get("delta") or {}, choice.get("message") or {}
                                    content = delta.get("content") or message.get("content") or choice.get("text") or ""
                                    stop_reason = choice.get("stop_reason")
                                    completion_tokens += (
                                        1
                                        if stream_flag
                                        else (chunk_json.get("usage") or {}).get("completion_tokens", 0)
                                    )
                                    token_credit = retry_count + 1
                                else:
                                    if not stream_flag:
                                        # Keep metadata and usage without replacing existing choices.
                                        if final_document is None:
                                            final_document = dict(chunk_json)
                                        else:
                                            for key, value in chunk_json.items():
                                                if key != "choices":
                                                    final_document[key] = value
                                        continue
                                    rewrite = update_cached_tokens_in_chunk(
                                        chunk_json, reported_prefiller_cached_tokens
                                    )

                            generated_token += content
                            if stop_reason == "recomputed":
                                if structured_output:
                                    raise RecomputeError("Recompute continuation requires text-only output.")
                                if native and origin_max_tokens is not None:
                                    if type(used_tokens) is not int or used_tokens < 0:
                                        raise RecomputeError(
                                            "Recompute requires a valid output_tokens count to update the token budget."
                                        )
                                    completion_tokens += used_tokens
                                retry = True
                                retry_count += 1
                                previous_request_id = instance_info.request_id
                                previous_token_limit = req_data.get(token_limit, origin_max_tokens)
                                if api == "/responses":
                                    if isinstance(response_input, str) or not response_input:
                                        req_data["input"] = (response_input or "") + generated_token
                                    else:
                                        if (
                                            response_input[0].get("type", "message") != "message"
                                            or "content" not in response_input[0]
                                        ):
                                            raise RecomputeError(
                                                "Recompute requires a first input message with content."
                                            )
                                        response_input[0]["content"] = (
                                            origin_prompt
                                            + (
                                                [{"type": "input_text", "text": generated_token}]
                                                if generated_token
                                                else []
                                            )
                                            if isinstance(origin_prompt, list)
                                            else origin_prompt + generated_token
                                        )
                                elif chat_flag:
                                    messages[0]["content"] = (
                                        origin_prompt
                                        + ([{"type": "text", "text": generated_token}] if generated_token else [])
                                        if isinstance(origin_prompt, list)
                                        else (origin_prompt or "") + generated_token
                                    )
                                else:
                                    req_data["prompt"] = origin_prompt + generated_token
                                if origin_max_tokens is not None:
                                    req_data[token_limit] = origin_max_tokens - completion_tokens + token_credit
                                req_data.pop("kv_transfer_params", None)
                                previous_items.extend(attempt_items)
                                # Close the abandoned decode before selecting the next P/D.
                                await frames.aclose()
                                tmp_request_length = len(json.dumps(req_data).encode("utf-8"))
                                try:
                                    instance_info = await reassign_instances(
                                        api,
                                        req_data,
                                        tmp_request_length,
                                        instance_info,
                                        previous_prefiller_kv_released=released_kv,
                                    )
                                except BaseException as error:
                                    # Raised while selecting the next pair (its prefiller failed or
                                    # nothing is selectable), not by the abandoned decode stream.
                                    reassignment_error = error
                                    raise
                                released_kv = False
                                logger.info(
                                    "[PD-RECOMPUTE] request goes back to P: request_id=%s->%s, prefiller=%s, "
                                    "retry_count=%d, generated_chars=%d, %s=%d, %s=%s->%s",
                                    previous_request_id,
                                    instance_info.request_id,
                                    instance_info.prefiller_key,
                                    retry_count,
                                    len(generated_token),
                                    completion_count,
                                    completion_tokens,
                                    token_limit,
                                    previous_token_limit,
                                    req_data.get(token_limit),
                                )
                                break
                            if native:
                                rewrite |= write_cached_tokens_for_api(
                                    api, chunk_json, instance_info.prefiller_cached_tokens
                                )
                            if not stream_flag:
                                if native:
                                    if not is_sse:
                                        final_body = encode_response_chunk(chunk_json, False) if rewrite else chunk
                                else:
                                    if retry_count:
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
                            if "sequence_number" in chunk_json:
                                if retry_count:
                                    chunk_json["sequence_number"] = sequence_number
                                    rewrite = True
                                sequence_number = chunk_json["sequence_number"] + 1
                            if rewrite:
                                chunk = (
                                    _replace_sse_data(chunk, chunk_json)
                                    if is_sse
                                    else encode_response_chunk(chunk_json, False)
                                )
                            yield chunk
                    if not stream_flag and not retry:
                        if final_document is not None and final_document.get("choices"):
                            update_cached_tokens_in_chunk(final_document, reported_prefiller_cached_tokens)
                            final_body = encode_response_chunk(final_document, False)
                        if final_body is None:
                            raise IncompleteNonStreamResponseError(
                                f"decode backend returned no complete non-streaming response "
                                f"for request {instance_info.request_id}"
                            )
                        yield final_body
                    if not retry:
                        # The decode stream completed normally.
                        await runtime.schedule(
                            "record_outcome", ServerRole.DECODE, instance_info.decoder_key, True, 200
                        )
            except asyncio.CancelledError:
                logger.warning(
                    "Streaming from decoder %s:%s was cancelled; releasing request %s resources",
                    instance_info.decoder_host,
                    instance_info.decoder_port,
                    instance_info.request_id,
                )
                raise
            except IncompleteNonStreamResponseError:
                # Propagate so the caller can answer with a 502 instead of an
                # empty 200 body.
                raise
            except NoAvailableNodeError:
                # Propagate so the caller can answer with a 503.
                raise
            except Exception as exc:
                if exc is not reassignment_error and isinstance(exc, (httpx.RequestError, httpx.HTTPStatusError)):
                    # A failure of the decode stream after its first chunk, or of a recompute
                    # retry. The request can no longer be moved to another decoder.
                    status_code = getattr(getattr(exc, "response", None), "status_code", None) or 0
                    await runtime.schedule(
                        "record_outcome", ServerRole.DECODE, instance_info.decoder_key, False, status_code
                    )
                    await runtime.schedule("record_decode_error", instance_info.decoder_key, "late")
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
                if isinstance(exc, RecomputeError):
                    # HTTP 200 is committed. Replace the intercepted stop with a native terminal error.
                    event: dict[str, Any]
                    if api == "/messages":
                        event = {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
                    elif not response_id:
                        # A Responses stream without an ID cannot identify a failed Response object.
                        event = {
                            "type": "error",
                            "code": "server_error",
                            "message": str(exc),
                            "param": None,
                            "sequence_number": sequence_number,
                        }
                    else:
                        result.pop("stop_reason", None)
                        result.update(
                            id=response_id,
                            status="failed",
                            completed_at=None,
                            incomplete_details=None,
                            error={"code": "server_error", "message": str(exc)},
                        )
                        event = {"type": "response.failed", "sequence_number": sequence_number, "response": result}
                    yield f"event: {event['type']}\n".encode() + encode_response_chunk(event, True)
            finally:
                with CancelScope(shield=True):
                    try:
                        if backend_gen is not None:
                            await backend_gen.aclose()
                    finally:
                        await _finish_instance(runtime, instance_info, release_prefill_kv=not released_kv)
                        request_released = True

        frames = generate_stream()
        if stream_flag:
            await anext(frames)
            return DecodeStreamingResponse(frames, "text/event-stream; charset=utf-8")
        # Non-streaming: assemble the single JSON document and return it with a
        # Content-Length instead of a chunked streaming response.
        async with aclosing(frames):
            full_response = b"".join([chunk async for chunk in frames])
        return Response(content=full_response, media_type="application/json")
    except NoAvailableNodeError as e:
        logger.error("No available node for %s: %s", api, e)
        if not request_released and "instance_info" in locals():
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
            request_released = True
        # The exception message names the backends that were tried, so it stays
        # in the server log; the client gets a static message.
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": "No available backend for the request",
                    "type": "no_available_node",
                }
            },
        )
    except Exception as e:
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print("".join(traceback.format_exception(*exc_info)))
        if not request_released and "instance_info" in locals():
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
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


@app.post("/v1/messages")
@with_cancellation
async def handle_anthropic_messages(request: Request):
    return await handle_completions_impl("/messages", request)


@app.post("/v1/responses")
@with_cancellation
async def handle_openai_responses(request: Request):
    return await handle_completions_impl("/responses", request)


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


@app.get("/metrics")
async def metrics():
    return Response(
        content=get_runtime().scheduler.render_metrics(),
        media_type="text/plain; version=0.0.4",
    )


@app.get("/healthcheck")
async def healthcheck():
    return get_runtime().scheduler.healthcheck()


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
