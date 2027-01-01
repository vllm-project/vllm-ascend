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
#     pip install fastapi httpx 'pydantic>=2' regex uvicorn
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
#   python load_balance_proxy_layerwise_server_example.py \
#     --host 127.0.0.1 --port 9000 --workers 4 \
#     --prefiller-hosts 127.0.0.1 127.0.0.1 \
#     --prefiller-ports 8100 8101 \
#     --decoder-hosts 127.0.0.1 127.0.0.1 \
#     --decoder-ports 8200 8201
#
# This will start the proxy on port 9000, load balancing between two prefiller
# and two decoder servers. D must also reach callback ports 9001 through 9004.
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
# Notes:
# - You can scale the number of prefiller and decoder servers as needed.
# - The proxy selects backends by their estimated load.
# - For production, ensure your backend servers are robust and secure.
#
# For more details, see the code and comments in this file.

import argparse
import asyncio
import copy
import heapq
import ipaddress
import json
import logging
import multiprocessing
import os
import signal
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import ExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from multiprocessing.managers import BaseManager
from typing import TYPE_CHECKING, NamedTuple

import anyio
import httpx
import pydantic
import regex as re
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

logger = logging.getLogger(__name__)

# Wire key consumed by the connector's per-prompt metadata selection.
BATCH_KV_TRANSFER_PARAMS = "batch_kv_transfer_params"
WORKER_START_TIMEOUT = 30
WORKER_STOP_TIMEOUT = 10
WORKER_POLL_INTERVAL = 0.1
MAX_PORT = 65535
PREFILL_KV_WEIGHT = 0.3

_HANDOFF_DRAIN_SECONDS = 300
SSE_FRAME_SEPARATOR = re.compile(rb"\r?\n\r?\n")
# A replay after P or D accepted the POST could reuse an active KV allocation.
_BEFORE_DISPATCH_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class SSEFrame(NamedTuple):
    payload: dict | None
    is_sse: bool
    raw: bytes
    done: bool = False


class SSEFrameParser:
    def __init__(self, *, strict=False) -> None:
        self._buffer = bytearray()
        self._is_sse: bool | None = None
        self._done = False
        self._strict = strict

    @property
    def pending(self) -> bytes:
        return bytes(self._buffer)

    @property
    def done(self) -> bool:
        return self._done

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
        lines = raw.splitlines()
        for line in lines:
            if line.startswith(b"data:"):
                value = line[5:]
                data.append(value[1:] if value.startswith(b" ") else value)
        # A truncated "data:" prefix at EOF is not a keep-alive.
        if not data and all(not line or line.startswith((b":", b"event:", b"id:", b"retry:")) for line in lines):
            return SSEFrame(None, True, raw)
        value = b"\n".join(data).strip()
        if value == b"[DONE]":
            self._done = True
            return SSEFrame(None, True, raw, done=True)
        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        if not isinstance(payload, dict):
            # The serving path must fail at this event, after any preceding
            # frames in the same read. Never silently drop a generated token.
            return SSEFrame({}, True, raw) if self._strict else None
        return SSEFrame(payload, True, raw)


async def iter_response_frames(source: AsyncGenerator[bytes, None]) -> AsyncGenerator[SSEFrame, None]:
    """Yield complete events, and flush non-streaming JSON at clean EOF only."""
    parser = SSEFrameParser(strict=True)
    async with aclosing(source):
        async for chunk in source:
            for frame in parser.feed(chunk):
                yield frame
            if parser.done:
                # A transport reset after the terminal event cannot fail
                # the completed request or append another SSE event.
                return
        final_frame = parser.flush()
        if final_frame is not None:
            yield final_frame


class _ErrorInfo(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", strict=True)
    message: str
    type: str
    param: str | None = None
    code: int = pydantic.Field(ge=400, lt=600)


class _DecodeError(HTTPException):
    """D may already own this POST. Preserve a vLLM ErrorResponse without an SDK retry."""

    def __init__(self, message="Invalid decode response", *, code=502, error=None, error_code=None):
        error_type = "upstream_error" if code == 502 and error_code else "server_error"
        info = error or {"message": message, "type": error_type, "code": error_code or code}
        super().__init__(status_code=error["code"] if error else code, detail=info, headers={"x-should-retry": "false"})


class RecomputeUnsupportedError(_DecodeError):
    """A valid decoder response cannot safely be resumed."""

    def __init__(self, message, *, error_code="recompute_unsupported"):
        super().__init__(message, code=503, error_code=error_code)


def _validate_usage(usage: object) -> None:
    """Validate counters before forwarding usage or computing the next attempt's budget."""
    if usage is None:
        return
    if isinstance(usage, dict):
        for name in ("prompt_tokens", "total_tokens", "completion_tokens"):
            count = usage.get(name, 0)
            if name == "completion_tokens" and count is None:
                continue
            # A boolean is a Python integer, but cannot represent a token count.
            if type(count) is not int or count < 0:
                break
        else:
            return
    raise _DecodeError("Invalid decoder token usage", error_code="decode_backend_invalid_usage")


def _decode_may_have_started(exc: httpx.RequestError | httpx.HTTPStatusError) -> bool:
    """A transport or gateway failure can race D's independent control callback."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.is_server_error and not exc.response.extensions.get("admission_rejected")
    return not isinstance(exc, _BEFORE_DISPATCH_ERRORS)


async def _validated_frames(source, history, count):
    """Validate the current D attempt before a frame can establish a local cache hit."""
    expected_id = f"{history.id_prefix}-{history.attempt_id}"
    field, kind = (("delta" if history.stream else "message"), dict) if history.chat else ("text", str)
    require_usage = (history.data.get("stream_options") or {}).get("include_usage")
    finished: set[int] = set()
    received_usage = False

    def check_end():
        if history.stream and (len(finished) != count or (require_usage and not received_usage)):
            raise _DecodeError("Incomplete decode response")

    async with aclosing(iter_response_frames(source)) as frames:
        async for frame in frames:
            data = frame.payload
            if data is None:
                if frame.done:
                    check_end()
                yield frame
                continue
            if len(data) == 1 and "error" in data:
                try:
                    info = _ErrorInfo.model_validate(data["error"])
                except pydantic.ValidationError as exc:
                    raise _DecodeError() from exc
                raise _DecodeError(error=info.model_dump(exclude_unset=True))
            choices = data.get("choices", [])
            # Some non-streaming backends send a separate metadata or usage frame.
            metadata = not history.stream and not choices and frame.is_sse
            if (
                not data
                or data.get("id", expected_id if metadata else None) != expected_id
                or data.get("error") is not None
                or not isinstance(choices, list)
                or (history.stream and not frame.is_sse)
                or received_usage
            ):
                raise _DecodeError()
            if metadata:
                yield frame
                continue
            if not choices:
                if len(finished) != count or not isinstance(data.get("usage"), dict) or not data["usage"]:
                    raise _DecodeError("Incomplete decode response")
                received_usage = True
            for choice in choices:
                index = choice.get("index") if isinstance(choice, dict) else None
                if type(index) is not int or not 0 <= index < count or index in finished:
                    raise _DecodeError("Invalid decode choice index")
                if not isinstance(choice.get(field), kind):
                    raise _DecodeError()
                reason = choice.get("finish_reason")
                # Only the scheduler's terminal STOP or ABORT can start a new allocation.
                if _requests_recompute(choice, history.stops) and reason not in ("stop", "abort"):
                    raise _DecodeError("Invalid recompute signal")
                if reason is not None:
                    if (
                        not isinstance(reason, str)
                        or not reason
                        or reason == "error"
                        or (reason == "abort" and not _requests_recompute(choice, history.stops))
                    ):
                        raise _DecodeError("Invalid decode finish reason")
                    finished.add(index)
            if not history.stream and (len(choices) != count or len(finished) != count):
                raise _DecodeError("Incomplete decode response")
            yield frame
    check_end()


# Add uvloop for faster event loop if available
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


class ServerRole(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


def server_key(host: str, port: int) -> str:
    if host in ("localhost", "127.0.0.1"):
        host = "0.0.0.0"
    return f"{host}:{int(port)}"


@dataclass
class BackendLoad:
    ordinal: int
    active_tokens: float = 0.0
    active_kv_cache: float = 0.0
    heap_seq: int = 0


class ServerState:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}/v1"
        # Auto-completion for ipv6
        try:
            ip = ipaddress.ip_address(self.host)
            if isinstance(ip, ipaddress.IPv6Address):
                self.url = f"http://[{host}]:{port}/v1"
        except Exception:
            pass
        self.client = httpx.AsyncClient(
            timeout=None,
            base_url=self.url,
            limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
        )


class LayerwiseScheduler:
    """Share backend load, retaining ownership so a dead worker can release it."""

    def __init__(self, prefiller_instances, decoder_instances):
        self._lock = threading.RLock()
        self.prefillers = {server_key(h, p): BackendLoad(i) for i, (h, p) in enumerate(prefiller_instances)}
        self.decoders = {server_key(h, p): BackendLoad(i) for i, (h, p) in enumerate(decoder_instances)}
        self._servers = {ServerRole.PREFILL: self.prefillers, ServerRole.DECODE: self.decoders}
        self._heaps: dict[ServerRole, list[tuple[float, int, int, str]]] = {role: [] for role in ServerRole}
        for role, servers in self._servers.items():
            for key in servers:
                self._push_heap(role, key)
        self.worker_loads = {}

    def register_worker(self):
        """Give each process incarnation an identity independent of its port slot."""
        with self._lock:
            worker_token = uuid.uuid4().hex
            self.worker_loads[worker_token] = {}
            return worker_token

    def _heap_entry(self, role, key):
        server = self._servers[role][key]
        priority = server.active_tokens
        if role is ServerRole.PREFILL:
            priority += server.active_kv_cache * PREFILL_KV_WEIGHT
        return priority, server.ordinal, server.heap_seq, key

    def _push_heap(self, role, key):
        servers = self._servers[role]
        servers[key].heap_seq += 1
        heapq.heappush(self._heaps[role], self._heap_entry(role, key))
        # Discard stale entries periodically so completed requests do not grow the heap.
        if len(self._heaps[role]) > 2 * len(servers):
            self._heaps[role] = [self._heap_entry(role, key) for key in servers]
            heapq.heapify(self._heaps[role])

    def _release_load(self, role, key, load, *, active_tokens=False, kv_cache=False):
        server = self._servers[role][key]
        if active_tokens:
            server.active_tokens = max(0.0, server.active_tokens - load)
        if kv_cache:
            server.active_kv_cache = max(0.0, server.active_kv_cache - load)
        self._push_heap(role, key)

    def reserve(self, worker_token, role, load):
        role = ServerRole(role)
        with self._lock:
            worker_loads = self.worker_loads.get(worker_token)
            if worker_loads is None:
                raise RuntimeError("Worker incarnation is no longer active")
            heap = self._heaps[role]
            while heap:
                _, _, seq, key = heapq.heappop(heap)
                server = self._servers[role][key]
                if seq == server.heap_seq:
                    break
            else:
                raise RuntimeError(f"No available {role.value} servers")
            server.active_tokens += load
            if role is ServerRole.PREFILL:
                server.active_kv_cache += load
            self._push_heap(role, key)
            loads = worker_loads.setdefault((role, key), [0.0, 0.0])
            loads[0] += load
            if role is ServerRole.PREFILL:
                loads[1] += load
            return key

    def release(self, worker_token, role, key, load, kv_cache=False):
        role = ServerRole(role)
        with self._lock:
            worker_loads = self.worker_loads.get(worker_token)
            if worker_loads is None:
                return  # Cleanup already released this incarnation's reservations.
            loads = worker_loads[role, key]
            loads[int(kv_cache)] -= load
            self._release_load(role, key, load, active_tokens=not kv_cache, kv_cache=kv_cache)

    def release_worker(self, worker_token):
        with self._lock:
            # Removing the identity under the same lock fences already-received
            # Manager RPCs that execute after cleanup, even after process.join().
            for (role, key), (tokens, kv_cache) in self.worker_loads.pop(worker_token, {}).items():
                self._release_load(role, key, tokens, active_tokens=True)
                self._release_load(role, key, kv_cache, kv_cache=True)


class LayerwiseManager(BaseManager):
    """Own the scheduler without moving HTTP clients or asyncio state across processes."""

    if TYPE_CHECKING:
        # BaseManager.register creates this factory at runtime.
        def Scheduler(self, prefiller_instances, decoder_instances) -> LayerwiseScheduler: ...


LayerwiseManager.register("Scheduler", LayerwiseScheduler)


class ProxyState:
    def __init__(self, prefiller_instances, decoder_instances, scheduler=None, worker_token=None):
        self.prefillers: list[ServerState] = [ServerState(h, p) for h, p in prefiller_instances]
        self.decoders: list[ServerState] = [ServerState(h, p) for h, p in decoder_instances]
        self.scheduler = (
            scheduler if scheduler is not None else LayerwiseScheduler(prefiller_instances, decoder_instances)
        )
        self.worker_token = worker_token if worker_token is not None else self.scheduler.register_worker()
        self.prefiller_indices = {server_key(h, p): i for i, (h, p) in enumerate(prefiller_instances)}
        self.decoder_indices = {server_key(h, p): i for i, (h, p) in enumerate(decoder_instances)}
        self.req_to_prefiller = {}
        self.req_id_lock = asyncio.Lock()
        # Removed selection locks - no longer needed for synchronous methods

        self.req_data_dict = {}
        self.metaserver_expected_ids = {}
        self.metaserver_params = {}
        self.metaserver_ready_events = {}
        self.metaserver_dispatch_tasks = {}
        self._batch_expiry: dict[str, asyncio.TimerHandle] = {}
        self.metaserver_lock = asyncio.Lock()

    async def next_req_id(self):
        async with self.req_id_lock:
            return str(uuid.uuid4())

    def register_request_batch(self, parent_request_id, request_ids, req_data, request_length, api):
        prompt = req_data.get("prompt")
        if isinstance(prompt, list) and all(isinstance(token, int) for token in prompt):
            # Integers are immutable. Seed deepcopy's memo so nested request
            # options keep their isolation without walking the token list.
            snapshot = copy.deepcopy(req_data, {id(prompt): prompt.copy()})
        else:
            snapshot = copy.deepcopy(req_data)
        request_record = (snapshot, request_length, api, parent_request_id)
        for request_id in request_ids:
            self.req_data_dict[request_id] = request_record
        self.metaserver_expected_ids[parent_request_id] = tuple(request_ids)
        self.metaserver_params[parent_request_id] = {}
        event = _BatchHandoffs(len(request_ids))
        self.metaserver_ready_events[parent_request_id] = event
        return event

    async def cleanup_request_batch(self, parent_request_id, *, allow_late_callbacks=False):
        async with self.metaserver_lock:
            # The HTTP reply can end after D allocated KV, while callbacks
            # are still queued on D's independent control connection.
            routed = self.metaserver_ready_events.get(parent_request_id)
            if allow_late_callbacks and routed and not routed.is_set() and routed.allow_late_callbacks:
                self._batch_expiry[parent_request_id] = asyncio.get_running_loop().call_later(
                    routed.remaining_time(), self._forget_batch, parent_request_id
                )
                return
            self._forget_batch(parent_request_id)

    def _forget_batch(self, parent_request_id):
        # All routing mutations run synchronously on the proxy event loop.
        if expiry := self._batch_expiry.pop(parent_request_id, None):
            expiry.cancel()
        for request_id in self.metaserver_expected_ids.pop(parent_request_id, ()):
            self.req_data_dict.pop(request_id, None)
            self.metaserver_dispatch_tasks.pop(request_id, None)
            self.req_to_prefiller.pop(request_id, None)
        self.metaserver_params.pop(parent_request_id, None)
        if event := self.metaserver_ready_events.pop(parent_request_id, None):
            event.set()
        self.metaserver_dispatch_tasks.pop(parent_request_id, None)
        self.req_to_prefiller.pop(parent_request_id, None)

    def select_prefiller(self, token_count):
        key = self.scheduler.reserve(self.worker_token, ServerRole.PREFILL, token_count)
        return self.prefiller_indices[key]

    def release_prefiller(self, idx, token_count):
        server = self.prefillers[idx]
        self.scheduler.release(self.worker_token, ServerRole.PREFILL, server_key(server.host, server.port), token_count)

    def release_prefiller_kv(self, idx, token_count):
        server = self.prefillers[idx]
        self.scheduler.release(
            self.worker_token, ServerRole.PREFILL, server_key(server.host, server.port), token_count, kv_cache=True
        )

    def select_decoder(self, token_count) -> int:
        key = self.scheduler.reserve(self.worker_token, ServerRole.DECODE, token_count)
        return self.decoder_indices[key]

    def release_decoder(self, idx, token_count):
        server = self.decoders[idx]
        self.scheduler.release(self.worker_token, ServerRole.DECODE, server_key(server.host, server.port), token_count)

    # Omni_infer's calculate_input_scores function
    def calculate_prefill_scores(self, request_length: int) -> float:
        length_score = request_length / 4.0
        input_score = length_score * 0.0345 + 120.0745
        return input_score

    def calculate_decode_scores(self, request_length: int) -> float:
        return request_length


proxy_state = None


def _validate_host(host: str, arg_name: str, index: int) -> None:
    """Validate that a host argument is a well-formed IP address or hostname.

    Catches shell-escaping typos where a missing space before a line-continuation
    backslash concatenates adjacent values (e.g. ``192.0.0.3\\n192.0.0.3``).
    """
    # A valid IP (IPv4/IPv6) is accepted as-is.
    try:
        ipaddress.ip_address(host)
        return
    except ValueError:
        pass
    # A non-IP value whose labels are all digits is almost always a shell-escaping
    # typo that concatenated two hosts (e.g. "192.0.0.3192.0.0.3"); anything else
    # is treated as a hostname.
    if host and not all(label.isdigit() for label in host.split(".")):
        return
    hint = (
        "looks like a concatenated IP address; check for missing whitespace before line-continuation backslashes"
        if host
        else "must be a valid IP or hostname"
    )
    raise ValueError(f"Invalid host {host!r} in {arg_name}[{index}]: {hint}")


def _validate_hosts(hosts: list, arg_name: str) -> None:
    """Validate every host in *hosts*, raising ValueError on the first
    malformed entry."""
    for i, host in enumerate(hosts):
        _validate_host(host, arg_name, i)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of proxy worker processes (default: 4).",
    )
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8001])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8002])
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests")
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not 0 < args.port <= MAX_PORT:
        parser.error("--port must be between 1 and 65535")
    if args.workers > 1 and args.port + args.workers > MAX_PORT:
        parser.error("Multi-worker mode requires --port + --workers <= 65535")
    # Wildcard address is not allowed for layerwise connector
    if args.host in ["0.0.0.0", "::", "0:0:0:0:0:0:0:0"]:
        raise ValueError(
            f"Decoder hosts will access Proxy host:port/metaserver, to avoid configuration errors, "
            f"the Wildcard Address {args.host} is not allowed for proxy"
        )
    # Validate host arguments so that shell-escaping typos
    # (e.g. "192.0.0.3\\n192.0.0.3") are caught early with a clear
    # message rather than producing a confusing runtime failure.
    _validate_hosts(args.prefiller_hosts, "--prefiller-hosts")
    _validate_hosts(args.decoder_hosts, "--decoder-hosts")
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proxy_state
    proxy_state = ProxyState(
        global_args.prefiller_instances,
        global_args.decoder_instances,
        getattr(app.state, "scheduler", None),
        getattr(app.state, "worker_token", None),
    )
    print(f"Initialized {len(proxy_state.prefillers)} prefill clients and {len(proxy_state.decoders)} decode clients.")
    try:
        yield
    finally:
        tasks = list(proxy_state.metaserver_dispatch_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for server in proxy_state.prefillers + proxy_state.decoders:
            await server.client.aclose()
        proxy_state.scheduler.release_worker(proxy_state.worker_token)


app = FastAPI(lifespan=lifespan)


# AsyncLLM.check_admission in vLLM 0.34 emits these 503s before submitting
# work. Keep this standalone proxy independent of the vLLM Python package.
_ADMISSION_REJECTIONS = tuple(
    message + " Please try again later or on a different instance."
    for message in (
        "The engine has faulted and cannot accept new requests.",
        "The engine is currently busy and cannot accept new requests.",
        "The engine has reached its prefill token backlog limit.",
    )
)


async def _admission_rejected(response: httpx.Response) -> bool:
    """Read the explicit vLLM rejection while the upstream stream is open."""
    try:
        # The ordinary proxy streams with no read timeout. A stalled error
        # body must not hold the callback or turn a 503 into a retry.
        with anyio.fail_after(1):
            await response.aread()
        error = response.json()["error"]
        return (
            error["type"] == "Service Unavailable"
            and error["code"] == 503
            and error["message"] in _ADMISSION_REJECTIONS
        )
    except (httpx.RequestError, KeyError, TypeError, ValueError, TimeoutError):
        return False


@asynccontextmanager
async def _post_with_connect_retry(client, endpoint, req_data, request_id, max_retries, base_delay, disconnected=None):
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    max_retries = max(1, max_retries)
    for attempt in range(1, max_retries + 1):
        if disconnected is not None and disconnected.is_set():
            raise HTTPException(status_code=499, detail="Client disconnected")
        response_started = False
        try:
            async with client.stream(
                "POST", endpoint, json=req_data, headers=headers, follow_redirects=False
            ) as response:
                response_started = True
                rejected = response.status_code == 503 and await _admission_rejected(response)
                if rejected:
                    response.extensions["admission_rejected"] = True
                params = req_data.get("kv_transfer_params")
                if (
                    not rejected
                    or attempt == max_retries
                    or not isinstance(params, dict)
                    or not params.get("do_remote_decode")
                    or not params.get("remote_engine_id")
                    or BATCH_KV_TRANSFER_PARAMS in params
                ):
                    response.raise_for_status()
                    yield response
                    return
                logger.warning("Prefill rejected before admission (request_id=%s, attempt=%d)", request_id, attempt)
        except _BEFORE_DISPATCH_ERRORS as exc:
            if response_started or attempt == max_retries:
                raise
            logger.warning("Attempt %s could not connect to %s (request_id=%s): %s", attempt, endpoint, request_id, exc)
        delay = base_delay * (2 ** (attempt - 1))
        if disconnected is None:
            await asyncio.sleep(delay)
        else:
            # The upstream has not admitted this request. There is no
            # allocated KV to drain if the client leaves during backoff.
            with anyio.move_on_after(delay):
                await disconnected.wait()


def _validate_prefill_response(body: bytes, endpoint: str, request_id: str, req_data: dict) -> None:
    # A 2xx alone cannot confirm prefill. P echoes the ID of its own POST,
    # which can be a single child of D's batch. Only engine IDs add a prompt index.
    result = json.loads(body)
    chat = endpoint == "/chat/completions"
    expected = ("chatcmpl-" if chat else "cmpl-") + request_id
    if not isinstance(result, dict) or result.get("id") != expected or result.get("error") is not None:
        raise ValueError("Invalid prefill response")
    choices = result.get("choices")
    count = len(get_api_request_ids(endpoint, request_id, req_data))
    if not isinstance(choices, list) or len(choices) != count:
        raise ValueError("Incomplete prefill response")
    field, kind = ("message", dict) if chat else ("text", str)
    remaining = set(range(count))
    for choice in choices:
        index = choice.get("index") if isinstance(choice, dict) else None
        if type(index) is not int or index not in remaining:
            raise ValueError("Invalid prefill choice index")
        remaining.remove(index)
        reason = choice.get("finish_reason")
        if not isinstance(choice.get(field), kind) or not isinstance(reason, str) or reason in ("", "error", "abort"):
            raise ValueError("Invalid prefill choice")


async def send_request_to_service(
    client: httpx.AsyncClient,
    prefiller_id: int,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    logger.debug("Prefill request_id=%s prefiller=%d", request_id, prefiller_id)
    req_data = req_data.copy()
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    req_data["min_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    async with _post_with_connect_retry(client, endpoint, req_data, request_id, max_retries, base_delay) as response:
        _validate_prefill_response(await response.aread(), endpoint, request_id, req_data)


async def stream_service_response_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
    disconnected: asyncio.Event | None = None,
):
    async with _post_with_connect_retry(
        client, endpoint, req_data, request_id, max_retries, base_delay, disconnected
    ) as response:
        try:
            async for chunk in response.aiter_bytes():
                yield chunk
        except httpx.RequestError as exc:
            # Even before the first byte, a 2xx means D accepted the request.
            code = 504 if isinstance(exc, httpx.TimeoutException) else 502
            raise _DecodeError("Decoder response interrupted", code=code) from exc


def get_api_request_id(api, req_id, prompt_idx=0):
    if api == "/completions":
        return f"cmpl-{req_id}-{prompt_idx}"
    elif api == "/chat/completions":
        return "chatcmpl-" + req_id


def get_api_request_ids(api, req_id, req_data):
    if api != "/completions":
        return [get_api_request_id(api, req_id)]

    prompt = req_data.get("prompt")
    # A list[int] is one tokenized prompt. A list[str] or list[list[int]] is
    # expanded by vLLM into one child request per entry.
    is_token_ids = isinstance(prompt, list) and all(isinstance(token, int) for token in prompt)
    prompt_count = len(prompt) if isinstance(prompt, list) and prompt and not is_token_ids else 1
    return [get_api_request_id(api, req_id, prompt_idx) for prompt_idx in range(prompt_count)]


class CompletionStreamingResponse(StreamingResponse):
    """Check the first complete decoder frame before announcing success."""

    def __init__(self, *args, disconnected: asyncio.Event, **kwargs):
        super().__init__(*args, **kwargs)
        self._disconnected = disconnected

    async def listen_for_disconnect(self, receive):
        await super().listen_for_disconnect(receive)
        self._disconnected.set()

    async def stream_response(self, send):
        # Starlette can schedule the disconnect listener before this task.
        # Do not initiate a shielded handoff for a client that has left.
        if self._disconnected.is_set():
            return
        try:
            chunk = await anext(self.body_iterator, None)
            if not chunk:
                raise HTTPException(status_code=502, detail="Decoder returned no complete response")
        except HTTPException as exc:
            error = JSONResponse(self._error_body(exc), status_code=exc.status_code, headers=exc.headers)
            await send({"type": "http.response.start", "status": error.status_code, "headers": error.raw_headers})
            await send({"type": "http.response.body", "body": error.body})
            return

        await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
        final = b""
        while chunk is not None:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
            try:
                chunk = await anext(self.body_iterator, None)
            except HTTPException as exc:
                if self.media_type != "text/event-stream":
                    raise
                # An earlier token committed HTTP 200. Report the error in-band.
                final = encode_response(self._error_body(exc), True)
                break
        await send({"type": "http.response.body", "body": final, "more_body": False})

    @staticmethod
    def _error_body(exc):
        if isinstance(exc, _DecodeError):
            return {"error": exc.detail}
        return {"error": {"message": exc.detail, "code": exc.status_code, "type": "server_error"}}

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


class _BatchHandoffs(asyncio.Event):
    """Each child needs either a P dispatch or a local D cache hit."""

    def __init__(self, batch_size: int):
        super().__init__()
        # A sibling can fail after D has already allocated other children.
        self.allow_late_callbacks = batch_size > 1
        self._pending = set(range(batch_size))
        self._deadline: float | None = None

    def observe(self, index: int):
        self._pending.discard(index)
        if not self._pending:
            self.set()

    def remaining_time(self) -> float:
        # Disconnect draining and late callbacks share one timeout.
        now = asyncio.get_running_loop().time()
        if self._deadline is None:
            self._deadline = now + _HANDOFF_DRAIN_SECONDS
        return max(0, self._deadline - now)


async def _handoff_frames(source, routed: _BatchHandoffs | None, disconnected: asyncio.Event):
    """Let D finish routing allocated blocks when a client disconnects."""
    async with aclosing(source) as frames:

        async def next_frame():
            assert routed is not None
            try:
                frame = await anext(frames, None)
            except _BEFORE_DISPATCH_ERRORS:
                routed.set()
                raise
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if _decode_may_have_started(exc):
                    routed.allow_late_callbacks = True
                raise
            except HTTPException as exc:
                if isinstance(exc, _DecodeError):
                    routed.allow_late_callbacks = True
                elif exc.status_code == 499:
                    routed.set()
                raise
            if frame is None:
                # EOF without a choice (including an empty or truncated 200)
                # cannot establish that D served this prompt from cache.
                routed.allow_late_callbacks = True
            elif frame.payload is not None:
                # A cached prompt may start decoding without ever calling P.
                for choice in frame.payload.get("choices", []):
                    routed.observe(choice.get("index", 0))
            return frame

        pending = None
        try:
            while routed is not None and not routed.is_set():
                pending = asyncio.create_task(next_frame())
                frame = await asyncio.shield(pending)
                pending = None
                if frame is None:
                    return
                yield frame
        except (asyncio.CancelledError, GeneratorExit) as exc:
            # Closing one iterator on explicit recompute keeps the client
            # connected for its next allocation.
            if isinstance(exc, asyncio.CancelledError):
                disconnected.set()
            with anyio.CancelScope(shield=True):
                await _drain_handoffs(next_frame, routed, pending)
            raise
        async for frame in frames:
            yield frame


async def _drain_handoffs(next_frame, routed, pending):
    # A batch may have both local hits and callbacks still in flight. Keep
    # reading D until the last dispatch or EOF without buffering output.
    async def drain():
        if pending is not None and await pending is None:
            return
        while not routed.is_set():
            if await next_frame() is None:
                return

    tasks = [asyncio.create_task(routed.wait()), asyncio.create_task(drain())]
    try:
        done, _ = await asyncio.wait(tasks, timeout=routed.remaining_time(), return_when=asyncio.FIRST_COMPLETED)
        if not done:
            routed.set()
    finally:
        if pending is not None:
            tasks.append(pending)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _collect_while_connected(request: Request, chunks, disconnected: asyncio.Event) -> bytes:
    """A buffered response needs its own disconnect listener until D finishes."""

    async def collect():
        return b"".join([chunk async for chunk in chunks])

    async def listen():
        while (await request.receive())["type"] != "http.disconnect":
            pass
        disconnected.set()
        # Cancel the response task now. _handoff_frames drains any outstanding allocation.
        forwarding.cancel()

    forwarding = asyncio.create_task(collect())
    listener = asyncio.create_task(listen())
    try:
        return await forwarding
    except asyncio.CancelledError:
        if not disconnected.is_set():
            raise
        raise HTTPException(status_code=499, detail="Client disconnected") from None
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)


def encode_response(payload: dict, is_sse: bool) -> bytes:
    data = json.dumps(payload, ensure_ascii=False).encode()
    return b"data: " + data + b"\n\n" if is_sse else data


def _stop_strings(data: dict) -> list[str]:
    stops = data.get("stop") or []
    return [stops] if isinstance(stops, str) else stops


def _requests_recompute(choice, stops):
    # The scheduler uses ABORT for preemption when "recomputed" is also
    # a user stop string. An ordinary match must reach the client intact.
    return choice.get("stop_reason") == "recomputed" and (
        choice.get("finish_reason") == "abort" or "recomputed" not in stops
    )


def _continue_text_request(req_data, messages, origin_prompt, generated_text):
    if messages is not None and req_data.get("include_reasoning") is False:
        raise HTTPException(status_code=502, detail="Cannot resume a response with hidden reasoning")
    # A decoder attempt owns its own token spans and rendered prompt.
    # Returning metadata from just the final attempt mislabels the response.
    if any(req_data.get(key) for key in ("return_weight_versions", "return_token_offsets", "return_prompt_text")):
        raise HTTPException(status_code=502, detail="Cannot recompute a response with attempt-specific metadata")
    # A non-streaming replay can join text, but token details from the last
    # attempt alone would describe only its suffix. logprobs=0 is enabled
    # for completions, whereas logprobs=False disables it for chat.
    logprobs = req_data.get("logprobs")
    if not req_data.get("stream") and (
        (logprobs is not None and logprobs is not False)
        or req_data.get("prompt_logprobs") is not None
        or req_data.get("return_token_ids")
    ):
        raise HTTPException(status_code=502, detail="Cannot recompute a response with per-token details")
    if not generated_text:
        return
    # These processors inspect the generated history, which becomes prompt
    # text on a new allocation and would reset their counters and context.
    if req_data.get("thinking_token_budget") not in (None, -1, 0) or any(
        req_data.get(key) for key in ("repetition_detection", "bad_words")
    ):
        raise HTTPException(status_code=502, detail="Cannot resume output-dependent sampling from partial text")
    # D truncated the original tokens, which the proxy cannot reconstruct.
    # Reapplying the same limit can discard the entire generated suffix.
    if req_data.get("truncate_prompt_tokens") is not None:
        raise HTTPException(status_code=502, detail="Cannot continue a truncated prompt from partial text")
    if req_data.get("structured_outputs") or (req_data.get("response_format") or {}).get("type", "text") != "text":
        raise HTTPException(status_code=502, detail="Cannot resume a structured response from partial text")
    if messages is None:
        req_data["prompt"] = origin_prompt + generated_text
    else:
        # Rebuild from the original conversation on every attempt. vLLM
        # requires the two chat-template flags to be mutually exclusive.
        req_data["messages"] = [*messages, {"role": "assistant", "content": generated_text}]
        req_data["continue_final_message"] = True
        req_data["add_generation_prompt"] = False


class _CompletionHistory:
    """One client completion can span several explicitly requested D allocations."""

    def __init__(self, data: dict, chat: bool, request_id: str):
        self.data = data
        self.chat = chat
        self.stream = bool(data.get("stream"))
        self.request_id = request_id
        self.id_prefix = "chatcmpl" if chat else "cmpl"
        self.messages = data.get("messages") if chat else None
        self.prompt = data.get("prompt")
        self.text_prompt = chat or (data.get("prompt_embeds") is None and isinstance(self.prompt, str))
        self.stops = _stop_strings(data)
        self.can_resume = not data.get("echo") and not (
            chat and (data.get("continue_final_message") or not data.get("add_generation_prompt", True))
        )
        self.limit_key = (
            "max_completion_tokens" if chat and data.get("max_completion_tokens") is not None else "max_tokens"
        )
        self.min_tokens = data.get("min_tokens")
        self.prior_tokens = 0
        self.next_offset = 0
        self.expected_prompt_ids = None
        self.created = None
        self.role = None
        self.prompt_tokens: int | None = None
        self.prompt_details = None

    def begin_attempt(self, attempt_id: str, kv_params: dict) -> dict:
        self.attempt_id = attempt_id
        self.resumed = attempt_id != self.request_id
        self.offset_base = self.next_offset
        # Request IDs only from D for stream delta counts and continuation checks.
        self.private_ids = (
            self.text_prompt
            and (self.stream or self.expected_prompt_ids is not None)
            and not self.data.get("return_token_ids")
            and not self.data.get("echo")
        )
        payload = {**self.data, "kv_transfer_params": kv_params}
        if self.private_ids:
            payload["return_token_ids"] = True
        return payload

    def _update_metadata(self, payload: dict, choice: dict) -> None:
        usage = payload.get("usage") or {}
        prompt_ids = (payload if self.chat else choice).get("prompt_token_ids")
        if self.expected_prompt_ids is not None and choice:
            # Retokenization can merge tokens or drop an incomplete UTF-8 sequence.
            if prompt_ids != self.expected_prompt_ids:
                raise HTTPException(status_code=502, detail="Decoder continuation changed token IDs")
            self.expected_prompt_ids = None

        message = choice.get("message") or {}
        if not self.resumed:
            if self.created is None:
                self.created = payload.get("created")
            if self.prompt_tokens is None:
                self.prompt_tokens = len(prompt_ids or ()) or usage.get("prompt_tokens")
            if usage.get("prompt_tokens_details") is not None:
                self.prompt_details = usage["prompt_tokens_details"]
            if message:
                self.role = message.get("role")
        else:
            # A continuation measures the suffix and counts previous output as prompt.
            payload.pop("metrics", None)
            if self.created is not None and "created" in payload:
                payload["created"] = self.created
            if self.role is not None and message:
                message["role"] = self.role
            if payload.get("id") == f"{self.id_prefix}-{self.attempt_id}":
                payload["id"] = f"{self.id_prefix}-{self.request_id}"
            usage.pop("prompt_tokens_details", None)
            if self.prompt_details is not None and usage:
                usage["prompt_tokens_details"] = self.prompt_details

        if self.resumed and usage.get("completion_tokens") is not None:
            # Continuous streaming usage is cumulative within one attempt.
            usage["completion_tokens"] += self.prior_tokens
            if self.prompt_tokens is not None:
                usage["prompt_tokens"] = self.prompt_tokens
                usage["total_tokens"] = self.prompt_tokens + usage["completion_tokens"]

    def client_frame(self, frame: SSEFrame, choice: dict) -> bytes:
        """Translate D metadata and hide internal IDs before sending a frame."""
        payload = frame.payload
        assert payload is not None
        self._update_metadata(payload, choice)
        logprobs = choice.get("logprobs") or {}
        if self.stream and self.text_prompt and not self.chat and logprobs.get("tokens"):
            # Each D starts at zero. vLLM measures the reported token strings,
            # which can differ in width from the actual text.
            if self.offset_base:
                logprobs["text_offset"] = [self.offset_base + i for i in logprobs["text_offset"]]
            self.next_offset = logprobs["text_offset"][-1] + len(logprobs["tokens"][-1])

        strip_ids = self.private_ids and (
            "prompt_token_ids" in payload or "prompt_token_ids" in choice or "token_ids" in choice
        )
        if strip_ids or (self.stream and self.resumed):
            payload.pop("prompt_token_ids", None)
            choice.pop("prompt_token_ids", None)
        if strip_ids:
            choice.pop("token_ids", None)
        return encode_response(payload, frame.is_sse) if self.resumed or strip_ids else frame.raw

    def record_output(self, choice: dict, usage: dict, token_ids: list[int] | None) -> tuple[str | None, int]:
        delta = choice.get("delta") or {}
        message = choice.get("message") or {}
        content = delta.get("content") or message.get("content") or choice.get("text") or ""
        if self.resumed and delta.get("role") and not content and not choice.get("finish_reason"):
            return None, 0  # The client already received the assistant role.

        # Hidden tokens and partial character sequences cannot be reconstructed from visible text.
        if not content and (token_ids or (not self.stream and usage.get("completion_tokens"))):
            self.can_resume = False
        if any((delta or message).get(key) for key in ("tool_calls", "reasoning", "function_call")):
            self.can_resume = False
        if self.stream and usage.get("completion_tokens") is None:
            if token_ids is None and content and (self.data.get("stream_interval") or 1) > 1:
                self.can_resume = False
            return content, len(token_ids) if token_ids is not None else int(bool(content))
        return content, 0

    def resume(self, payload: dict, generated_text: str, completion_tokens: int, retry_count: int) -> None:
        if retry_count > max(1, global_args.max_retries):
            raise RecomputeUnsupportedError("Decoder recomputation limit reached")
        if self.stops:
            raise RecomputeUnsupportedError(
                "Cannot resume stop-string matching across attempts", error_code="stop_recompute_unsupported"
            )
        if self.data.get("frequency_penalty") or self.data.get("presence_penalty"):
            raise RecomputeUnsupportedError("Cannot resume generation with nonzero frequency or presence penalty")
        if not self.stream and (payload.get("usage") or {}).get("completion_tokens") is None:
            raise RecomputeUnsupportedError("Cannot recompute without usage.completion_tokens")
        if not self.can_resume:
            raise HTTPException(status_code=502, detail="Cannot safely continue this response as text")

        # D may clamp a missing or larger client cap. Both remaining limits
        # refer to the current attempt, not the original prompt.
        params = payload.pop("kv_transfer_params", None) or {}
        self.expected_prompt_ids = params.get("recompute_prompt_token_ids")
        client_limit = self.data.get(self.limit_key)
        if not self.chat and client_limit is None:
            client_limit = 16  # CompletionRequest.normalize_null_max_tokens
        limits = [n for n in (client_limit, params.get("recompute_max_tokens")) if n is not None]
        if limits:
            remaining = min(limits) - (completion_tokens - self.prior_tokens)
            if remaining <= 0:
                raise RecomputeUnsupportedError("No generation budget left for recomputation")
            self.data[self.limit_key] = remaining
        if self.min_tokens is not None:
            self.data["min_tokens"] = max(0, self.min_tokens - completion_tokens)
        self.prior_tokens = completion_tokens
        _continue_text_request(self.data, self.messages, self.prompt, generated_text)
        logger.info(
            "[PD-RECOMPUTE] request goes back to P: request_id=%s, prefiller=%s, "
            "retry_count=%d, generated_chars=%d, completion_tokens=%d, max_tokens=%s->%s",
            self.attempt_id,
            proxy_state.req_to_prefiller.get(self.attempt_id, "-"),
            retry_count,
            len(generated_text),
            completion_tokens,
            client_limit,
            self.data.get(self.limit_key),
        )


class _StreamOptions(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="allow")
    include_usage: bool | None = False


class _RoutingFields(pydantic.BaseModel):
    """Normalize the vLLM 0.34 fields used for routing and token accounting."""

    n: int | None = 1
    use_beam_search: bool = False
    stream: bool | None = False
    stream_options: _StreamOptions | None = None
    stream_interval: pydantic.PositiveInt | None = None
    min_tokens: int = 0
    max_tokens: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    return_token_ids: bool | None = None
    return_weight_versions: bool = False
    return_token_offsets: bool | None = None
    echo: bool | None = False


class _ChatRoutingFields(_RoutingFields):
    max_completion_tokens: int | None = None
    logprobs: bool | None = False
    include_reasoning: bool = True
    return_prompt_text: bool | None = None
    continue_final_message: bool = False
    add_generation_prompt: bool = True


class _CompletionRoutingFields(_RoutingFields):
    # Preserve CompletionRequest.prompt union order so P and D agree on child IDs.
    prompt: list[pydantic.NonNegativeInt] | list[list[pydantic.NonNegativeInt]] | str | list[str] | None = None
    # Unlike chat, even zero enables per-token details on completions.
    logprobs: int | None = None


async def _read_completion_request(api: str, request: Request) -> dict:
    try:
        req_data = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
    if not isinstance(req_data, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    try:
        fields = _CompletionRoutingFields if api == "/completions" else _ChatRoutingFields
        normalized = fields.model_validate(req_data)
    except pydantic.ValidationError as exc:
        raise HTTPException(status_code=400, detail="Invalid prompt or generation options") from exc
    # Leave model-specific arguments and omitted defaults to the backend.
    req_data = {**req_data, **normalized.model_dump(exclude_unset=True)}
    # vLLM expands parallel samples and beams into different callback IDs.
    if req_data.get("n") not in (None, 1) or req_data.get("use_beam_search"):
        raise HTTPException(status_code=400, detail="Separate P and D require n=1 and no beam search")
    embeds = req_data.get("prompt_embeds")
    if api == "/completions" and (
        (isinstance(embeds, list) and len(embeds) > 1) or (embeds is not None and req_data.get("prompt") is not None)
    ):
        raise HTTPException(status_code=400, detail="Send one embedded prompt per request")
    chat_flag = api.endswith("/chat/completions")
    messages = req_data.get("messages") if chat_flag else None
    if chat_flag and (not isinstance(messages, list) or not messages or not isinstance(messages[0], dict)):
        raise HTTPException(status_code=400, detail="Expected a non-empty list of chat messages")
    origin_prompt = req_data.get("prompt")
    if not chat_flag and isinstance(origin_prompt, list) and (not origin_prompt or [] in origin_prompt):
        raise HTTPException(status_code=400, detail="Token prompts cannot be empty")
    return req_data


async def _handle_completions(api: str, request: Request):
    disconnected = asyncio.Event()
    req_data = await _read_completion_request(api, request)
    stream_flag = bool(req_data.get("stream", False))
    chat_flag = api.endswith("/chat/completions")
    try:
        kv_params = {
            "allow_recompute": True,
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "metaserver": metaserver_url(global_args),
        }

        request_length = len(await request.body())
        request_id = await proxy_state.next_req_id()

        async def generate_stream():
            attempt_id = request_id
            history = _CompletionHistory(req_data, chat_flag, request_id)
            decoder_score = proxy_state.calculate_decode_scores(request_length)
            decoder_idx = proxy_state.select_decoder(decoder_score)
            decoder = proxy_state.decoders[decoder_idx]
            generated_token = ""
            retry_count = 0
            retry = True
            completion_tokens = 0
            try:
                while retry:
                    if retry_count:
                        # An explicit recompute continues a new prompt with a fresh D allocation.
                        await proxy_state.cleanup_request_batch(attempt_id)
                        attempt_id = await proxy_state.next_req_id()
                    decoder_data = history.begin_attempt(attempt_id, kv_params)
                    ids = get_api_request_ids(api, attempt_id, req_data)
                    routed = proxy_state.register_request_batch(attempt_id, ids, req_data, request_length, api)
                    retry = False
                    # Merge non-streaming metadata only within this attempt.
                    final_document = {}
                    gen = stream_service_response_with_retry(
                        decoder.client,
                        api,
                        decoder_data,
                        request_id=attempt_id,
                        max_retries=global_args.max_retries,
                        base_delay=global_args.retry_delay,
                        disconnected=disconnected,
                    )
                    validated = _validated_frames(gen, history, len(ids))
                    async with aclosing(_handoff_frames(validated, routed, disconnected)) as frames:
                        async for frame in frames:
                            if frame.payload is None:
                                if stream_flag:
                                    yield frame.raw
                                continue
                            chunk_json = frame.payload
                            _validate_usage(chunk_json.get("usage"))
                            choices = chunk_json.get("choices", [])
                            choice = choices[0] if choices else {}
                            token_ids = choice.get("token_ids")
                            chunk = history.client_frame(frame, choice)
                            usage = chunk_json.get("usage") or {}
                            if usage.get("completion_tokens") is not None:
                                completion_tokens = usage["completion_tokens"]
                            if not history.text_prompt:
                                # Replaying a whole batch can repeat completed siblings. A
                                # token-ID prompt also cannot be extended with decoded text.
                                if any(_requests_recompute(item, history.stops) for item in choices):
                                    raise RecomputeUnsupportedError("Decoder recomputation requires one text prompt")
                            if not choices:
                                if stream_flag:
                                    yield chunk
                                else:
                                    # A trailing usage event may carry an empty choices list.
                                    final_document.update({k: v for k, v in chunk_json.items() if k != "choices"})
                                continue

                            content, delta_tokens = history.record_output(choice, usage, token_ids)
                            if content is None:
                                continue
                            completion_tokens += delta_tokens
                            generated_token += content
                            if _requests_recompute(choice, history.stops):
                                retry_count += 1
                                history.resume(chunk_json, generated_token, completion_tokens, retry_count)
                                retry = True
                                if stream_flag and content:
                                    # A final batched delta may accompany the recompute signal.
                                    chunk_json.pop("system_fingerprint", None)
                                    choice["finish_reason"] = choice["stop_reason"] = None
                                    yield encode_response(chunk_json, frame.is_sse)
                                break
                            if not stream_flag:
                                # Non-streaming: merge into final_document instead
                                # of yielding a separate JSON object per frame.
                                if retry_count > 0:
                                    if chat_flag:
                                        choice["message"]["content"] = generated_token
                                    else:
                                        choice["text"] = generated_token
                                final_document.update(chunk_json)
                                continue
                            yield chunk
                    if not stream_flag and not retry:
                        if not final_document.get("choices"):
                            raise _DecodeError(
                                "Decode backend returned an incomplete response",
                                error_code="decode_backend_incomplete",
                            )
                        yield json.dumps(final_document).encode("utf-8")
            except _DecodeError as exc:
                if isinstance(exc, RecomputeUnsupportedError):
                    logger.warning("Cannot recompute request_id=%s: %s", attempt_id, exc.detail["message"])
                    exc.detail["message"] = (
                        "Streaming generation failed" if stream_flag else "Recompute is not supported for this request"
                    )
                # Preserve the streaming API's named recompute errors and terminal event.
                if not stream_flag or not isinstance(exc.detail["code"], str):
                    raise
                yield encode_response({"error": exc.detail}, True)
                yield b"data: [DONE]\n\n"
            except HTTPException as exc:
                # Refusing an unsafe recomputation must not restart the original POST.
                if exc.status_code == 502:
                    raise _DecodeError(exc.detail) from exc
                raise
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if not 400 <= status < 600:
                        raise _DecodeError("Unexpected decoder HTTP status") from exc
                    # A backend can put private diagnostics in its HTTP reason phrase.
                    detail = httpx.codes.get_reason_phrase(status) or "Decoder request failed"
                else:
                    status = 504 if isinstance(exc, httpx.TimeoutException) else 502
                    detail = "Decoder request interrupted"
                if retry_count or _decode_may_have_started(exc):
                    raise _DecodeError(detail, code=status) from exc
                raise HTTPException(status_code=status, detail=detail) from exc
            except Exception:
                logger.exception(
                    "Decoder %s failed for request_id=%s (retry_count=%d, completion_tokens=%d)",
                    decoder.url,
                    attempt_id,
                    retry_count,
                    completion_tokens,
                )
                if not stream_flag:
                    raise
                yield encode_response(
                    {"error": {"message": "Streaming generation failed", "type": "server_error", "code": "500"}},
                    True,
                )
                yield b"data: [DONE]\n\n"
            finally:
                # After streaming done, release tokens
                logger.debug(
                    "Release decoder=%s request_id=%s retry_count=%d",
                    decoder.url,
                    request_id,
                    retry_count,
                )
                with anyio.CancelScope(shield=True):
                    try:
                        proxy_state.release_decoder(decoder_idx, decoder_score)
                    finally:
                        await proxy_state.cleanup_request_batch(attempt_id, allow_late_callbacks=True)

        if stream_flag:
            return CompletionStreamingResponse(
                generate_stream(), media_type="text/event-stream", disconnected=disconnected
            )
        # Non-streaming: assemble the single JSON document and return it with a
        # Content-Length instead of a chunked streaming response.
        full_response = await _collect_while_connected(request, generate_stream(), disconnected)
        return Response(content=full_response, media_type="application/json")
    except _DecodeError as exc:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code, headers=exc.headers)


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    return {
        "status": "ok",
        "prefill_instances": len(proxy_state.prefillers),
        "decode_instances": len(proxy_state.decoders),
    }


@app.post("/reset_prefix_cache")
async def reset_prefix_cache(request: Request):
    params = dict(request.query_params)
    failures = []
    for client, base_url in [
        (s.client, f"http://{s.host}:{s.port}") for s in proxy_state.prefillers + proxy_state.decoders
    ]:
        try:
            resp = await client.post(f"{base_url}/reset_prefix_cache", params=params)
            resp.raise_for_status()
        except Exception as e:
            logger.error("reset_prefix_cache failed for %s: %s", base_url, e)
            failures.append(base_url)
    if failures:
        return JSONResponse(status_code=500, content={"failed": failures})
    from fastapi.responses import Response as FastAPIResponse

    return FastAPIResponse(status_code=200)


async def dispatch_prefill_batch(
    req_data,
    request_length,
    api,
    parent_request_id,
    expected_request_ids,
    params_by_request_id,
):
    prefiller_score = proxy_state.calculate_prefill_scores(request_length)
    logger.debug("Request length: %s, Prefiller score: %s", request_length, prefiller_score)
    prefiller_idx = proxy_state.select_prefiller(prefiller_score)
    try:
        prefiller = proxy_state.prefillers[prefiller_idx]
        # Remember which prefiller serves this attempt, so the recompute log can
        # name it when the decoder reports stop_reason="recomputed".
        proxy_state.req_to_prefiller[parent_request_id] = f"{prefiller.host}:{prefiller.port}"
        req_data = req_data.copy()
        if len(expected_request_ids) == 1:
            req_data["kv_transfer_params"] = params_by_request_id[expected_request_ids[0]]
        else:
            # vLLM expands a completion prompt list into cmpl-<parent>-N child
            # requests. Preserve the per-child D endpoint/cache metadata while
            # issuing the original prompt list to P exactly once.
            kv_transfer_params = copy.deepcopy(params_by_request_id[expected_request_ids[0]])
            kv_transfer_params[BATCH_KV_TRANSFER_PARAMS] = {
                request_id: params_by_request_id[request_id] for request_id in expected_request_ids
            }
            req_data["kv_transfer_params"] = kv_transfer_params
        logger.debug("Using prefill prefiller.url=%r req_data=%r", prefiller.url, req_data)
        await send_request_to_service(
            prefiller.client,
            prefiller_idx,
            api,
            req_data,
            parent_request_id,
            max_retries=global_args.max_retries,
            base_delay=global_args.retry_delay,
        )
    finally:
        # A late child dispatch can start after its parent route was removed.
        if parent_request_id not in proxy_state.metaserver_expected_ids:
            proxy_state.req_to_prefiller.pop(parent_request_id, None)
        proxy_state.release_prefiller(prefiller_idx, prefiller_score)
        proxy_state.release_prefiller_kv(prefiller_idx, prefiller_score)


class _LayerwiseAllocation(pydantic.BaseModel):
    """Mooncake callback fields required by P. Keep the standalone script independent of the EPD proxy."""

    model_config = pydantic.ConfigDict(strict=True)
    layerwise_transfer_id: str = pydantic.Field(pattern=r"^[0-9a-f]{32}$")
    remote_engine_id: str = pydantic.Field(pattern=r"^\S+$")
    remote_host: str = pydantic.Field(pattern=r"^\S+$")
    remote_port: int = pydantic.Field(gt=0, le=65535)
    remote_tp_size: pydantic.PositiveInt
    remote_pcp_size: pydantic.PositiveInt
    remote_dcp_size: pydantic.PositiveInt
    remote_cached_tokens: pydantic.NonNegativeInt
    remote_block_ids: list[list[pydantic.NonNegativeInt]]
    remote_block_size: list[pydantic.PositiveInt]
    do_remote_prefill: bool
    do_remote_decode: bool
    do_virtual: bool = False

    @pydantic.model_validator(mode="after")
    def check_allocation(self):
        if self.do_virtual or self.do_remote_prefill or not self.do_remote_decode:
            raise ValueError("Expected a real transfer to D")
        if not any(self.remote_block_ids) or len(self.remote_block_ids) != len(self.remote_block_size):
            raise ValueError("Invalid decode KV block groups")
        return self


@app.post("/v1/metaserver")
async def metaserver(request: Request):
    try:
        kv_transfer_params = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
    request_id = kv_transfer_params.get("request_id") if isinstance(kv_transfer_params, dict) else None
    if not isinstance(request_id, str) or not request_id:
        raise HTTPException(status_code=400, detail="Expected a non-empty request_id")
    async with proxy_state.metaserver_lock:
        request_record = proxy_state.req_data_dict.get(request_id)
        if request_record is None:
            raise HTTPException(status_code=404, detail=f"Unknown metaserver request_id: {request_id!r}")
        # Validate before claiming this callback. SFA and legacy batch callbacks
        # have no layerwise transfer ID and use a different wire format.
        layerwise = "layerwise_transfer_id" in kv_transfer_params
        if layerwise:
            try:
                _LayerwiseAllocation.model_validate(kv_transfer_params)
            except pydantic.ValidationError as exc:
                raise HTTPException(status_code=400, detail="Invalid decode KV allocation") from exc
        req_data, request_length, api, parent_request_id = request_record
        params_by_request_id = proxy_state.metaserver_params[parent_request_id]
        if request_id in params_by_request_id and params_by_request_id[request_id] != kv_transfer_params:
            raise HTTPException(status_code=409, detail="Conflicting KV transfer parameters for this request")
        params_by_request_id[request_id] = kv_transfer_params
        expected_request_ids = proxy_state.metaserver_expected_ids[parent_request_id]
        ready_event = proxy_state.metaserver_ready_events[parent_request_id]
        dispatch_id = parent_request_id
        if len(expected_request_ids) > 1 and layerwise:
            # D has bounded callback slots and fully cached siblings need no
            # callback. Waiting for the entire batch can deadlock the first P.
            child_index = expected_request_ids.index(request_id)
            prompt = req_data["prompt"][child_index]
            # vLLM accepts an empty string inside a list but rejects a scalar
            # empty prompt. Preserve its list form after D has allocated KV.
            req_data = {**req_data, "prompt": [prompt] if prompt == "" else prompt}
            request_length = len(json.dumps(req_data).encode())
            dispatch_id = request_id
            expected_request_ids = (request_id,)
        # Duplicate callbacks share the original result, including a lost P response.
        dispatch_task = proxy_state.metaserver_dispatch_tasks.get(dispatch_id)
        if dispatch_task is None and all(
            expected_request_id in params_by_request_id for expected_request_id in expected_request_ids
        ):
            dispatch_task = asyncio.create_task(
                dispatch_prefill_batch(
                    req_data,
                    request_length,
                    api,
                    dispatch_id,
                    expected_request_ids,
                    {key: params_by_request_id[key] for key in expected_request_ids},
                )
            )
            proxy_state.metaserver_dispatch_tasks[dispatch_id] = dispatch_task
            if dispatch_id != parent_request_id:
                ready_event.observe(child_index)
            else:
                ready_event.set()

    if dispatch_task is None:
        await ready_event.wait()
        async with proxy_state.metaserver_lock:
            dispatch_task = proxy_state.metaserver_dispatch_tasks.get(parent_request_id)
        if dispatch_task is None:
            raise HTTPException(status_code=404, detail="Request ended before batch dispatch")

    try:
        await asyncio.shield(dispatch_task)
    except Exception as error:
        logger.exception("Post metaserver failed for parent request %s", parent_request_id)
        raise HTTPException(status_code=502, detail="Prefill dispatch failed") from error
    finally:
        if ready_event.is_set() and parent_request_id in proxy_state._batch_expiry:
            await proxy_state.cleanup_request_batch(parent_request_id)
    return {"status": "ok"}


def metaserver_url(args):
    host = f"[{args.host}]" if ":" in args.host else args.host
    return f"http://{host}:{getattr(args, 'metaserver_port', args.port)}/v1/metaserver"


class WorkerServer(uvicorn.Server):
    def __init__(self, config, ready):
        super().__init__(config)
        self.ready = ready

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            self.ready.set()


def run_worker(args, scheduler, worker_id, worker_token, ready, public_socket, callback_socket):
    """Serve requests and owner-specific callbacks on the same event loop."""
    global global_args
    global_args = args
    args.metaserver_port = args.port + 1 + worker_id
    app.state.scheduler = scheduler
    app.state.worker_token = worker_token
    logging.basicConfig(level=logging.INFO)
    logger.info("Worker %s metaserver: %s", worker_id, metaserver_url(args))
    server = WorkerServer(
        # Uvicorn needs the worker count for Windows socket sharing and event-loop setup.
        uvicorn.Config(
            app, host=args.host, port=args.port, workers=args.workers, timeout_graceful_shutdown=WORKER_STOP_TIMEOUT
        ),
        ready,
    )
    server.run(sockets=[public_socket, callback_socket])


def start_worker(ctx, args, scheduler, worker_id, stopping, shared_public, callback_socket):
    ready = ctx.Event()
    worker_token = scheduler.register_worker()
    process = ctx.Process(
        target=run_worker, args=(args, scheduler, worker_id, worker_token, ready, shared_public, callback_socket)
    )
    process.start()
    deadline = time.monotonic() + WORKER_START_TIMEOUT
    while not ready.wait(WORKER_POLL_INTERVAL):
        if process.exitcode is not None or stopping.is_set() or time.monotonic() >= deadline:
            stop_workers([process])
            scheduler.release_worker(worker_token)
            raise RuntimeError(f"Layerwise proxy worker {worker_id} failed to start")
    return process, worker_token


def stop_workers(processes):
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + WORKER_STOP_TIMEOUT
    for process in processes:
        process.join(timeout=max(0, deadline - time.monotonic()))
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


def run_workers(args):
    ctx = multiprocessing.get_context("spawn")
    stopping = threading.Event()
    previous_handlers = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    processes = []
    try:
        with ExitStack() as stack:
            shared_public = stack.enter_context(uvicorn.Config(app, host=args.host, port=args.port).bind_socket())
            # Reserve all ports before spawning workers; keep callback sockets for replacements.
            callback_sockets = [
                stack.enter_context(uvicorn.Config(app, host=args.host, port=args.port + 1 + worker).bind_socket())
                for worker in range(args.workers)
            ]
            manager = stack.enter_context(LayerwiseManager(ctx=ctx))
            scheduler = manager.Scheduler(args.prefiller_instances, args.decoder_instances)
            try:
                for worker_id in range(args.workers):
                    processes.append(
                        start_worker(
                            ctx, args, scheduler, worker_id, stopping, shared_public, callback_sockets[worker_id]
                        )
                    )
                while not stopping.wait(WORKER_POLL_INTERVAL):
                    for worker_id, (process, worker_token) in enumerate(processes):
                        if process.exitcode is not None:
                            process.join()
                            scheduler.release_worker(worker_token)
                            replacement = start_worker(
                                ctx, args, scheduler, worker_id, stopping, shared_public, callback_sockets[worker_id]
                            )
                            process.close()
                            processes[worker_id] = replacement
            finally:
                stop_workers([process for process, _ in processes])
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    global_args = parse_args()
    if global_args.workers > 1:
        run_workers(global_args)
    else:
        uvicorn.run(app, host=global_args.host, port=global_args.port)
