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
# - Forwards Anthropic /v1/messages and OpenAI /v1/responses APIs, and serves
#   /v1/models from the first backend that answers.
# - Streams responses from backend servers to clients.
#
# Prerequisites:
# - Python 3.10+
# - Install dependencies:
#     pip install fastapi httpx regex uvicorn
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
# Anthropic Messages (/v1/messages) and OpenAI Responses (/v1/responses)
# requests are forwarded in their own format, without protocol translation, so
# the backends must serve those APIs. The proxy adds kv_transfer_params, assigns
# the Responses request_id, and rejects background and previous_response_id.
# GET /v1/models lists the served models for SDK model discovery.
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
import functools
import heapq
import ipaddress
import json
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import ExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from multiprocessing.managers import BaseManager
from typing import TYPE_CHECKING, NamedTuple

import httpx
import regex as re
import uvicorn
from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

logger = logging.getLogger(__name__)

# Wire key consumed by the connector's per-prompt metadata selection.
BATCH_KV_TRANSFER_PARAMS = "batch_kv_transfer_params"
WORKER_START_TIMEOUT = 30
WORKER_STOP_TIMEOUT = 10
WORKER_POLL_INTERVAL = 0.1
MAX_PORT = 65535
PREFILL_KV_WEIGHT = 0.3
# Anthropic Messages and OpenAI Responses are forwarded in their own wire
# format instead of going through the OpenAI `choices` parser.
NATIVE_APIS = ("/messages", "/responses")
MODELS_TIMEOUT = 3.0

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


class RecomputeUnsupportedError(RuntimeError):
    """Raised when a request cannot safely resume after recompute."""

    code = "recompute_unsupported"


class StopRecomputeUnsupportedError(RecomputeUnsupportedError):
    """Raised when replay would reset stop-string matching across attempts."""

    code = "stop_recompute_unsupported"


class IncompleteResponseError(RuntimeError):
    """Raised when the decode backend ends its response without a complete JSON
    document, or a native stream without a single event."""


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
        self.active_tokens = 0
        self.active_kv_cache = 0  # Only for prefiller
        self.active_requests = 0  # Number of active requests
        self.aborted_requests = set()  # Track aborted requests
        # Removed individual server lock - will use global locks instead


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

        self.req_id_future = {}
        self.req_data_dict = {}
        self.metaserver_expected_ids = {}
        self.metaserver_params = {}
        self.metaserver_ready_events = {}
        self.metaserver_dispatch_tasks = {}
        self.metaserver_lock = asyncio.Lock()

    def abort_prefiller_request(self, server_idx: int, request_id):  # Changed to synchronous
        """
        Mark a request as aborted. This will helps to release kv cache in
        prefiller node.
        """
        # No lock needed - atomic operation
        self.prefillers[server_idx].aborted_requests.add(request_id)

    def acquire_aborted_prefiller_requests(self, server_idx: int):  # Changed to synchronous
        """
        Get the set of aborted requests and clear it.
        This is used to release kv cache in prefiller node.
        """
        # No lock needed - atomic operation
        aborted_requests = self.prefillers[server_idx].aborted_requests.copy()
        self.prefillers[server_idx].aborted_requests.clear()
        return aborted_requests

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
        self.metaserver_ready_events[parent_request_id] = asyncio.Event()

    async def cleanup_request_batch(self, parent_request_id):
        async with self.metaserver_lock:
            request_ids = self.metaserver_expected_ids.pop(parent_request_id, ())
            for request_id in request_ids:
                self.req_data_dict.pop(request_id, None)
            self.metaserver_params.pop(parent_request_id, None)
            self.metaserver_ready_events.pop(parent_request_id, None)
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


async def listen_for_disconnect(request: Request) -> None:
    """Return if a disconnect message is received"""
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


app = FastAPI(lifespan=lifespan)


async def send_request_to_service(
    client: httpx.AsyncClient,
    prefiller_id: int,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    proxy_state.acquire_aborted_prefiller_requests(prefiller_id)
    req_data = req_data.copy()
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    req_data["min_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    if endpoint == "/responses":
        # Responses limits output with max_output_tokens. It also accepts
        # min_tokens, which keeps P from stopping on EOS.
        req_data["max_output_tokens"] = 1
        for key in ("max_tokens", "max_completion_tokens"):
            req_data.pop(key, None)
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": get_backend_request_id(endpoint, request_id),
    }
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=req_data, headers=headers)
            response.raise_for_status()
            if request_id in proxy_state.req_id_future:
                result_future = proxy_state.req_id_future[request_id]
                result_future.set_result(response.json()["kv_transfer_params"])
            return
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            logger.warning("Attempt %s failed for %s (request_id=%s): %s", attempt, endpoint, request_id, e)
            last_exc = e
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
            else:
                logger.error("All %s attempts failed for %s (request_id=%s).", max_retries, endpoint, request_id)
                raise last_exc


async def stream_service_response_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": get_backend_request_id(endpoint, request_id),
    }
    for attempt in range(1, max_retries + 1):
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                if response.is_error:
                    # The body is unreadable once this context exits, and the
                    # caller may return it to the client.
                    await response.aread()
                response.raise_for_status()
                first_chunk_sent = False
                async for chunk in response.aiter_bytes():
                    first_chunk_sent = True
                    yield chunk
                return  # Success, exit after streaming
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            if isinstance(e, httpx.HTTPStatusError) and e.response.is_client_error:
                # D rejected the request itself, so a retry would fail the same way.
                raise
            if attempt < max_retries:
                logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, e)
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
            else:
                logger.error("All %s attempts failed for streaming %s.", max_retries, endpoint)
                raise e
        except Exception as e:
            # If any chunk has been sent, do not retry, just log and drop
            if "first_chunk_sent" in locals() and first_chunk_sent:
                logger.error("Streaming to client interrupted after response started: %s", e)
                return
            else:
                if attempt < max_retries:
                    logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, e)
                    await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
                else:
                    logger.error("All %s attempts failed for streaming %s.", max_retries, endpoint)
                    raise e


def get_backend_request_id(api, req_id):
    """Return the request ID sent to vLLM.

    vLLM uses a Responses request ID verbatim as the response ID, so it keeps
    the usual ``resp_`` prefix.
    """
    return f"resp_{req_id}" if api == "/responses" else req_id


def get_api_request_id(api, req_id, prompt_idx=0):
    """Return the request ID that D reports to the metaserver for ``req_id``."""
    if api == "/completions":
        return f"cmpl-{req_id}-{prompt_idx}"
    elif api in ("/chat/completions", "/messages"):
        # vLLM serves Anthropic Messages through its Chat Completions path.
        return "chatcmpl-" + req_id
    elif api == "/responses":
        # vLLM numbers the engine requests of one Responses request. Only
        # server-side tool calls create more than the first one.
        return f"{get_backend_request_id(api, req_id)}_0"
    raise ValueError(f"Unsupported API: {api}")


def is_native_recompute(api: str, payload: dict, req_data: dict) -> bool:
    """Return whether a Messages or Responses event reports a D recompute."""
    response = payload.get("response")
    result = response if isinstance(response, dict) else payload
    # vLLM's Responses objects have no stop_reason: a recomputed response looks
    # completed except for the marker RecomputeScheduler sets here.
    if (result.get("kv_transfer_params") or {}).get("recomputed"):
        return True
    if api == "/messages":
        # Streaming Messages events do not carry kv_transfer_params.
        result = payload.get("delta") if payload.get("type") == "message_delta" else payload
        if not isinstance(result, dict):
            return False
        # vLLM reports a string stop reason as a stop sequence. Ignore it if the
        # client itself asked to stop on the literal string.
        return (
            result.get("stop_reason") == "stop_sequence"
            and result.get("stop_sequence") == "recomputed"
            and "recomputed" not in (req_data.get("stop_sequences") or [])
        )
    return False


def encode_native_stream_error(api: str, error_code: str, sequence_number: int) -> bytes:
    """Encode a terminal error event in the client's streaming protocol."""
    message = "Streaming generation failed"
    if api == "/messages":
        event = {"type": "error", "error": {"type": "api_error", "message": f"{message} ({error_code})"}}
    else:
        event = {
            "type": "error",
            "code": error_code,
            "message": message,
            "param": None,
            "sequence_number": sequence_number,
        }
    return b"event: error\n" + encode_response(event, True)


def get_api_request_ids(api, req_id, req_data):
    if api != "/completions":
        return [get_api_request_id(api, req_id)]

    prompt = req_data.get("prompt")
    # A list[int] is one tokenized prompt. A list[str] or list[list[int]] is
    # expanded by vLLM into one child request per entry.
    is_token_ids = isinstance(prompt, list) and all(isinstance(token, int) for token in prompt)
    prompt_count = len(prompt) if isinstance(prompt, list) and prompt and not is_token_ids else 1
    return [get_api_request_id(api, req_id, prompt_idx) for prompt_idx in range(prompt_count)]


def encode_response(payload: dict, is_sse: bool) -> bytes:
    data = json.dumps(payload, ensure_ascii=False).encode()
    return b"data: " + data + b"\n\n" if is_sse else data


class CompletionStreamingResponse(StreamingResponse):
    """Release the reservation even if sending the headers fails."""

    def __init__(self, stream: AsyncGenerator[bytes, None], cleanup: Callable[[], Awaitable[None]]) -> None:
        super().__init__(stream, media_type="text/event-stream")
        self.stream = stream
        self.cleanup = cleanup

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                try:
                    await self.stream.aclose()
                finally:
                    await self.cleanup()


async def _handle_completions(api: str, request: Request):
    cleanup_request_id: str | None = None
    decoder_idx: int | None = None
    decoder_score: float
    stream_owns_cleanup = False
    native = api in NATIVE_APIS
    # Set once D's first event arrives. Until then a native stream can still
    # answer with D's HTTP status instead of a 200.
    native_stream_started = False

    async def cleanup() -> None:
        nonlocal decoder_idx, cleanup_request_id
        with CancelScope(shield=True):
            if decoder_idx is not None:
                proxy_state.release_decoder(decoder_idx, decoder_score)
                decoder_idx = None
            if cleanup_request_id is not None:
                await proxy_state.cleanup_request_batch(cleanup_request_id)
                cleanup_request_id = None

    try:
        req_data = await request.json()
        if api == "/responses":
            # D must start before P, and stored response history is local to
            # one backend instance, so neither can be served across P/D.
            for param in ("background", "previous_response_id"):
                if req_data.get(param):
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": {
                                "message": f"PD proxy does not support {param}.",
                                "type": "invalid_request_error",
                                "code": "unsupported_parameter",
                            }
                        },
                    )
        req_body = await request.body()
        request_length = len(req_body)
        request_id: str = await proxy_state.next_req_id()
        cleanup_request_id = request_id
        if api == "/responses":
            # vLLM takes the Responses request ID from the body. Override any
            # client value so D's metaserver callback finds this request.
            req_data["request_id"] = get_backend_request_id(api, request_id)
        request_ids_api = get_api_request_ids(api, request_id, req_data)
        proxy_state.register_request_batch(request_id, request_ids_api, req_data, request_length, api)
        req_data["kv_transfer_params"] = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "metaserver": metaserver_url(global_args),
        }
        # Select decoder
        decoder_score = proxy_state.calculate_decode_scores(request_length)
        logger.debug("Decoder score: %f", decoder_score)
        # Use the prefiller's kv_transfer_params to select decoder
        decoder_idx = proxy_state.select_decoder(decoder_score)
        decoder = proxy_state.decoders[decoder_idx]
        # logger.debug("Using %s %s", prefiller.url, decoder.url)

        # Record request info for recompute
        stream_flag = bool(req_data.get("stream", False))
        chat_flag = "messages" in req_data
        # A streaming frame may carry several tokens (--stream-interval > 1),
        # while the non-streaming count comes from usage.completion_tokens, so
        # the unit is spelled out in the log field name.
        completion_count = "completion_frames" if stream_flag else "completion_tokens"
        messages = req_data.get("messages")
        origin_prompt = messages[0].get("content") if messages else req_data.get("prompt")
        # vLLM CompletionRequest uses 16 for both omitted and null max_tokens.
        origin_max_tokens = req_data.get("max_tokens")
        if origin_max_tokens is None:
            origin_max_tokens = 16

        async def generate_stream():
            nonlocal cleanup_request_id, native_stream_started
            attempt_id = request_id
            public_response_id = None
            generated_token = ""
            next_logprob_offset = 0
            retry_count = 0
            retry = True
            completion_tokens = 0
            # Non-streaming replies are assembled into one document instead of
            # one JSON object per frame, so the accumulated document and whether
            # a frame with choices ever arrived are tracked per decoder attempt.
            received_document = False
            final_document = None
            # A Responses error event continues the stream's sequence numbers.
            next_sequence_number = 0
            try:
                while retry:
                    retry = False
                    # Each decoder attempt emits a self-contained stream, so the
                    # partially merged non-streaming document must be reset at
                    # every attempt boundary.
                    received_document = False
                    final_document = None
                    attempt_text_offset = next_logprob_offset
                    gen = stream_service_response_with_retry(
                        decoder.client,
                        api,
                        req_data,
                        request_id=attempt_id,
                        max_retries=global_args.max_retries,
                        base_delay=global_args.retry_delay,
                    )
                    async with aclosing(iter_response_frames(gen)) as frames:
                        async for frame in frames:
                            if native and stream_flag and not native_stream_started:
                                if frame.payload is None:
                                    continue  # A comment or [DONE] is not an event.
                                native_stream_started = True
                                yield b""  # Consumed below, before the response head is sent.
                            if frame.payload is None:
                                if stream_flag:
                                    yield frame.raw
                                continue
                            chunk_json = frame.payload
                            chunk = frame.raw
                            if native:
                                # Forward native events unchanged, keeping SSE
                                # event lines. Text continuation after recompute
                                # is only implemented for Chat and Completions.
                                if is_native_recompute(api, chunk_json, req_data):
                                    raise RecomputeUnsupportedError(
                                        "Generation was interrupted by recompute; Messages and Responses "
                                        "cannot be resumed. Please resend the complete request."
                                    )
                                if stream_flag:
                                    if isinstance(chunk_json.get("sequence_number"), int):
                                        next_sequence_number = chunk_json["sequence_number"] + 1
                                    yield chunk
                                else:
                                    received_document = True
                                    final_document = chunk_json
                                continue
                            changed = False
                            if public_response_id is None:
                                public_response_id = chunk_json.get("id")
                            elif retry_count and "id" in chunk_json and chunk_json["id"] != public_response_id:
                                chunk_json["id"] = public_response_id
                                changed = True
                            usage = chunk_json.get("usage") or {}
                            choices = chunk_json.get("choices", [])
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
                                yield encode_response(chunk_json, frame.is_sse) if changed else chunk
                                continue
                            if not stream_flag:
                                received_document = True

                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            message = choice.get("message") or {}
                            content = delta.get("content") or message.get("content") or choice.get("text") or ""
                            generated_token += content

                            frame_end_offset = next_logprob_offset
                            logprobs = choice.get("logprobs")
                            if stream_flag and not chat_flag and logprobs is not None:
                                offsets = logprobs.get("text_offset")
                                tokens = logprobs.get("tokens")
                                if offsets and tokens:
                                    # Match vLLM's streaming cursor, including token_id placeholders.
                                    frame_end_offset = attempt_text_offset + offsets[-1] + len(tokens[-1])
                                    if attempt_text_offset:
                                        logprobs["text_offset"] = [attempt_text_offset + offset for offset in offsets]
                                        changed = True

                            stop_reason = choice.get("stop_reason")
                            completion_tokens = (
                                (completion_tokens + 1)
                                if stream_flag
                                else (completion_tokens + usage.get("completion_tokens", 0))
                            )
                            if stop_reason == "recomputed":
                                if not chat_flag and not isinstance(origin_prompt, str):
                                    raise RecomputeUnsupportedError(
                                        "Generation was interrupted by recompute; only a single text prompt "
                                        "can be resumed. Please resend the complete request."
                                    )
                                if req_data.get("stop"):
                                    raise StopRecomputeUnsupportedError(
                                        "Generation was interrupted by recompute; resuming requests with stop strings "
                                        "is unsupported because cross-attempt stop matching cannot be preserved. "
                                        "Please resend the complete request."
                                    )
                                if any(
                                    float(req_data.get(name) or 0) != 0
                                    for name in ("frequency_penalty", "presence_penalty")
                                ):
                                    raise RecomputeUnsupportedError(
                                        "Generation was interrupted by recompute; resuming with nonzero "
                                        "frequency_penalty or presence_penalty would lose generated token counts. "
                                        "Please resend the complete request."
                                    )
                                if len(request_ids_api) > 1 or (req_data.get("n") or 1) != 1:
                                    raise RecomputeUnsupportedError(
                                        "Cannot replay a recomputed multi-choice or batched completion"
                                    )
                                retry = True
                                retry_count += 1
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
                                logger.info(
                                    "[PD-RECOMPUTE] request goes back to P: request_id=%s, prefiller=%s, "
                                    "retry_count=%d, generated_chars=%d, %s=%d, max_tokens=%s->%s",
                                    request_id,
                                    proxy_state.req_to_prefiller.get(attempt_id, "-"),
                                    retry_count,
                                    len(generated_token),
                                    completion_count,
                                    completion_tokens,
                                    previous_max_tokens,
                                    req_data["max_tokens"],
                                )
                                # Isolate callbacks and completed P dispatch tasks by attempt.
                                # A late callback from a retired attempt must never start the next one.
                                await proxy_state.cleanup_request_batch(attempt_id)
                                attempt_id = await proxy_state.next_req_id()
                                cleanup_request_id = attempt_id
                                proxy_state.register_request_batch(
                                    attempt_id,
                                    get_api_request_ids(api, attempt_id, req_data),
                                    req_data,
                                    request_length,
                                    api,
                                )
                                break
                            if not stream_flag:
                                # Non-streaming: merge into final_document instead
                                # of yielding a separate JSON object per frame.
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
                            next_logprob_offset = frame_end_offset
                            yield encode_response(chunk_json, frame.is_sse) if changed else chunk
                    if not stream_flag and not retry:
                        # A frame that only becomes complete at EOF (no trailing
                        # blank line) is flushed by iter_response_frames, so its
                        # content and retry signal are merged by the loop above.
                        # The merged reply is complete only when a frame with
                        # choices was received: a choices-less body (metadata or
                        # usage only) still means the decode backend never
                        # produced a document, so it goes down the 502 path below.
                        if received_document and final_document is not None:
                            yield json.dumps(final_document).encode("utf-8")
                        else:
                            # EOF arrived before any complete document: the decode
                            # backend returned an empty, sentinel-only or truncated
                            # body. Surface an upstream error instead of an empty 200.
                            raise IncompleteResponseError(
                                f"decode backend returned no complete non-streaming response for request {request_id}"
                            )
            except IncompleteResponseError:
                # Propagate so the caller can answer with a 502 instead of an
                # empty 200 body.
                raise
            except Exception as e:
                logger.error(
                    "Error during streaming from decoder %s: %s the aborted request %s "
                    "will be routing to the target prefiller when new request is ready to dispatch to it "
                    "(retry_count=%d, %s=%d, recomputed=%s)",
                    decoder.url,
                    e,
                    request_id,
                    retry_count,
                    completion_count,
                    completion_tokens,
                    retry_count > 0,
                )
                if not stream_flag:
                    # A non-streaming reply is one assembled document: swallowing
                    # the error here would answer with a truncated JSON body, or
                    # an empty 200 when the response never started, so surface it.
                    raise
                if native and not native_stream_started:
                    raise
                error_code = e.code if isinstance(e, RecomputeUnsupportedError) else "500"
                # The exception text stays server-side (logged above); the
                # client gets a static message so no internal detail leaks out.
                if native:
                    # Native streams end with a protocol error event, not [DONE].
                    yield encode_native_stream_error(api, error_code, next_sequence_number)
                    return
                yield encode_response(
                    {"error": {"message": "Streaming generation failed", "type": "server_error", "code": error_code}},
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
                await cleanup()

        if stream_flag:
            stream = generate_stream()
            if native:
                # Wait for D to accept the request before committing the 200.
                if await anext(stream, None) is None:
                    raise IncompleteResponseError(
                        f"decode backend closed the stream before the first event for request {request_id}"
                    )
            response = CompletionStreamingResponse(stream, cleanup)
            stream_owns_cleanup = True
            return response
        # Non-streaming: assemble the single JSON document and return it with a
        # Content-Length instead of a chunked streaming response.
        full_response = b""
        async for chunk in generate_stream():
            full_response += chunk
        return Response(content=full_response, media_type="application/json")
    except Exception as e:
        # Already logged by generate_stream. SDK clients branch on the status,
        # so return D's own error instead of a generic 500.
        if native and isinstance(e, httpx.HTTPStatusError):
            return Response(
                content=e.response.content, status_code=e.response.status_code, media_type="application/json"
            )
        if native and isinstance(e, httpx.RequestError):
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
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        # e.code is a proxy-defined constant string; exception messages stay
        # server-side (already printed above) so no internal detail leaks out.
        if isinstance(e, RecomputeUnsupportedError):
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "Recompute is not supported for this request",
                        "type": "server_error",
                        "code": e.code,
                    }
                },
            )
        if isinstance(e, IncompleteResponseError):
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
        raise
    finally:
        # Until a streaming response takes ownership, setup failures and
        # cancellation must release reservations even if the generator never ran.
        if not stream_owns_cleanup:
            await cleanup()


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.post("/v1/messages")
@with_cancellation
async def handle_anthropic_messages(request: Request):
    return await _handle_completions("/messages", request)


@app.post("/v1/responses")
@with_cancellation
async def handle_openai_responses(request: Request):
    return await _handle_completions("/responses", request)


def is_model_list(payload: object) -> bool:
    """Return whether ``payload`` is a non-empty OpenAI model list."""
    models = payload.get("data") if isinstance(payload, dict) else None
    return (
        isinstance(models, list)
        and bool(models)
        and all(isinstance(model, dict) and isinstance(model.get("id"), str) for model in models)
    )


@app.get("/v1/models")
async def handle_models():
    """Return the first valid model list that a backend answers with."""
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
    for server in proxy_state.prefillers + proxy_state.decoders:
        try:
            response = await server.client.get("/models", headers=headers, timeout=MODELS_TIMEOUT)
            response.raise_for_status()
            # json() raises a ValueError for an empty or malformed body.
            if not is_model_list(response.json()):
                raise ValueError("response is not a model list")
            return Response(content=response.content, media_type="application/json")
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as e:
            logger.warning("GET /models from %s failed: %s", server.url, e)
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": "All backend instances failed to serve /v1/models",
                "type": "upstream_error",
                "code": "models_unavailable",
            }
        },
    )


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
        proxy_state.release_prefiller(prefiller_idx, prefiller_score)
        proxy_state.release_prefiller_kv(prefiller_idx, prefiller_score)


@app.post("/v1/metaserver")
async def metaserver(request: Request):
    kv_transfer_params = await request.json()
    request_id = kv_transfer_params.get("request_id")
    request_record = proxy_state.req_data_dict.get(request_id)
    if request_record is None:
        raise HTTPException(status_code=404, detail=f"Unknown metaserver request_id: {request_id!r}")

    req_data, request_length, api, parent_request_id = request_record
    async with proxy_state.metaserver_lock:
        params_by_request_id = proxy_state.metaserver_params[parent_request_id]
        params_by_request_id[request_id] = kv_transfer_params
        expected_request_ids = proxy_state.metaserver_expected_ids[parent_request_id]
        dispatch_task = proxy_state.metaserver_dispatch_tasks.get(parent_request_id)
        if dispatch_task is not None and dispatch_task.done():
            if dispatch_task.cancelled() or dispatch_task.exception() is not None:
                dispatch_task = None
        if dispatch_task is None and all(
            expected_request_id in params_by_request_id for expected_request_id in expected_request_ids
        ):
            dispatch_task = asyncio.create_task(
                dispatch_prefill_batch(
                    req_data,
                    request_length,
                    api,
                    parent_request_id,
                    expected_request_ids,
                    copy.deepcopy(params_by_request_id),
                )
            )
            proxy_state.metaserver_dispatch_tasks[parent_request_id] = dispatch_task
            proxy_state.metaserver_ready_events[parent_request_id].set()
        ready_event = proxy_state.metaserver_ready_events[parent_request_id]

    if dispatch_task is None:
        await ready_event.wait()
        async with proxy_state.metaserver_lock:
            dispatch_task = proxy_state.metaserver_dispatch_tasks[parent_request_id]

    try:
        await asyncio.shield(dispatch_task)
    except Exception as error:
        logger.exception("Post metaserver failed for parent request %s", parent_request_id)
        # The exception text stays server-side (logged above); the client gets
        # a static detail so no internal backend detail leaks out.
        raise HTTPException(status_code=502, detail="Prefill dispatch failed") from error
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
