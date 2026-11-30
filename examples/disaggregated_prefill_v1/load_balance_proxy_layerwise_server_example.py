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
# - Python 3.8+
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
#     --host 0.0.0.0 --port 9000 \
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
# Notes:
# - You can scale the number of prefiller and decoder servers as needed.
# - The proxy will round-robin requests to balance load.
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
import os
import sys
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from typing import NamedTuple

import httpx
import regex as re
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from vllm.logger import init_logger

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
    BATCH_KV_TRANSFER_PARAMS,
)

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
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Decoder response must be a JSON object")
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


logger = init_logger(__name__)

# Add uvloop for faster event loop if available
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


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


class ProxyState:
    def __init__(self, prefiller_instances, decoder_instances):
        self.prefillers: list[ServerState] = [ServerState(h, p) for h, p in prefiller_instances]
        self.decoders: list[ServerState] = [ServerState(h, p) for h, p in decoder_instances]
        self.req_to_prefiller = {}
        self.req_id_lock = asyncio.Lock()
        # Removed selection locks - no longer needed for synchronous methods

        # Initialize priority queues for efficient server selection
        # Each entry is (priority_score, server_index, server_reference)
        # Lower priority score = higher priority (less loaded)
        self.prefiller_heap = [(0, i, server) for i, server in enumerate(self.prefillers)]
        self.decoder_heap = [(0, i, server) for i, server in enumerate(self.decoders)]
        heapq.heapify(self.prefiller_heap)
        heapq.heapify(self.decoder_heap)
        self.req_id_future = {}
        self.req_data_dict = {}
        self.metaserver_expected_ids = {}
        self.metaserver_params = {}
        self.metaserver_ready_events = {}
        self.metaserver_dispatch_tasks = {}
        self.metaserver_lock = asyncio.Lock()

    def _update_prefiller_priority(self, server_idx: int):
        """Update the priority of a prefiller server in the heap."""
        server = self.prefillers[server_idx]
        # Priority based on active_tokens and active_kv_cache
        priority = server.active_tokens + server.active_kv_cache * 0.3
        # Remove old entry and add new one
        self.prefiller_heap = [(p, i, s) for p, i, s in self.prefiller_heap if i != server_idx]
        heapq.heappush(self.prefiller_heap, (priority, server_idx, server))  # type: ignore

    def _update_decoder_priority(self, server_idx: int):
        """Update the priority of a decoder server in the heap."""
        server = self.decoders[server_idx]
        priority = server.active_tokens
        # Remove old entry and add new one
        self.decoder_heap = [(p, i, s) for p, i, s in self.decoder_heap if i != server_idx]
        heapq.heappush(self.decoder_heap, (priority, server_idx, server))  # type: ignore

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
        request_record = (copy.deepcopy(req_data), request_length, api, parent_request_id)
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

    def select_prefiller(self, token_count):  # Changed to synchronous
        # No lock needed - entire function is atomic
        if not self.prefiller_heap:
            raise RuntimeError("No prefiller servers available")

        priority, chosen, server = heapq.heappop(self.prefiller_heap)

        # Update the chosen server atomically
        self.prefillers[chosen].active_tokens += token_count
        self.prefillers[chosen].active_kv_cache += token_count

        # Update priority and re-add to heap
        self._update_prefiller_priority(chosen)

        return chosen

    def release_prefiller(self, idx, token_count):  # Changed to synchronous
        # No lock needed - atomic operation
        self.prefillers[idx].active_tokens -= token_count
        # Update priority queue after releasing
        self._update_prefiller_priority(idx)

    def release_prefiller_kv(self, idx, token_count):  # Changed to synchronous
        # No lock needed - atomic operation
        if self.prefillers[idx].active_kv_cache > 0:
            self.prefillers[idx].active_kv_cache -= token_count
        # Update priority queue after releasing
        self._update_prefiller_priority(idx)

    def select_decoder(self, token_count):  # Changed to synchronous
        # No lock needed - entire function is atomic
        if not self.decoder_heap:
            raise RuntimeError("No decoder servers available")

        priority, chosen, server = heapq.heappop(self.decoder_heap)

        # Update the chosen server atomically
        self.decoders[chosen].active_tokens += token_count

        # Update priority and re-add to heap
        self._update_decoder_priority(chosen)

        return chosen

    def release_decoder(self, idx, token_count):  # Changed to synchronous
        # No lock needed - atomic operation
        self.decoders[idx].active_tokens -= token_count
        # Update priority queue after releasing
        self._update_decoder_priority(idx)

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
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8001])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8002])
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests")
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    args = parser.parse_args()
    logger.info(
        "Decoder hosts will access Proxy host:port/metaserver, ensure that %s can access %s:%s/metaserver",
        set(args.decoder_hosts),
        args.host,
        args.port,
    )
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
    proxy_state = ProxyState(global_args.prefiller_instances, global_args.decoder_instances)
    print(f"Initialized {len(proxy_state.prefillers)} prefill clients and {len(proxy_state.decoders)} decode clients.")
    yield
    for p in proxy_state.prefillers:
        await p.client.aclose()
    for d in proxy_state.decoders:
        await d.client.aclose()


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
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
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
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    for attempt in range(1, max_retries + 1):
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                response.raise_for_status()
                first_chunk_sent = False
                async for chunk in response.aiter_bytes():
                    first_chunk_sent = True
                    yield chunk
                return  # Success, exit after streaming
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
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


def encode_response(payload: dict, is_sse: bool) -> bytes:
    data = json.dumps(payload, ensure_ascii=False).encode()
    return b"data: " + data + b"\n\n" if is_sse else data


async def _handle_completions(api: str, request: Request):
    try:
        req_data = await request.json()
        req_body = await request.body()
        request_length = len(req_body)
        request_id = await proxy_state.next_req_id()
        request_ids_api = get_api_request_ids(api, request_id, req_data)
        proxy_state.register_request_batch(request_id, request_ids_api, req_data, request_length, api)
        req_data["kv_transfer_params"] = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "metaserver": f"http://{global_args.host}:{global_args.port}/v1/metaserver",
        }
        # Select decoder
        decoder_score = proxy_state.calculate_decode_scores(request_length)
        logger.debug("Decoder score: %f", decoder_score)
        # Use the prefiller's kv_transfer_params to select decoder
        decoder_idx = proxy_state.select_decoder(decoder_score)
        decoder = proxy_state.decoders[decoder_idx]
        # logger.debug("Using %s %s", prefiller.url, decoder.url)
        # Stream response from decoder
        released_kv = False

        # Record request info for recompute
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
        # refer to vLLM sampling_params: max_token default value
        origin_max_tokens = req_data.get("max_tokens", 16)

        async def generate_stream():
            nonlocal released_kv
            token_prompt = (
                api == "/completions"
                and isinstance(origin_prompt, list)
                and len(request_ids_api) == 1
                and (not origin_prompt or isinstance(origin_prompt[0], int))
            )
            replayed_ids: list[int] = []
            attempt_id = request_id
            public_response_id = None
            generated_token = ""
            released_kv = False
            retry_count = 0
            retry = True
            completion_tokens = 0
            try:
                while retry:
                    retry = False
                    attempt_ids: list[int] = []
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
                            if frame.payload is None:
                                if stream_flag:
                                    yield frame.raw
                                continue
                            chunk_json = frame.payload
                            chunk = frame.raw
                            changed = False
                            if public_response_id is None:
                                public_response_id = chunk_json.get("id")
                            elif retry_count and "id" in chunk_json and chunk_json["id"] != public_response_id:
                                chunk_json["id"] = public_response_id
                                changed = True
                            usage = chunk_json.get("usage") or {}
                            if token_prompt and retry_count and usage:
                                usage["prompt_tokens"] = len(origin_prompt)
                                usage["completion_tokens"] += len(replayed_ids)
                                usage["total_tokens"] = len(origin_prompt) + usage["completion_tokens"]
                                changed = True
                            choices = chunk_json.get("choices", [])
                            if not choices:
                                yield encode_response(chunk_json, frame.is_sse) if changed else chunk
                                continue

                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            message = choice.get("message") or {}
                            content = delta.get("content") or message.get("content") or choice.get("text") or ""
                            generated_token += content

                            stop_reason = choice.get("stop_reason")
                            if token_prompt and req_data.get("return_token_ids"):
                                attempt_ids.extend(choice.get("token_ids") or [])
                                if retry_count and choice.get("prompt_token_ids") is not None:
                                    if stream_flag:
                                        choice.pop("prompt_token_ids")
                                    else:
                                        choice["prompt_token_ids"] = origin_prompt
                                    changed = True
                            completion_tokens = (
                                (completion_tokens + 1)
                                if stream_flag
                                else (completion_tokens + usage.get("completion_tokens", 0))
                            )
                            if stop_reason == "recomputed":
                                retry = True
                                retry_count += 1
                                previous_max_tokens = req_data.get("max_tokens", origin_max_tokens)
                                if len(request_ids_api) > 1 or (req_data.get("n") or 1) != 1:
                                    raise ValueError("Cannot replay a recomputed multi-choice or batched completion")
                                ids = (chunk_json.get("kv_transfer_params") or {}).get("recomputed_output_token_ids")
                                if token_prompt:
                                    if ids is None:
                                        if not req_data.get("return_token_ids"):
                                            raise ValueError("Decode did not return token IDs needed for recompute")
                                        ids = attempt_ids
                                    req_data["prompt"] = [*origin_prompt, *replayed_ids, *ids]
                                    if req_data.get("echo"):
                                        req_data["echo"] = False
                                    if stream_flag and (content or choice.get("token_ids")):
                                        # A terminal delta can flush buffered text or token IDs.
                                        choice["stop_reason"] = choice["finish_reason"] = None
                                        chunk_json.pop("kv_transfer_params", None)
                                        yield encode_response(chunk_json, True)
                                elif chat_flag:
                                    messages[0]["content"] = (
                                        origin_prompt
                                        + ([{"type": "text", "text": generated_token}] if generated_token else [])
                                        if isinstance(origin_prompt, list)
                                        else (origin_prompt or "") + generated_token
                                    )
                                else:
                                    req_data["prompt"] = origin_prompt + generated_token
                                if ids is not None:
                                    replayed_ids.extend(ids)
                                    if origin_max_tokens is not None:
                                        req_data["max_tokens"] = origin_max_tokens - len(replayed_ids)
                                    if "min_tokens" in req_data:
                                        req_data["min_tokens"] = max(0, req_data["min_tokens"] - len(ids))
                                else:
                                    # Older decoders only supply text on this path.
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
                                proxy_state.register_request_batch(
                                    attempt_id,
                                    get_api_request_ids(api, attempt_id, req_data),
                                    req_data,
                                    request_length,
                                    api,
                                )
                                break
                            if retry_count > 0 and not stream_flag:
                                if chat_flag:
                                    choice["message"]["content"] = generated_token
                                else:
                                    choice["text"] = generated_token
                                    if token_prompt and choice.get("token_ids") is not None:
                                        choice["token_ids"] = replayed_ids + choice["token_ids"]
                                changed = True
                            yield encode_response(chunk_json, frame.is_sse) if changed else chunk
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
                yield encode_response({"error": {"message": str(e), "type": "server_error", "code": 500}}, stream_flag)
                if stream_flag:
                    yield b"data: [DONE]\n\n"
            finally:
                # After streaming done, release tokens
                logger.debug(
                    "Release decoder=%s request_id=%s retry_count=%d",
                    decoder.url,
                    request_id,
                    retry_count,
                )
                proxy_state.release_decoder(decoder_idx, decoder_score)
                await proxy_state.cleanup_request_batch(attempt_id)

        if stream_flag:
            return StreamingResponse(generate_stream(), media_type="text/event-stream")
        else:
            return StreamingResponse(generate_stream(), media_type="application/json")
    except Exception as e:
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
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
        from fastapi.responses import JSONResponse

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
        req_data = copy.deepcopy(req_data)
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
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"status": "ok"}


if __name__ == "__main__":
    global global_args
    global_args = parse_args()
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
