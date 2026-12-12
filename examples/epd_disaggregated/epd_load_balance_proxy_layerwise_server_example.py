# Adapted from https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py

# SPDX-License-Identifier: Apache-2.0
#
# Tutorial: Using the EPD Load Balance Proxy Server Example
#
# This proxy server is designed to distribute requests between multiple
# "encoder", "pd", "prefiller" and "decoder" backend servers for large language model inference.
# It is useful for scaling out inference workloads and balancing load across
# multiple backend instances.
#
# Features:
# - Load balances multimodal requests to multiple encoder, pd, prefiller and decoder servers.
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
#   vllm serve --host 0.0.0.0 --port 8101 ... # Encoder 1
#   vllm serve --host 0.0.0.0 --port 8102 ... # Encoder 2
#   vllm serve --host 0.0.0.0 --port 8201 ... # PD 1
#   vllm serve --host 0.0.0.0 --port 8202 ... # PD 2
#   vllm serve --host 0.0.0.0 --port 8301 ... # Prefiller 1
#   vllm serve --host 0.0.0.0 --port 8301 ... # Prefiller 2
#   vllm serve --host 0.0.0.0 --port 8401 ... # Decoder 1
#   vllm serve --host 0.0.0.0 --port 8402 ... # Decoder 2
#
# Step 2: Start the Proxy Server
# ------------------------------
# Run the proxy server, specifying the host/port for each instance:
#
# 2 Encoder instance + 2 PD instance:
#   python epd_load_balance_proxy_layerwise_server_example.py \
#     --encoder-hosts 127.0.0.1 127.0.0.1 \
#     --encoder-ports 81001 81002 \
#     --pd-hosts 127.0.0.1 127.0.0.1 \
#     --pd-ports 82001 82002 \
#     --host 0.0.0.0 \
#     --port 9000

# 2 Encoder instance + 2 Prefill instance + 2 Decode instance:
#   python epd_load_balance_proxy_layerwise_server_example.py \
#     --encoder-hosts 127.0.0.1 127.0.0.1 \
#     --encoder-ports 81001 81002 \
#     --prefiller-hosts 127.0.0.1 127.0.0.1 \
#     --prefiller-ports 83001 83002 \
#     --decoder-hosts 127.0.0.1 127.0.0.1 \
#     --decoder-ports 84001 84002 \
#     --host 0.0.0.0 \
#     --port 9000

# This will start the proxy on port 9000, load balancing between two encoder, tweo pd, two prefiller
# and two decoder servers.
#
# Step 3: Send a Request to the Proxy
# -----------------------------------
# You can now send OpenAI-compatible requests to the proxy. For example:
#
#   curl -X POST http://localhost:9000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#           "model": "your-model",
#           "messages": [{"role": "user","content": [{"type": "image_url","image_url": {"url": f"file://{image_path}"}},
# 								                     {"type": "text","text": "Describe this image."}]}],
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
# This will return a JSON object with the status and the number of encoder, pd, prefiller
# and decoder instances.
#
# Notes:
# - You can scale the number of encoder, pd, prefiller and decoder servers as needed.
# - The proxy dispatches requests based on a least-loaded strategy,
#   using a priority queue to balance the active token workload across instances.
# - Request-supplied local file:// image URLs are validated by the proxy: the
#   path must resolve inside the directory passed via --local-image-root
#   (default: the directory the proxy was started from). Requests naming
#   files outside that root are rejected. Use absolute paths:
#   file:///data/images/a.png with --local-image-root /data/images.
# - For production, ensure your backend servers are robust and secure.
#
# For more details, see the code and comments in this file.


import argparse
import asyncio
import base64
import functools
import heapq
import io
import ipaddress
import math
import os
import urllib.parse
import uuid
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from vllm.logger import init_logger

logger = init_logger(__name__)

# Add uvloop for faster event loop if available
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


# These failures occur before HTTPX can send the POST to the model server.
_BEFORE_DISPATCH_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_DEFAULT_PREFILL_TIMEOUT_SECONDS = 300.0
_DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 600.0


@dataclass
class PendingPrefill:
    payload: dict
    token_score: int
    api: str
    transfer_params: dict | None = None
    dispatch: asyncio.Task[None] | None = None
    failed: asyncio.Event = field(default_factory=asyncio.Event)
    dispatched: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None

    def record_result(self, task: asyncio.Task[None]) -> None:
        self.dispatched.set()
        if not task.cancelled():
            self.error = task.exception()
            if self.error is not None:
                self.failed.set()


def _upstream_http_error(stage: str, exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return HTTPException(status_code=504, detail=f"Timed out waiting for the {stage} stage")
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return HTTPException(
            status_code=status if 400 <= status < 600 else 502,
            detail=f"The {stage} stage rejected the request",
        )
    if isinstance(exc, httpx.RequestError):
        return HTTPException(status_code=502, detail=f"Could not complete the {stage} request")
    return HTTPException(status_code=500, detail=f"The {stage} stage failed")


class _UpstreamStreamingResponse(StreamingResponse):
    """Check the first upstream bytes before committing status, and always close the stream."""

    async def stream_response(self, send) -> None:
        try:
            first = await anext(self.body_iterator, b"")
        except (HTTPException, httpx.HTTPError) as exc:
            failure = _upstream_http_error("decode", exc)
            response = JSONResponse(
                {"detail": failure.detail}, status_code=failure.status_code, headers=failure.headers
            )
            await send({"type": "http.response.start", "status": response.status_code, "headers": response.raw_headers})
            await send({"type": "http.response.body", "body": response.body})
            return
        await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
        if first:
            await send({"type": "http.response.body", "body": first, "more_body": True})
        async for chunk in self.body_iterator:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette can stop while the generator is suspended at a yield.
            # Shield cleanup from its disconnect cancellation scope.
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


async def _watch_prefill_failure(chunks, pending: PendingPrefill | None):
    """Stop D's HTTP request as soon as its associated P dispatch fails."""
    failed = asyncio.create_task(pending.failed.wait()) if pending is not None else None
    next_chunk = None
    received = False
    try:
        while True:
            next_chunk = asyncio.create_task(anext(chunks))
            tasks = (next_chunk, failed) if failed is not None else (next_chunk,)
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if failed in done:
                assert pending is not None and pending.error is not None
                raise _upstream_http_error("prefill", pending.error)
            try:
                chunk = next_chunk.result()
            except StopAsyncIteration:
                return
            received = True
            yield chunk
    finally:
        with anyio.CancelScope(shield=True):
            tasks = [task for task in (next_chunk, failed) if task is not None]
            try:
                if pending is not None and not received and next_chunk is not None and not next_chunk.done():
                    # D may already have reserved blocks but its callback may still be in flight.
                    # Keep the route until P completes, D replies, or the dispatch budget expires.
                    drained = asyncio.create_task(pending.dispatched.wait())
                    tasks.append(drained)
                    timeout = getattr(global_args, "prefill_timeout_seconds", _DEFAULT_PREFILL_TIMEOUT_SECONDS)
                    await asyncio.wait((next_chunk, drained), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await chunks.aclose()


class ServerState:
    def __init__(self, host, port, timeout):
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}/v1"
        try:
            ip = ipaddress.ip_address(self.host)
            if isinstance(ip, ipaddress.IPv6Address):
                self.url = f"http://[{host}]:{port}/v1"
        except Exception:
            pass
        self.client = httpx.AsyncClient(
            timeout=timeout,
            base_url=self.url,
            limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
        )
        self.active_tokens = 0
        self.active_kv_cache = 0
        self.active_requests = 0
        self.aborted_requests = set()


class ProxyState:
    def __init__(
        self,
        prefiller_instances,
        decoder_instances,
        encoder_instances=None,
        pd_instances=None,
        upstream_timeout: float = _DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
    ):
        self.prefillers = [ServerState(h, p, upstream_timeout) for h, p in prefiller_instances]
        self.decoders = [ServerState(h, p, upstream_timeout) for h, p in decoder_instances]
        self.encoders = [ServerState(h, p, upstream_timeout) for h, p in (encoder_instances or [])]
        self.pds = [ServerState(h, p, upstream_timeout) for h, p in (pd_instances or [])]

        self.req_to_prefiller = {}
        self.req_id_lock = asyncio.Lock()

        self.prefiller_heap = [(0, i, server) for i, server in enumerate(self.prefillers)]
        self.decoder_heap = [(0, i, server) for i, server in enumerate(self.decoders)]
        self.encoder_heap = [(0, i, server) for i, server in enumerate(self.encoders)]
        self.pd_heap = [(0, i, server) for i, server in enumerate(self.pds)]

        heapq.heapify(self.prefiller_heap)
        heapq.heapify(self.decoder_heap)
        heapq.heapify(self.encoder_heap)
        heapq.heapify(self.pd_heap)

        self.req_id_future = {}
        self.prefill_tasks: set[asyncio.Task[None]] = set()
        self.req_data_dict: dict[str, PendingPrefill] = {}

    def _update_pd_priority(self, server_idx: int):
        server = self.pds[server_idx]
        priority = server.active_tokens + server.active_kv_cache * 0.3
        self.pd_heap = [(p, i, s) for p, i, s in self.pd_heap if i != server_idx]
        heapq.heappush(self.pd_heap, (priority, server_idx, server))  # type: ignore[misc]

    def _update_prefiller_priority(self, server_idx: int):
        server = self.prefillers[server_idx]
        priority = server.active_tokens + server.active_kv_cache * 0.3
        self.prefiller_heap = [(p, i, s) for p, i, s in self.prefiller_heap if i != server_idx]
        heapq.heappush(self.prefiller_heap, (priority, server_idx, server))  # type: ignore[misc]

    def _update_decoder_priority(self, server_idx: int):
        server = self.decoders[server_idx]
        priority = server.active_tokens
        self.decoder_heap = [(p, i, s) for p, i, s in self.decoder_heap if i != server_idx]
        heapq.heappush(self.decoder_heap, (priority, server_idx, server))

    def _update_encoder_priority(self, server_idx: int):
        server = self.encoders[server_idx]
        priority = server.active_tokens
        self.encoder_heap = [(p, i, s) for p, i, s in self.encoder_heap if i != server_idx]
        heapq.heappush(self.encoder_heap, (priority, server_idx, server))

    def abort_pd_request(self, server_idx: int, request_id):
        self.pds[server_idx].aborted_requests.add(request_id)

    def acquire_aborted_pd_requests(self, server_idx: int):
        aborted_requests = self.pds[server_idx].aborted_requests.copy()
        self.pds[server_idx].aborted_requests.clear()
        return aborted_requests

    def abort_prefiller_request(self, server_idx: int, request_id):
        self.prefillers[server_idx].aborted_requests.add(request_id)

    def acquire_aborted_prefiller_requests(self, server_idx: int):
        aborted_requests = self.prefillers[server_idx].aborted_requests.copy()
        self.prefillers[server_idx].aborted_requests.clear()
        return aborted_requests

    async def next_req_id(self):
        async with self.req_id_lock:
            return str(uuid.uuid4())

    def select_pd(self, token_count):
        if not self.pd_heap:
            raise RuntimeError("No pd servers available")
        priority, chosen, server = heapq.heappop(self.pd_heap)
        self.pds[chosen].active_tokens += token_count
        self.pds[chosen].active_kv_cache += token_count
        self._update_pd_priority(chosen)
        return chosen

    def release_pd(self, idx, token_count):
        self.pds[idx].active_tokens -= token_count
        self.pds[idx].active_kv_cache -= token_count
        self._update_pd_priority(idx)

    def select_prefiller(self, token_count):
        if not self.prefiller_heap:
            raise RuntimeError("No prefiller servers available")
        priority, chosen, server = heapq.heappop(self.prefiller_heap)
        self.prefillers[chosen].active_tokens += token_count
        self.prefillers[chosen].active_kv_cache += token_count
        self._update_prefiller_priority(chosen)
        return chosen

    def release_prefiller(self, idx, token_count):
        self.prefillers[idx].active_tokens -= token_count
        self._update_prefiller_priority(idx)

    def release_prefiller_kv(self, idx, token_count):
        if self.prefillers[idx].active_kv_cache > 0:
            self.prefillers[idx].active_kv_cache -= token_count
        self._update_prefiller_priority(idx)

    def select_decoder(self, token_count):
        if not self.decoder_heap:
            raise RuntimeError("No decoder servers available")
        priority, chosen, server = heapq.heappop(self.decoder_heap)
        self.decoders[chosen].active_tokens += token_count
        self._update_decoder_priority(chosen)
        return chosen

    def release_decoder(self, idx, token_count):
        self.decoders[idx].active_tokens -= token_count
        self._update_decoder_priority(idx)

    def select_encoder(self, token_count):
        if not self.encoder_heap:
            raise RuntimeError("No encoder servers available")
        priority, chosen, server = heapq.heappop(self.encoder_heap)
        self.encoders[chosen].active_tokens += token_count
        self._update_encoder_priority(chosen)
        return chosen

    def release_encoder(self, idx, token_count):
        self.encoders[idx].active_tokens -= token_count
        self._update_encoder_priority(idx)

    def calculate_prefill_scores(self, text_length: int) -> float:
        length_score = text_length / 4.0
        input_score = length_score * 0.0345 + 120.0745
        return input_score

    def calculate_decode_scores(self, request_length: int) -> float:
        return request_length


proxy_state = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[])
    parser.add_argument("--encoder-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--encoder-ports", type=int, nargs="+", default=[])
    parser.add_argument("--pd-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--pd-ports", type=int, nargs="+", default=[])
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests")
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    parser.add_argument(
        "--prefill-timeout-seconds",
        type=float,
        default=_DEFAULT_PREFILL_TIMEOUT_SECONDS,
        help="Positive total timeout for a prefill dispatch, including retries (seconds)",
    )
    parser.add_argument(
        "--upstream-timeout-seconds",
        type=float,
        default=_DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
        help="Maximum inactivity per backend HTTP operation, including reads between stream chunks (seconds)",
    )
    parser.add_argument(
        "--local-image-root",
        type=Path,
        default=Path.cwd(),
        help="Root directory that request-supplied file:// image URLs must resolve inside",
    )
    args = parser.parse_args()
    if args.max_retries < 1:
        parser.error("--max-retries must be at least 1")
    if not math.isfinite(args.prefill_timeout_seconds) or args.prefill_timeout_seconds <= 0:
        parser.error("--prefill-timeout-seconds must be finite and greater than 0")
    if not math.isfinite(args.upstream_timeout_seconds) or args.upstream_timeout_seconds <= 0:
        parser.error("--upstream-timeout-seconds must be finite and greater than 0")
    if not math.isfinite(args.retry_delay) or args.retry_delay < 0:
        parser.error("--retry-delay must be finite and non-negative")
    if len(args.pd_hosts) != len(args.pd_ports):
        raise ValueError("Number of pd hosts must match number of pd ports")
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    if len(args.encoder_hosts) != len(args.encoder_ports):
        raise ValueError("Number of encoder hosts must match number of encoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    args.encoder_instances = list(zip(args.encoder_hosts, args.encoder_ports))
    args.pd_instances = list(zip(args.pd_hosts, args.pd_ports))
    return args


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proxy_state
    proxy_state = ProxyState(
        global_args.prefiller_instances,
        global_args.decoder_instances,
        global_args.encoder_instances,
        global_args.pd_instances,
        upstream_timeout=global_args.upstream_timeout_seconds,
    )
    logger.info(
        "Initialized %d encoders, %d prefillers, %d decoders and %d PD clients",
        len(proxy_state.encoders),
        len(proxy_state.prefillers),
        len(proxy_state.decoders),
        len(proxy_state.pds),
    )
    try:
        yield
    finally:
        for task in proxy_state.prefill_tasks:
            task.cancel()
        await asyncio.gather(*proxy_state.prefill_tasks, return_exceptions=True)
        for servers in (proxy_state.encoders, proxy_state.prefillers, proxy_state.decoders, proxy_state.pds):
            for server in servers:
                await server.client.aclose()


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        # Cache the complete body before the disconnect listener reads ASGI events.
        await request.body()
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        tasks = (handler_task, cancellation_task)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if handler_task in done:
                return handler_task.result()
            return None
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return wrapper


app = FastAPI(lifespan=lifespan)


async def send_request_to_encode_service(
    client: httpx.AsyncClient,
    encoder_id: int,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    encoder_req = req_data.copy()
    encoder_req["stream"] = False
    encoder_req["max_tokens"] = 1
    encoder_req["min_tokens"] = 1
    if "max_completion_tokens" in encoder_req:
        encoder_req["max_completion_tokens"] = 1
    if "stream_options" in encoder_req:
        del encoder_req["stream_options"]
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=encoder_req, headers=headers)
            response.raise_for_status()
            return response
        except _BEFORE_DISPATCH_ERRORS as exc:
            if attempt == max_retries:
                raise
            logger.warning("Attempt %s could not connect to %s: %s", attempt, endpoint, exc)
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def stream_service_response_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
    *,
    consumes_cache: bool = False,
):
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    for attempt in range(1, max_retries + 1):
        sent = False
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    sent = True
                    yield chunk
                return
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            if (
                sent
                or attempt == max_retries
                or (isinstance(exc, httpx.HTTPStatusError) and exc.response.is_client_error)
                or (consumes_cache and not isinstance(exc, _BEFORE_DISPATCH_ERRORS))
            ):
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


def fast_get_hw(b64_str):
    img_bytes = base64.b64decode(b64_str.split(",")[1])
    img = Image.open(io.BytesIO(img_bytes))
    return img.width, img.height


SOF_MARKERS = {
    0xC0,
    0xC1,
    0xC2,
    0xC3,
    0xC5,
    0xC6,
    0xC7,
    0xC9,
    0xCA,
    0xCB,
    0xCD,
    0xCE,
    0xCF,
}


def parse_jpeg_size(data: bytes):
    idx = 0
    length = len(data)

    if length < 2 or data[0:2] != b"\xff\xd8":
        raise ValueError("Not a JPEG")

    idx = 2
    while idx + 9 < length:
        if data[idx] != 0xFF:
            idx += 1
            continue

        marker = data[idx + 1]

        # 跳过填充字节
        if marker == 0xFF:
            idx += 1
            continue

        if marker in SOF_MARKERS:
            h = (data[idx + 5] << 8) | data[idx + 6]
            w = (data[idx + 7] << 8) | data[idx + 8]
            return w, h

        if marker in (0xD9, 0xDA):
            break

        if idx + 3 >= length:
            break

        seg_len = (data[idx + 2] << 8) | data[idx + 3]
        if seg_len < 2:
            break

        idx += 2 + seg_len

    raise ValueError("JPEG SOF marker not found")


def parse_png_size(data: bytes):
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    return w, h


def get_hw_from_local(path: str, image_root: Path | None = None):
    """Probe image dimensions for a request-supplied local file:// image.

    The URL is validated, never rewritten: it must be a local file URL whose
    path resolves, after os.path.realpath (which collapses ".." and follows
    symlinks), inside ``image_root`` - the --local-image-root CLI flag,
    defaulting to the directory the proxy was started from - and the same
    validated path is the one opened. Request-controlled strings therefore
    never reach open() unvalidated: no traversal, no symlink escape, and no
    basename-collision mismatch against a same-named file elsewhere in the
    root.
    """
    root = os.path.realpath(image_root if image_root is not None else Path.cwd())
    if not path.startswith("file://"):
        raise ValueError("only file:// image URLs are supported for local image size probing")

    parsed = urllib.parse.urlsplit(path)
    if parsed.netloc not in ("", "localhost"):
        raise ValueError(f"unsupported file:// URL {path!r}: use file:///<path inside {root}>")

    requested = urllib.parse.unquote(parsed.path)
    if not requested:
        raise ValueError(f"file:// URL {path!r} carries no image path")
    fullpath = os.path.realpath(requested)
    if not fullpath.startswith(root + os.sep):
        raise ValueError(f"image_url must resolve inside {root}")
    if not os.path.isfile(fullpath):
        raise ValueError(f"image_url does not name an existing file inside {root}")

    with open(fullpath, "rb") as f:
        data = f.read(65536)

    if data.startswith(b"\x89PNG"):
        return parse_png_size(data)
    return parse_jpeg_size(data)


def calculate_messages_size(ori_req_data, ori_req_body, image_root: Path | None = None):
    messages = ori_req_data.get("messages", [])
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="messages must be a list")
    prompt = ori_req_data.get("prompt") or ""
    if not isinstance(prompt, (str, list)):
        raise HTTPException(status_code=400, detail="Invalid prompt")
    stats = {
        "text_char_count": len(prompt),
        "mul_token": 0,
    }
    for msg in messages:
        if not isinstance(msg, dict):
            raise HTTPException(status_code=400, detail="Each message must be an object")
        content = msg.get("content")
        if content is None:
            continue
        if isinstance(content, str):
            stats["text_char_count"] += len(content)
            continue
        if not isinstance(content, list):
            raise HTTPException(status_code=400, detail="Invalid message content")

        for content_item in content:
            if isinstance(content_item, str):
                stats["text_char_count"] += len(content_item)
                continue
            if not isinstance(content_item, dict) or not isinstance(content_item.get("type", ""), str):
                raise HTTPException(status_code=400, detail="Invalid message content part")
            content_type = content_item.get("type")
            if content_type == "text":
                text = content_item.get("text", "")
                if not isinstance(text, str):
                    raise HTTPException(status_code=400, detail="Invalid text input")
                stats["text_char_count"] += len(text)

            elif content_type == "image_url" or (content_type is None and "image_url" in content_item):
                image = content_item.get("image_url")
                img_url = image.get("url") if isinstance(image, dict) else image
                if not isinstance(img_url, str) or not img_url:
                    raise HTTPException(status_code=400, detail="Invalid image input")
                if img_url.startswith(("http://", "https://")):
                    # Let the backend fetch remote images. A nonzero estimate routes them through E.
                    stats["mul_token"] += 1
                    continue
                try:
                    if img_url.startswith("data:image"):
                        h, w = fast_get_hw(img_url)
                    else:
                        w, h = get_hw_from_local(img_url, image_root=image_root)
                except (OSError, ValueError, IndexError) as exc:
                    raise HTTPException(status_code=400, detail="Invalid image input") from exc
                stats["mul_token"] += math.ceil(h / 32) * math.ceil(w / 32)
            elif content_type == "video_url":
                stats["mul_token"] += len(ori_req_body) * 32
    return stats


def get_api_request_id(api, req_id):
    if api == "/completions":
        return "cmpl-" + req_id + "-0"
    elif api == "/chat/completions":
        return "chatcmpl-" + req_id


def get_origin_request_id(api, req_id):
    if api == "/completions":
        return req_id.replace("cmpl-", "")[:-2]
    elif api == "/chat/completions":
        return req_id.replace("chatcmpl-", "")


async def non_stream_retry_wrap(forward_func, max_retries: int = 3, delay: float = 0.001):
    last_exc = None
    for attempt in range(max_retries):
        try:
            result = await forward_func()
            return result
        except Exception as e:
            if isinstance(e, HTTPException) and e.status_code < 500:
                raise
            last_exc = e
            logger.warning(
                "attempt %s / %s failed retrying... ",
                attempt + 1,
                max_retries,
            )
            await asyncio.sleep(delay * (attempt + 1))
    raise RuntimeError(f"all {max_retries} retries failed.") from last_exc


def _validate_single_handoff(api: str, payload: dict) -> None:
    # One pending prefill allocation is keyed by the parent request ID. Beam search,
    # parallel sampling and prompt batches produce distinct child callback IDs.
    if payload.get("n") not in (None, 1) or payload.get("use_beam_search"):
        raise HTTPException(status_code=400, detail="Separate P and D require n=1 and no beam search")
    if api == "/completions":
        prompt = payload.get("prompt")
        embeds = payload.get("prompt_embeds")
        batched = isinstance(prompt, list) and len(prompt) > 1 and not all(isinstance(t, int) for t in prompt)
        if batched or (isinstance(embeds, list) and len(embeds) > 1) or (prompt and embeds):
            raise HTTPException(status_code=400, detail="Separate P and D require a single prompt")


async def _read_json_object(request: Request) -> dict:
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return payload


async def _handle_completions(api: str, request: Request):
    req_data = await _read_json_object(request)
    if not proxy_state.pds:
        _validate_single_handoff(api, req_data)
    req_body = await request.body()
    request_id = await proxy_state.next_req_id()
    stats = calculate_messages_size(req_data, req_body, image_root=getattr(global_args, "local_image_root", None))
    encoder_score = stats["mul_token"]
    token_score = encoder_score + stats["text_char_count"]

    if encoder_score and proxy_state.encoders:
        encoder_idx = proxy_state.select_encoder(encoder_score)
        try:
            await send_request_to_encode_service(
                proxy_state.encoders[encoder_idx].client,
                encoder_idx,
                api,
                req_data,
                request_id,
                max_retries=global_args.max_retries,
                base_delay=global_args.retry_delay,
            )
        except httpx.HTTPError as exc:
            raise _upstream_http_error("encode", exc) from exc
        finally:
            proxy_state.release_encoder(encoder_idx, encoder_score)

    async def generate_stream():
        pending = None
        if proxy_state.pds:
            idx = proxy_state.select_pd(token_score)
            client = proxy_state.pds[idx].client
            payload = req_data
        else:
            decoder_score = proxy_state.calculate_decode_scores(token_score)
            idx = proxy_state.select_decoder(decoder_score)
            client = proxy_state.decoders[idx].client
            request_id_api = get_api_request_id(api, request_id)
            pending = PendingPrefill(req_data, token_score, api)
            proxy_state.req_data_dict[request_id_api] = pending
            payload = {
                **req_data,
                "kv_transfer_params": {
                    "do_remote_decode": False,
                    "do_remote_prefill": True,
                    "metaserver": f"http://{global_args.host}:{global_args.port}/v1/metaserver",
                },
            }
        try:
            chunks = stream_service_response_with_retry(
                client,
                api,
                payload,
                request_id,
                global_args.max_retries,
                global_args.retry_delay,
                consumes_cache=not proxy_state.pds or bool(encoder_score and proxy_state.encoders),
            )
            async with aclosing(_watch_prefill_failure(chunks, pending)) as watched:
                async for chunk in watched:
                    yield chunk
        finally:
            if proxy_state.pds:
                proxy_state.release_pd(idx, token_score)
            else:
                proxy_state.req_data_dict.pop(request_id_api)
                proxy_state.release_decoder(idx, decoder_score)

    return _UpstreamStreamingResponse(
        generate_stream(), media_type="text/event-stream" if req_data.get("stream") else "application/json"
    )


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
        "encode_instances": len(proxy_state.encoders),
        "prefill_instances": len(proxy_state.prefillers),
        "decode_instances": len(proxy_state.decoders),
        "pd_instances": len(proxy_state.pds),
    }


async def send_request_to_service(
    client: httpx.AsyncClient,
    prefiller_id: int,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    req_data = req_data.copy()
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    req_data["min_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=req_data, headers=headers)
            response.raise_for_status()
            if request_id in proxy_state.req_id_future:
                result_future = proxy_state.req_id_future[request_id]
                result_future.set_result(response.json()["kv_transfer_params"])
            return
        except _BEFORE_DISPATCH_ERRORS as exc:
            if attempt == max_retries:
                raise
            logger.warning("Attempt %s could not connect to %s: %s", attempt, endpoint, exc)
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def _dispatch_prefill(pending: PendingPrefill, params: dict) -> None:
    prefiller_idx = proxy_state.select_prefiller(pending.token_score)
    try:
        with anyio.fail_after(getattr(global_args, "prefill_timeout_seconds", _DEFAULT_PREFILL_TIMEOUT_SECONDS)):
            await send_request_to_service(
                proxy_state.prefillers[prefiller_idx].client,
                prefiller_idx,
                pending.api,
                {**pending.payload, "kv_transfer_params": params},
                get_origin_request_id(pending.api, params["request_id"]),
                max_retries=global_args.max_retries,
                base_delay=global_args.retry_delay,
            )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Timed out waiting for the prefill stage") from exc
    except httpx.HTTPError as exc:
        raise _upstream_http_error("prefill", exc) from exc
    finally:
        proxy_state.release_prefiller(prefiller_idx, pending.token_score)
        proxy_state.release_prefiller_kv(prefiller_idx, pending.token_score)


@app.post("/v1/metaserver")
async def metaserver(request: Request):
    params = await _read_json_object(request)
    request_id = params.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise HTTPException(status_code=400, detail="request_id must be a non-empty string")
    pending = proxy_state.req_data_dict.get(request_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="No active decode request for this callback")
    # Bind the allocation before the first await so concurrent callbacks share one P request.
    if pending.dispatch is None:
        pending.transfer_params = params
        pending.dispatch = asyncio.create_task(_dispatch_prefill(pending, params))
        # Client disconnects must not turn an already accepted P callback into a D engine failure.
        proxy_state.prefill_tasks.add(pending.dispatch)
        pending.dispatch.add_done_callback(proxy_state.prefill_tasks.discard)
        pending.dispatch.add_done_callback(pending.record_result)
    elif pending.transfer_params != params:
        raise HTTPException(status_code=409, detail="Conflicting KV transfer parameters for the active decode request")
    await asyncio.shield(pending.dispatch)


######################################     profile     ######################################


async def _forward_profile(
    service_name: str, idx: int, client, host: str, port: int, endpoint: str, req_data: dict, headers: dict
):
    """Forward profiling request to one service and return raw response or error."""
    url = f"http://{host}:{port}{endpoint}"
    try:
        resp = await client.post(url, json=req_data, headers=headers, timeout=10.0)
        resp.raise_for_status()
        # 直接返回 httpx.Response，保持原始格式
        return service_name, idx, {"status_code": resp.status_code, "body": resp.text}
    except Exception as e:
        return service_name, idx, {"error": str(e)}


@app.post("/start_profile")
async def start_profile(request: Request):
    """
    Forward the /start_profile request to all encoder, prefiller, and decoder services (concurrently).
    """
    try:
        try:
            req_data = await request.json()
        except Exception as e:
            print(f"Error in stop_profile while waiting request data: {e}")
            req_data = {}

        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        tasks = []

        # encoder
        for idx, encoder in enumerate(proxy_state.encoders):
            tasks.append(
                _forward_profile(
                    "encoder", idx, encoder.client, encoder.host, encoder.port, "/start_profile", req_data, headers
                )
            )

        # prefiller
        for idx, prefill in enumerate(proxy_state.prefillers):
            tasks.append(
                _forward_profile(
                    "prefill", idx, prefill.client, prefill.host, prefill.port, "/start_profile", req_data, headers
                )
            )

        # decoder
        for idx, decoder in enumerate(proxy_state.decoders):
            tasks.append(
                _forward_profile(
                    "decoder", idx, decoder.client, decoder.host, decoder.port, "/start_profile", req_data, headers
                )
            )

        # pds
        for idx, pd in enumerate(proxy_state.pds):
            tasks.append(_forward_profile("pds", idx, pd.client, pd.host, pd.port, "/start_profile", req_data, headers))

        results_list = await asyncio.gather(*tasks)
        results = {f"{name}_{idx}": res for name, idx, res in results_list}

        return JSONResponse(content={"status": "done", "results": results}, status_code=200)

    except Exception as e:
        # Log details server-side only: the exception text can carry
        # request-controlled data and must not be echoed to the client.
        print(f"Error in start_profile: {e}")
        return JSONResponse(content={"error": "internal error while forwarding profile request"}, status_code=500)


@app.post("/stop_profile")
async def stop_profile(request: Request):
    """
    Forward the /stop_profile request to all encoder, prefiller, and decoder services (concurrently).
    """
    try:
        try:
            req_data = await request.json()
        except Exception as e:
            print(f"Error in stop_profile while waiting request data: {e}")
            req_data = {}

        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        tasks = []

        # encoder
        for idx, encoder in enumerate(proxy_state.encoders):
            tasks.append(
                _forward_profile(
                    "encoder", idx, encoder.client, encoder.host, encoder.port, "/stop_profile", req_data, headers
                )
            )

        # prefiller
        for idx, prefill in enumerate(proxy_state.prefillers):
            tasks.append(
                _forward_profile(
                    "prefill", idx, prefill.client, prefill.host, prefill.port, "/stop_profile", req_data, headers
                )
            )

        # decoder
        for idx, decoder in enumerate(proxy_state.decoders):
            tasks.append(
                _forward_profile(
                    "decoder", idx, decoder.client, decoder.host, decoder.port, "/stop_profile", req_data, headers
                )
            )

        # pds
        for idx, pd in enumerate(proxy_state.pds):
            tasks.append(_forward_profile("pds", idx, pd.client, pd.host, pd.port, "/stop_profile", req_data, headers))

        results_list = await asyncio.gather(*tasks)
        results = {f"{name}_{idx}": res for name, idx, res in results_list}

        return JSONResponse(content={"status": "done", "results": results}, status_code=200)

    except Exception as e:
        # Log details server-side only: the exception text can carry
        # request-controlled data and must not be echoed to the client.
        print(f"Error in stop_profile: {e}")
        return JSONResponse(content={"error": "internal error while forwarding profile request"}, status_code=500)


if __name__ == "__main__":
    global global_args
    global_args = parse_args()
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port, timeout_graceful_shutdown=30)
