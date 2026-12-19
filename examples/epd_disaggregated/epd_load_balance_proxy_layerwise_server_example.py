# Adapted from https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py

# SPDX-License-Identifier: Apache-2.0
"""Load-balance OpenAI completions across E+PD or layerwise E+P+D servers.

See epd_disaggregated_guide.md in this directory for startup commands,
health checks and example requests. Keep ../epd_layerwise_protocol.py alongside
the example directory when copying this script. For shared file:// images,
set --local-image-root on the proxy and --allowed-local-media-path on every
vLLM server to the same read-only directory.
"""

import argparse
import asyncio
import base64
import functools
import io
import math
import os
import sys
import urllib.parse
import uuid
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image
from vllm.logger import init_logger

if __package__:
    from examples import epd_layerwise_protocol as epd_protocol
else:
    # Also support running the example by path from outside the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import epd_layerwise_protocol as epd_protocol

logger = init_logger(__name__)

# Add uvloop for faster event loop if available
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


# These failures occur before HTTPX can send the POST to the model server.
_BEFORE_DISPATCH_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_POSSIBLE_DISPATCH_ERRORS = (
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.WriteError,
    httpx.WriteTimeout,
    httpx.RemoteProtocolError,
)
_DEFAULT_PREFILL_TIMEOUT_SECONDS = 300.0
_DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 600.0
_PROFILE_TIMEOUT_SECONDS = 10.0
_KV_CACHE_WEIGHT = 0.3


@dataclass
class PendingPrefill:
    payload: dict
    token_score: int
    api: str
    transfer_params: dict | None = None
    dispatch: asyncio.Task[None] | None = None
    failed: asyncio.Event = field(default_factory=asyncio.Event)
    handoff_complete: asyncio.Event = field(default_factory=asyncio.Event)
    error: BaseException | None = None
    decode_interrupted: bool = False
    callback_expiry: asyncio.TimerHandle | None = None

    async def observe_decode(self, events: epd_protocol.SSEBuffer | None) -> None:
        """Only a validated D result establishes a cache hit without a P callback."""
        if events is not None and not events.has_choices:
            return
        if self.dispatch is None:
            self.handoff_complete.set()
        elif events is None or events.choices_finished:
            # An accepted P dispatch must succeed before committing a terminal result.
            await asyncio.shield(self.dispatch)

    def record_result(self, task: asyncio.Task[None]) -> None:
        self.handoff_complete.set()
        if not task.cancelled():
            self.error = task.exception()
            if self.error is not None:
                self.failed.set()


def _upstream_http_error(stage: str, exc: BaseException, *, dispatched: bool = False) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    error = (
        epd_protocol.InvalidStageResponse if dispatched or isinstance(exc, _POSSIBLE_DISPATCH_ERRORS) else HTTPException
    )
    if isinstance(exc, httpx.TimeoutException):
        return error(status_code=504, detail=f"Timed out waiting for the {stage} stage")
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return error(
            status_code=status if 400 <= status < 600 else 502,
            detail=f"The {stage} stage rejected the request",
        )
    if isinstance(exc, httpx.RequestError):
        return error(status_code=502, detail=f"Could not complete the {stage} request")
    return HTTPException(status_code=500, detail=f"The {stage} stage failed")


class _UpstreamStreamingResponse(epd_protocol.DecodeStreamingResponse):
    def __init__(self, *args, disconnected: asyncio.Event, **kwargs):
        super().__init__(*args, **kwargs)
        self._disconnect_event = disconnected

    async def listen_for_disconnect(self, receive) -> None:
        await super().listen_for_disconnect(receive)
        # An independent D read can run before the cancelled response task resumes.
        self._disconnect_event.set()

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette can stop while the generator is suspended at a yield.
            # Shield cleanup from its disconnect cancellation scope.
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


async def _drain_decode(chunks, next_chunk, pending: PendingPrefill) -> None:
    # The previous read may still be in progress when the client leaves.
    while not pending.handoff_complete.is_set():
        try:
            await (next_chunk if next_chunk is not None else anext(chunks))
        except StopAsyncIteration:
            return
        next_chunk = None


async def _watch_prefill_failure(chunks, pending: PendingPrefill | None, disconnected: asyncio.Event):
    """Stop D's HTTP request as soon as its associated P dispatch fails."""
    failed = asyncio.create_task(pending.failed.wait()) if pending is not None else None
    next_chunk = None
    drain_tasks = []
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
            next_chunk = None
            yield chunk
    except (asyncio.CancelledError, GeneratorExit):
        disconnected.set()
        if pending is not None and not pending.handoff_complete.is_set():
            # Keep the route until P completes, D produces output or the
            # deadline expires. Never wait for the rest of a cached response.
            with anyio.CancelScope(shield=True):
                drain_tasks = [
                    asyncio.create_task(pending.handoff_complete.wait()),
                    asyncio.create_task(_drain_decode(chunks, next_chunk, pending)),
                ]
                timeout = getattr(global_args, "prefill_timeout_seconds", _DEFAULT_PREFILL_TIMEOUT_SECONDS)
                await asyncio.wait(drain_tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        raise
    finally:
        with anyio.CancelScope(shield=True):
            cleanup = [task for task in (next_chunk, failed, *drain_tasks) if task is not None]
            for task in cleanup:
                task.cancel()
            await asyncio.gather(*cleanup, return_exceptions=True)
            await chunks.aclose()


class ServerState:
    def __init__(self, host, port, timeout):
        self.url = httpx.URL(scheme="http", host=host, port=port, path="/v1")
        self.client = httpx.AsyncClient(
            timeout=timeout,
            base_url=self.url,
            limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
        )
        self.active_tokens = 0
        self.active_kv_cache = 0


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

        self.draining = False
        self.prefill_tasks: set[asyncio.Task[None]] = set()
        self.req_data_dict: dict[str, PendingPrefill] = {}

    def finish_decode(self, request_id: str) -> None:
        pending = self.req_data_dict.get(request_id)
        if pending is None:
            return
        if not pending.decode_interrupted or pending.handoff_complete.is_set():
            del self.req_data_dict[request_id]
        elif pending.dispatch is None:
            # D may already own blocks while its callback waits for a slot.
            # Return the HTTP error now and bound the wait for that callback.
            timeout = getattr(global_args, "prefill_timeout_seconds", _DEFAULT_PREFILL_TIMEOUT_SECONDS)
            pending.callback_expiry = asyncio.get_running_loop().call_later(
                timeout, self.req_data_dict.pop, request_id, None
            )

    @staticmethod
    def _select_server(servers: list[ServerState], stage: str, token_count: int, *, track_kv: bool = False) -> int:
        if not servers:
            raise RuntimeError(f"No {stage} servers available")

        def priority(idx: int) -> float:
            server = servers[idx]
            if track_kv:
                return server.active_tokens + _KV_CACHE_WEIGHT * server.active_kv_cache
            return server.active_tokens

        # Read live counters in configuration order. Selection and reservation
        # run without an await, so concurrent requests see the updated load.
        idx = min(range(len(servers)), key=priority)
        servers[idx].active_tokens += token_count
        if track_kv:
            servers[idx].active_kv_cache += token_count
        return idx

    def select_pd(self, token_count):
        return self._select_server(self.pds, "pd", token_count, track_kv=True)

    def release_pd(self, idx, token_count):
        self.pds[idx].active_tokens -= token_count
        self.pds[idx].active_kv_cache -= token_count

    def select_prefiller(self, token_count):
        return self._select_server(self.prefillers, "prefiller", token_count, track_kv=True)

    def release_prefiller(self, idx, token_count):
        self.prefillers[idx].active_tokens -= token_count

    def release_prefiller_kv(self, idx, token_count):
        if self.prefillers[idx].active_kv_cache > 0:
            self.prefillers[idx].active_kv_cache -= token_count

    def select_decoder(self, token_count):
        return self._select_server(self.decoders, "decoder", token_count)

    def release_decoder(self, idx, token_count):
        self.decoders[idx].active_tokens -= token_count

    def select_encoder(self, token_count):
        return self._select_server(self.encoders, "encoder", token_count)

    def release_encoder(self, idx, token_count):
        self.encoders[idx].active_tokens -= token_count


proxy_state = None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    parser.add_argument("--max-retries", type=int, default=3, help="HTTP attempts including the first request")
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
    if not args.pd_hosts and not (args.prefiller_hosts and args.decoder_hosts):
        parser.error("Configure --pd-hosts or both --prefiller-hosts and --decoder-hosts")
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
    print(
        f"Initialized {len(proxy_state.encoders)} encode clients, {len(proxy_state.prefillers)} prefill clients "
        f"and {len(proxy_state.decoders)} decode clients, {len(proxy_state.pds)} pd clients."
    )
    try:
        yield
    finally:
        for pending in proxy_state.req_data_dict.values():
            if pending.callback_expiry is not None:
                pending.callback_expiry.cancel()
        proxy_state.req_data_dict.clear()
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
            # E and the disconnect can complete together. Returning the response
            # would start a new D allocation for a client that already left.
            if cancellation_task in done:
                cancellation_task.result()
                raise HTTPException(status_code=499, detail="Client disconnected")
            return handler_task.result()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return wrapper


app = FastAPI(lifespan=lifespan)


def _request_headers(request_id: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
    if request_id is not None:
        headers["X-Request-Id"] = request_id
    return headers


async def _admission_rejected(response: httpx.Response) -> bool:
    """Recognize the explicit 503 responses from AsyncLLM.check_admission."""
    if response.status_code != 503:
        return False
    try:
        with anyio.fail_after(1):
            return epd_protocol.is_admission_rejection(await response.aread())
    except (httpx.RequestError, TimeoutError):
        return False


async def _post_one_token_request(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int,
    base_delay: float,
    *,
    prefill: bool = False,
) -> None:
    payload = epd_protocol.one_token_request(req_data, min_tokens=1 if prefill else 0)
    headers = _request_headers(request_id)
    attempt = 1
    while True:
        response_started = False
        try:
            # A lost diagnostic body must not mask an HTTP error. On success,
            # wait for the complete handoff response before advancing.
            async with client.stream("POST", endpoint, json=payload, headers=headers) as response:
                response_started = True
                if not prefill or attempt >= max_retries or not await _admission_rejected(response):
                    response.raise_for_status()
                    body = await response.aread()
                    if prefill or response.status_code != 204 or body:
                        epd_protocol.parse_stage_response(
                            "prefill" if prefill else "encode", body, _response_id(endpoint, request_id), payload
                        )
                    return
                logger.warning("Prefill rejected before admission (request_id=%s, attempt=%d)", request_id, attempt)
        except httpx.RequestError as exc:
            if response_started:
                raise _upstream_http_error("prefill" if prefill else "encode", exc, dispatched=True) from exc
            if not isinstance(exc, _BEFORE_DISPATCH_ERRORS) or attempt >= max_retries:
                raise
            logger.warning("Attempt %s could not connect to %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
        attempt += 1


async def stream_service_response_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
    *,
    consumes_cache: bool = False,
    disconnected: asyncio.Event | None = None,
    pending: PendingPrefill | None = None,
):
    headers = _request_headers(request_id)
    expected_id = _response_id(endpoint, request_id)
    for attempt in range(1, max_retries + 1):
        # Drain a POST that may already own KV, but never start another one.
        if disconnected is not None and disconnected.is_set():
            return
        accepted = False
        rejected = False
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                if consumes_cache and response.status_code == 503:
                    # A rejected D request has no allocation and cannot call P.
                    rejected = await _admission_rejected(response)
                response.raise_for_status()
                accepted = True
                # Both the live response and the disconnect drain read this iterator.
                # Validate here so neither path treats partial data as a cache hit.
                events = epd_protocol.SSEBuffer(req_data, expected_id) if req_data.get("stream") else None
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if events is None:
                        body.extend(chunk)
                        continue
                    for ready in events.feed(chunk):
                        if pending is not None:
                            await pending.observe_decode(events)
                        yield ready
                if events is not None:
                    final = events.finish()
                else:
                    final = bytes(body)
                    epd_protocol.parse_stage_response("decode", final, expected_id, req_data)
                if final:
                    if pending is not None:
                        await pending.observe_decode(events)
                    yield final
                return
        except epd_protocol.InvalidStageResponse:
            if pending is not None:
                pending.decode_interrupted = True
            raise
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            gateway_failure = isinstance(exc, httpx.HTTPStatusError) and exc.response.is_server_error and not rejected
            if (
                accepted
                or (consumes_cache and gateway_failure)
                or (pending is not None and isinstance(exc, _POSSIBLE_DISPATCH_ERRORS))
            ):
                # This read may also run in the disconnect drain task.
                if pending is not None:
                    pending.decode_interrupted = True
                raise _upstream_http_error("decode", exc, dispatched=True) from exc
            if (
                attempt == max_retries
                or (isinstance(exc, httpx.HTTPStatusError) and exc.response.is_client_error)
                or (consumes_cache and not isinstance(exc, _BEFORE_DISPATCH_ERRORS))
            ):
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
            delay = base_delay * (2 ** (attempt - 1))
            if disconnected is None:
                await asyncio.sleep(delay)
            else:
                with anyio.move_on_after(delay):
                    await disconnected.wait()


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


def _media_cost(kind: str, part: dict, request_size: int, image_root: Path | None, combined_pd: bool) -> int:
    data = epd_protocol.media_data(kind, part, combined_pd=combined_pd)
    if data is None:
        return 1
    if kind == "video_url":
        return max(1, request_size * 32)
    if kind != "image_url":
        return 1
    if not isinstance(data, str):
        raise HTTPException(status_code=400, detail="Invalid image input")
    if data.startswith(("http://", "https://")):
        # Let the backend fetch remote images. A nonzero estimate routes them through E.
        return 1
    try:
        if data.startswith("data:image"):
            h, w = fast_get_hw(data)
        else:
            w, h = get_hw_from_local(data, image_root=image_root)
    except (OSError, ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image input") from exc
    return math.ceil(h / 32) * math.ceil(w / 32)


def calculate_messages_size(ori_req_data, ori_req_body, image_root: Path | None = None, *, combined_pd=False):
    prompt = ori_req_data.get("prompt") or ""
    if not isinstance(prompt, (str, list)):
        raise HTTPException(status_code=400, detail="Invalid prompt")
    stats = {
        "text_char_count": len(prompt),
        "mul_token": 0,
    }
    for content_type, content_item in epd_protocol.message_parts(ori_req_data):
        if content_type == "text":
            stats["text_char_count"] += len(content_item.get("text", ""))
        elif content_type in epd_protocol.MEDIA_TYPES:
            stats["mul_token"] += _media_cost(content_type, content_item, len(ori_req_body), image_root, combined_pd)
    return stats


def _response_id(api: str, req_id: str) -> str:
    return ("cmpl-" if api == "/completions" else "chatcmpl-") + req_id


def get_api_request_id(api, req_id):
    # Only the engine callback carries the prompt index.
    return _response_id(api, req_id) + ("-0" if api == "/completions" else "")


def get_origin_request_id(api, req_id):
    if api == "/completions":
        return req_id.replace("cmpl-", "")[:-2]
    elif api == "/chat/completions":
        return req_id.replace("chatcmpl-", "")


def _validate_single_handoff(api: str, payload: dict) -> None:
    # One pending prefill allocation is keyed by the parent request ID. Beam search,
    # parallel sampling and prompt batches produce distinct child callback IDs.
    if payload.get("n") not in (None, 1) or payload.get("use_beam_search"):
        raise HTTPException(status_code=400, detail="Separate P and D require n=1 and no beam search")
    if api == "/completions" and epd_protocol.prompt_count(payload) > 1:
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
    if proxy_state.draining:
        raise HTTPException(status_code=503, detail="Proxy is shutting down")
    req_data = epd_protocol.normalize_routing_fields(await _read_json_object(request), completion=api == "/completions")
    if not proxy_state.pds:
        _validate_single_handoff(api, req_data)
    req_body = await request.body()
    request_id = str(uuid.uuid4())
    stats = calculate_messages_size(
        req_data, req_body, image_root=getattr(global_args, "local_image_root", None), combined_pd=bool(proxy_state.pds)
    )
    encoder_score = stats["mul_token"]
    token_score = encoder_score + stats["text_char_count"]

    if encoder_score and proxy_state.encoders:
        encoder_idx = proxy_state.select_encoder(encoder_score)
        try:
            await _post_one_token_request(
                proxy_state.encoders[encoder_idx].client,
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

    disconnected = asyncio.Event()
    pending = None if proxy_state.pds else PendingPrefill(req_data, token_score, api)
    request_id_api = get_api_request_id(api, request_id)

    async def generate_stream():
        if pending is None:
            idx = proxy_state.select_pd(token_score)
            client = proxy_state.pds[idx].client
            payload = req_data
        else:
            idx = proxy_state.select_decoder(token_score)
            client = proxy_state.decoders[idx].client
            proxy_state.req_data_dict[request_id_api] = pending
            payload = {
                **req_data,
                "kv_transfer_params": {
                    "allow_recompute": False,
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
                disconnected=disconnected,
                pending=pending,
            )
            async with aclosing(_watch_prefill_failure(chunks, pending, disconnected)) as watched:
                async for chunk in watched:
                    yield chunk
        except httpx.HTTPError as exc:
            raise _upstream_http_error("decode", exc) from exc
        finally:
            if proxy_state.pds:
                proxy_state.release_pd(idx, token_score)
            else:
                proxy_state.finish_decode(request_id_api)
                proxy_state.release_decoder(idx, token_score)

    return _UpstreamStreamingResponse(
        generate_stream(),
        disconnected=disconnected,
        media_type="text/event-stream" if req_data.get("stream") else "application/json",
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
    if proxy_state.draining:
        raise HTTPException(status_code=503, detail="Proxy is shutting down")
    return {
        "status": "ok",
        "encode_instances": len(proxy_state.encoders),
        "prefill_instances": len(proxy_state.prefillers),
        "decode_instances": len(proxy_state.decoders),
        "pd_instances": len(proxy_state.pds),
    }


async def _dispatch_prefill(pending: PendingPrefill, params: dict) -> None:
    prefiller_idx = proxy_state.select_prefiller(pending.token_score)
    try:
        with anyio.fail_after(getattr(global_args, "prefill_timeout_seconds", _DEFAULT_PREFILL_TIMEOUT_SECONDS)):
            await _post_one_token_request(
                proxy_state.prefillers[prefiller_idx].client,
                pending.api,
                {**pending.payload, "kv_transfer_params": params},
                get_origin_request_id(pending.api, params["request_id"]),
                max_retries=global_args.max_retries,
                base_delay=global_args.retry_delay,
                prefill=True,
            )
    except TimeoutError as exc:
        raise epd_protocol.InvalidStageResponse("Timed out waiting for the prefill stage", status_code=504) from exc
    except httpx.HTTPError as exc:
        # This callback exists only after D accepted the request and allocated KV.
        raise _upstream_http_error("prefill", exc, dispatched=True) from exc
    finally:
        proxy_state.release_prefiller(prefiller_idx, pending.token_score)
        proxy_state.release_prefiller_kv(prefiller_idx, pending.token_score)


@app.post("/v1/metaserver")
async def metaserver(request: Request):
    params = await _read_json_object(request)
    request_id = params.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise HTTPException(status_code=400, detail="request_id must be a non-empty string")
    routes = proxy_state.req_data_dict
    pending = routes.get(request_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="No active decode request for this callback")
    epd_protocol.validate_layerwise_allocation(params)
    # Bind the allocation before the first await so concurrent callbacks share one P request.
    if pending.dispatch is None:

        def complete_dispatch(task, pending=pending, request_id=request_id):
            pending.record_result(task)
            if pending.decode_interrupted and routes.get(request_id) is pending:
                routes.pop(request_id, None)

        if pending.callback_expiry is not None:
            # The dispatch now has its own deadline. Keep sharing it with duplicates.
            pending.callback_expiry.cancel()
        pending.transfer_params = params
        pending.dispatch = asyncio.create_task(_dispatch_prefill(pending, params))
        # Client disconnects must not turn an already accepted P callback into a D engine failure.
        proxy_state.prefill_tasks.add(pending.dispatch)
        pending.dispatch.add_done_callback(proxy_state.prefill_tasks.discard)
        pending.dispatch.add_done_callback(complete_dispatch)
    elif pending.transfer_params != params:
        raise HTTPException(status_code=409, detail="Conflicting KV transfer parameters for the active decode request")
    await asyncio.shield(pending.dispatch)


async def _forward_profile(name: str, server: ServerState, endpoint: str, payload: dict, headers: dict):
    try:
        response = await server.client.post(
            server.url.join(endpoint), json=payload, headers=headers, timeout=_PROFILE_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return name, {"status_code": response.status_code, "body": response.text}
    except Exception as exc:
        return name, {"error": str(exc)}


async def _profile(request: Request, endpoint: str):
    """Forward a profiling command concurrently, retaining each backend's result."""
    try:
        payload = await request.json()
    except ValueError:
        payload = {}

    try:
        headers = _request_headers()
        groups = (
            ("encoder", proxy_state.encoders),
            ("prefill", proxy_state.prefillers),
            ("decoder", proxy_state.decoders),
            ("pds", proxy_state.pds),
        )
        tasks = [
            _forward_profile(f"{name}_{idx}", server, endpoint, payload, headers)
            for name, servers in groups
            for idx, server in enumerate(servers)
        ]
        results = await asyncio.gather(*tasks)
        return JSONResponse(content={"status": "done", "results": dict(results)})
    except Exception:
        logger.exception("Error forwarding %s", endpoint)
        return JSONResponse(content={"error": "internal error while forwarding profile request"}, status_code=500)


@app.post("/start_profile")
async def start_profile(request: Request):
    return await _profile(request, "/start_profile")


@app.post("/stop_profile")
async def stop_profile(request: Request):
    return await _profile(request, "/stop_profile")


class LayerwiseServer(uvicorn.Server):
    """Keep the metaserver reachable while previously accepted requests drain."""

    async def shutdown(self, sockets=None):
        # Uvicorn closes the listener before waiting for requests. A request
        # still in E or queued on D can need a new connection to /v1/metaserver.
        state = proxy_state
        if state is not None and self.config.timeout_graceful_shutdown is not None:
            state.draining = True
            accepted = self.server_state.tasks.copy()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.config.timeout_graceful_shutdown
            while not self.force_exit and (
                state.req_data_dict or state.prefill_tasks or not accepted.isdisjoint(self.server_state.tasks)
            ):
                remaining = deadline - loop.time()
                if remaining <= 0:
                    logger.warning("Graceful shutdown timed out with pending layerwise requests")
                    break
                await asyncio.sleep(min(0.05, remaining))
            # The callback drain and Uvicorn cleanup share one time budget.
            self.config.timeout_graceful_shutdown = max(0.0, deadline - loop.time())
        await super().shutdown(sockets)


if __name__ == "__main__":
    global global_args
    global_args = parse_args()
    config = uvicorn.Config(app, host=global_args.host, port=global_args.port, timeout_graceful_shutdown=30)
    LayerwiseServer(config).run()
