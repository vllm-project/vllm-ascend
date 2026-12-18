#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route OpenAI chat completions to E+PD or E+P+D using KV pull.

Encode the complete multimodal request once by default. Fanout sends one
child request per media part. With separate P and D, wait for a matching
prefill allocation before forwarding the original messages to D.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import sys
import time
import uuid
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import aclosing
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import aiohttp
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING or __package__:
    from examples import epd_protocol
else:
    # Also support running the example by path from outside the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import epd_protocol

###############################################################################
# FastAPI app & global state
###############################################################################

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("proxy")

_MAX_ATTEMPTS = 3
_HEALTH_TIMEOUT_SECONDS = 3.0
_STAGE_IO_ERRORS = (asyncio.TimeoutError, TimeoutError, aiohttp.ClientError)

app = FastAPI()
encode_session: aiohttp.ClientSession | None = None
prefill_session: aiohttp.ClientSession | None = None
decode_session: aiohttp.ClientSession | None = None

###############################################################################
# Utils
###############################################################################


class EncoderDispatchMode(str, Enum):
    SINGLE = "single"
    FANOUT = "fanout"


_STAGE_HISTOGRAM_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


class ProxyStats:
    """In-process counters and histograms exposed by the /metrics endpoint."""

    def __init__(self) -> None:
        self.stage_requests: Counter[tuple[str, str]] = Counter()
        self.stage_body_bytes: Counter[tuple[str, str]] = Counter()
        self.retries: Counter[str] = Counter()
        self.stage_histograms: dict[str, dict] = {}

    def record_stage(self, stage: str, status: str, duration_seconds: float) -> None:
        self.stage_requests[stage, status] += 1
        histogram = self.stage_histograms.setdefault(
            stage,
            {"buckets": [0] * len(_STAGE_HISTOGRAM_BUCKETS), "sum": 0.0, "count": 0},
        )
        for index, bucket_bound in enumerate(_STAGE_HISTOGRAM_BUCKETS):
            if duration_seconds <= bucket_bound:
                histogram["buckets"][index] += 1
        histogram["sum"] += duration_seconds
        histogram["count"] += 1

    def record_stage_body(self, stage: str, response: aiohttp.ClientResponse, response_bytes: int) -> None:
        # aiohttp sets Content-Length on our JSON POSTs after serializing them.
        size = response.request_info.headers.get("Content-Length")
        if size is None:
            # An unmeasured, chunked POST must not turn a completed handoff into a failure.
            return
        self.stage_body_bytes[stage, "request"] += int(size)
        self.stage_body_bytes[stage, "response"] += response_bytes

    def render_prometheus(self) -> str:
        lines = ["# TYPE epd_requests_total counter"]
        for (stage, status), count in sorted(self.stage_requests.items()):
            lines.append(f'epd_requests_total{{stage="{stage}",status="{status}"}} {count}')
        lines.append("# TYPE epd_stage_http_body_bytes_total counter")
        for (stage, direction), size in sorted(self.stage_body_bytes.items()):
            lines.append(f'epd_stage_http_body_bytes_total{{stage="{stage}",direction="{direction}"}} {size}')
        lines.append("# TYPE epd_stage_seconds histogram")
        for stage, histogram in sorted(self.stage_histograms.items()):
            for bucket_bound, bucket_count in zip(_STAGE_HISTOGRAM_BUCKETS, histogram["buckets"]):
                le = f"{bucket_bound:g}"
                lines.append(f'epd_stage_seconds_bucket{{stage="{stage}",le="{le}"}} {bucket_count}')
            lines.append(f'epd_stage_seconds_bucket{{stage="{stage}",le="+Inf"}} {histogram["count"]}')
            lines.append(f'epd_stage_seconds_sum{{stage="{stage}"}} {histogram["sum"]:.6f}')
            lines.append(f'epd_stage_seconds_count{{stage="{stage}"}} {histogram["count"]}')
        lines.append("# TYPE epd_retries_total counter")
        for stage, count in sorted(self.retries.items()):
            lines.append(f'epd_retries_total{{stage="{stage}"}} {count}')
        return "\n".join(lines) + "\n"


async def _status_error(stage: str, resp: aiohttp.ClientResponse, consumes_cache: bool) -> HTTPException:
    try:
        body = await resp.read()
    except _STAGE_IO_ERRORS:
        # Losing an error body must not turn a 4xx into a retryable 502.
        body = b""
    status = resp.status if 400 <= resp.status < 600 else 502
    detail = {"stage": stage, "status": resp.status, "message": body.decode(errors="replace")[:500]}
    # A 503 may follow consumption. Only explicit admission failures allow SDK backoff.
    rejected = status == 503 and epd_protocol.is_admission_rejection(body)
    if consumes_cache and status >= 500 and not rejected:
        return epd_protocol.InvalidStageResponse(detail, status_code=status)
    return HTTPException(status_code=status, detail=detail)


async def _post_stage(
    stage: str,
    session: aiohttp.ClientSession | None,
    server: str,
    payload: dict,
    req_id: str,
    *,
    consumes_cache: bool = False,
) -> AsyncGenerator[dict | bytes, None]:
    """Yield a validated JSON result or complete SSE events, with one retry policy for both."""
    if session is None:
        raise HTTPException(status_code=500, detail=f"{stage} session not initialized")
    stats = app.state.stats
    seconds = app.state.stage_timeouts[stage]
    # Passing timeout=None disables the session default.
    options: dict = {"timeout": aiohttp.ClientTimeout(total=seconds)} if seconds > 0 else {}
    url = f"{server}/v1/chat/completions"
    expected_id = f"chatcmpl-{req_id}"
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        label = "cancelled"
        accepted = False
        try:
            # A redirect can replay a cache-consuming POST outside this retry loop.
            async with session.post(
                url, json=payload, headers={"x-request-id": req_id}, allow_redirects=False, **options
            ) as resp:
                if not 200 <= resp.status < 300:
                    label = "http_4xx" if 400 <= resp.status < 500 else "http_5xx"
                    raise await _status_error(stage, resp, consumes_cache)
                accepted = stage != "encode"
                if payload.get("stream"):
                    size = 0
                    events = epd_protocol.SSEBuffer(payload, expected_id)
                    async for chunk in resp.content.iter_chunked(1024):
                        size += len(chunk)
                        for event in events.feed(chunk):
                            yield event
                    if final := events.finish():
                        yield final
                else:
                    body = await resp.read()
                    size = len(body)
                    if stage == "encode" and resp.status == 204 and not body:
                        result = {}  # Explicit acknowledgement for cache-only encode.
                    else:
                        result = epd_protocol.parse_stage_response(stage, body, expected_id, payload)
                stats.record_stage_body(stage, resp, size)
                label = "ok"
        except epd_protocol.InvalidStageResponse:
            if label == "cancelled":
                label = "error"
            raise
        except HTTPException as exc:
            if consumes_cache or exc.status_code < 500 or attempt == _MAX_ATTEMPTS:
                raise
        except _STAGE_IO_ERRORS as exc:
            timed_out = isinstance(exc, (asyncio.TimeoutError, TimeoutError))
            label = "timeout" if timed_out else "connection"
            # E can rebuild a lost entry. P and multimodal D can only retry a failed connection setup.
            connected = not isinstance(exc, (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError))
            detail = {"stage": stage, "error": label}
            code = 504 if timed_out else 502
            if accepted or (consumes_cache and connected):
                raise epd_protocol.InvalidStageResponse(detail, status_code=code) from exc
            if attempt == _MAX_ATTEMPTS:
                raise HTTPException(status_code=code, detail=detail) from exc
        else:
            if not payload.get("stream"):
                yield result
            return
        finally:
            stats.record_stage(stage, label, time.perf_counter() - started)
        stats.retries[stage] += 1
        await asyncio.sleep(0.001 * attempt)


async def _post_json(*args, **kwargs) -> dict:
    async with aclosing(_post_stage(*args, **kwargs)) as results:
        result = await anext(results)
        assert isinstance(result, dict)
        return result


async def _encode_fanout(orig_request: dict, items: list[dict], req_id: str) -> None:
    e_urls = app.state.e_urls
    tasks = []
    for idx, item in enumerate(items):
        child_req_id = f"{req_id}:{idx}:{uuid.uuid4().hex[:6]}"
        encoder_req = {
            **{k: orig_request[k] for k in ("model", "mm_processor_kwargs", "media_io_kwargs") if k in orig_request},
            "messages": [{"role": "user", "content": [item]}],
            "max_tokens": 1,
            "stream": False,
        }
        tasks.append(_post_json("encode", encode_session, e_urls[idx % len(e_urls)], encoder_req, child_req_id))

    # Retry individual children only. Release all responses before advancing or returning an error.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def _prepare_decode(req_data: dict, req_id: str, p_url: str | None) -> tuple[dict, bool]:
    """Run E and P once per request, outside the decoder's retry loop."""
    items = []
    for kind, part in epd_protocol.message_parts(req_data):
        if p_url:
            epd_protocol.check_shared_media(kind, part)
        items.append(part)
    if items:
        if app.state.encoder_dispatch_mode == EncoderDispatchMode.FANOUT:
            await _encode_fanout(req_data, items, req_id)
        else:
            encoder_req = epd_protocol.one_token_request(req_data)
            await _post_json("encode", encode_session, random.choice(app.state.e_urls), encoder_req, req_id)
    if not p_url:
        return req_data, bool(items or req_data.get("kv_transfer_params"))

    prefill_request = epd_protocol.one_token_request(req_data, min_tokens=1)
    # Mooncake returns KV only on a length-capped finish. The internal P
    # token must not stop early on EOS or the client's decoding constraints.
    prefill_request["ignore_eos"] = True
    for key in ("stop", "stop_token_ids", "allowed_token_ids"):
        prefill_request.pop(key, None)
    prefill_request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    reply = await _post_json("prefill", prefill_session, p_url, prefill_request, req_id, consumes_cache=True)
    return {**req_data, "kv_transfer_params": reply["kv_transfer_params"]}, True


###############################################################################
# Middleware for request/response logging
###############################################################################


class _RequestLoggingMiddleware:
    """Pass disconnects directly to the stage waiting on the ASGI receive channel."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self._active_ids: set[str] = set()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        request.state.active_ids = self._active_ids
        request.state.request_id = None

        async def log_response(message: Message) -> None:
            if message["type"] == "http.response.start":
                logger.info(
                    "<<< [%s] %s %s status %d",
                    request.state.request_id or request.headers.get("x-request-id", "-"),
                    request.method,
                    request.url.path,
                    message["status"],
                )
            await send(message)

        try:
            await self.app(scope, receive, log_response)
        finally:
            # Release only the ID this request claimed, even on a stream disconnect.
            if request.state.request_id is not None:
                self._active_ids.remove(request.state.request_id)


app.add_middleware(_RequestLoggingMiddleware)


###############################################################################
# FastAPI lifecycle
###############################################################################


@app.on_event("startup")
async def on_startup() -> None:
    global encode_session, prefill_session, decode_session
    timeout = aiohttp.ClientTimeout(total=100_000)
    connector = aiohttp.TCPConnector(limit=0, force_close=False, keepalive_timeout=0)
    encode_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    if app.state.p_urls:
        # only setup if prefill instance(s) exist
        prefill_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    decode_session = aiohttp.ClientSession(timeout=timeout, connector=connector)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    global encode_session, prefill_session, decode_session
    if encode_session:
        await encode_session.close()
    if prefill_session:
        await prefill_session.close()
    if decode_session:
        await decode_session.close()


###############################################################################
# Core forwarding
###############################################################################


async def forward_non_stream(req_data: dict, req_id: str, p_url: str | None, d_url: str) -> dict:
    payload, consumes_cache = await _prepare_decode(req_data, req_id, p_url)
    return await _post_json("decode", decode_session, d_url, payload, req_id, consumes_cache=consumes_cache)


async def _forward_non_stream_while_connected(
    request: Request, req_data: dict, req_id: str, p_url: str | None, d_url: str
) -> dict:
    # The complete body has already been read. A non-streaming response
    # otherwise never observes a disconnect while E, P or D is pending.
    forwarding = asyncio.create_task(forward_non_stream(req_data, req_id, p_url, d_url))

    async def wait_for_disconnect() -> None:
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                # Stop before an E/P response ready on this same loop turn
                # can advance the request to the next stage.
                forwarding.cancel()
                return

    disconnected = asyncio.create_task(wait_for_disconnect())
    try:
        return await forwarding
    except asyncio.CancelledError:
        if not disconnected.done():
            raise
        disconnected.result()
        raise HTTPException(status_code=499, detail="Client disconnected") from None
    finally:
        disconnected.cancel()
        await asyncio.gather(disconnected, return_exceptions=True)


async def forward_stream(req_data: dict, req_id: str, p_url: str | None, d_url: str) -> AsyncGenerator[bytes, None]:
    payload, consumes_cache = await _prepare_decode(req_data, req_id, p_url)
    async with aclosing(
        _post_stage("decode", decode_session, d_url, payload, req_id, consumes_cache=consumes_cache)
    ) as chunks:
        async for chunk in chunks:
            assert isinstance(chunk, bytes)
            yield chunk


class _DecodeStreamingResponse(StreamingResponse):
    """Delay HTTP 200 until the first complete event, and close D even if the client disconnects."""

    body_iterator: AsyncGenerator[bytes, None]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stream_task: asyncio.Task | None = None
        self._disconnected = False

    async def listen_for_disconnect(self, receive: Receive) -> None:
        await super().listen_for_disconnect(receive)
        # Starlette's task group schedules cancellation for a later turn.
        # Cancel now so an E/P read ready on this turn cannot start P/D.
        self._disconnected = True
        if self._stream_task is not None:
            self._stream_task.cancel()

    async def stream_response(self, send: Send) -> None:
        if self._disconnected:
            return
        self._stream_task = asyncio.current_task()
        try:
            await self._send_chunks(send)
        finally:
            self._stream_task = None

    async def _send_chunks(self, send: Send) -> None:
        started = done = False
        final = b""
        try:
            async with aclosing(self.body_iterator) as chunks:
                async for chunk in chunks:
                    if not started:
                        await send(
                            {"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers}
                        )
                        started = True
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                    if chunk.startswith(b"data:") and chunk[5:].strip() == b"[DONE]":
                        done = True
        except HTTPException as exc:
            upstream_error = isinstance(exc, epd_protocol.DecodeStreamError)
            if not started:
                key = "error" if upstream_error else "detail"
                error = JSONResponse({key: exc.detail}, status_code=exc.status_code, headers=exc.headers)
                await send({"type": "http.response.start", "status": error.status_code, "headers": error.raw_headers})
                final = error.body
            elif not done:
                info = (
                    exc.detail
                    if upstream_error
                    else {
                        "message": "The decode stream was interrupted",
                        "type": "server_error",
                        "code": exc.status_code,
                    }
                )
                final = b"data: " + json.dumps({"error": info}).encode() + b"\n\n"
        await send({"type": "http.response.body", "body": final, "more_body": False})


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        req_data = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
    if not isinstance(req_data, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    req_data = epd_protocol.normalize_routing_fields(req_data)
    # Match vLLM's header > body > generated ID precedence. This ID is
    # forwarded as an HTTP header even when supplied in the JSON body.
    req_id = request.headers.get("x-request-id") or req_data.get("request_id")
    if req_id is None:
        req_id = str(uuid.uuid4())
    if (
        not isinstance(req_id, str)
        or not req_id
        or req_id.strip() != req_id
        or not req_id.isascii()
        or not req_id.isprintable()
    ):
        raise HTTPException(status_code=400, detail="Invalid request ID")
    if req_id in request.state.active_ids:
        raise HTTPException(status_code=409, detail="Request ID already in use")
    request.state.active_ids.add(req_id)
    request.state.request_id = req_id
    logger.info(">>> [%s] %s %s", req_id, request.method, request.url.path)

    p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
    # P returns a single KV allocation. Multiple D children cannot
    # independently consume and release the same remote blocks.
    if p_url and (req_data.get("n") not in (None, 1) or req_data.get("use_beam_search")):
        raise HTTPException(status_code=400, detail="Separate P and D require n=1 and no beam search")
    d_url = random.choice(app.state.d_urls)

    if req_data.get("stream"):
        return _DecodeStreamingResponse(forward_stream(req_data, req_id, p_url, d_url), media_type="text/event-stream")
    result = await _forward_non_stream_while_connected(request, req_data, req_id, p_url, d_url)
    return JSONResponse(content=result)


@app.get("/v1/models")
async def list_models():
    if decode_session is None:
        raise HTTPException(status_code=500, detail="Decode session not initialized")
    async with decode_session.get(f"{app.state.d_urls[0]}/v1/models") as resp:
        resp.raise_for_status()
        return await resp.json()


async def _peer_healthy(url: str, session: aiohttp.ClientSession | None) -> bool:
    if session is None:
        return False
    try:
        async with session.get(
            f"{url}/health", timeout=aiohttp.ClientTimeout(total=_HEALTH_TIMEOUT_SECONDS), allow_redirects=False
        ) as response:
            return 200 <= response.status < 300
    except _STAGE_IO_ERRORS:
        return False


@app.get("/health")
async def health_check():
    async def healthy(urls, session):
        if not urls:
            return "empty"
        results = await asyncio.gather(*(_peer_healthy(url, session) for url in urls))
        return "healthy" if all(results) else "unhealthy"

    e_status, p_status, d_status = await asyncio.gather(
        healthy(app.state.e_urls, encode_session),
        healthy(app.state.p_urls, prefill_session),
        healthy(app.state.d_urls, decode_session),
    )

    overall_healthy = all(status != "unhealthy" for status in (e_status, p_status, d_status))

    status_code = 200 if overall_healthy else 503

    return JSONResponse(
        {
            "proxy": "healthy",
            "encode_cluster": e_status,
            "prefill_cluster": p_status,
            "decode_cluster": d_status,
        },
        status_code=status_code,
    )


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(app.state.stats.render_prometheus())


###############################################################################
# Simple profiler fan-out (unchanged except for sessions)
###############################################################################


async def _post_if_available(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict,
    headers: dict,
) -> dict | None:
    """
    POST `payload` to `url`.

    Returns
    -------
    • The decoded JSON body on success (2xx)
    • None if the endpoint does not exist (404)
    • Raises for anything else.
    """
    try:
        if session is None:
            return None
        resp = await session.post(url, json=payload, headers=headers)
        if resp.status == 404:  # profiling disabled on that server
            logger.warning("Profiling endpoint missing on %s", url)
            return None
        resp.raise_for_status()
        return await resp.json(content_type=None)
    except aiohttp.ClientResponseError as exc:
        # Pass 404 through the branch above, re-raise everything else
        if exc.status == 404:
            logger.warning("Profiling endpoint missing on %s", url)
            return None
        raise
    except Exception:
        # Network errors etc.: propagate
        raise


async def _profile_cmd(cmd: str, payload: dict, e_url: str, p_url: str, d_url: str):
    """
    Fire & forget to both clusters, tolerate 404.
    """
    headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"}

    encode_task = _post_if_available(encode_session, f"{e_url}/{cmd}_profile", payload, headers)
    prefill_task = (
        _post_if_available(prefill_session, f"{p_url}/{cmd}_profile", payload, headers)
        if p_url is not None
        else asyncio.sleep(0)
    )
    decode_task = _post_if_available(decode_session, f"{d_url}/{cmd}_profile", payload, headers)

    encode_res, prefill_res, decode_res = await asyncio.gather(encode_task, prefill_task, decode_task)

    # If *all* clusters said “I don’t have that route”, surface an error
    if encode_res is prefill_res is decode_res is None:
        raise HTTPException(
            status_code=503,
            detail="Profiling endpoints are disabled on all clusters",
        )

    return {
        "encode": encode_res,  # may be None
        "prefill": prefill_res,  # may be None
        "decode": decode_res,  # may be None
    }


@app.post("/start_profile")
async def start_profile(request: Request):
    body = await request.json()
    # TODO: handle multi urls properly
    e_url = random.choice(app.state.e_urls)
    p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
    d_url = random.choice(app.state.d_urls)
    return await _profile_cmd("start", body, e_url, p_url, d_url)


@app.post("/stop_profile")
async def stop_profile(request: Request):
    body = await request.json()
    # TODO: handle multi urls properly
    e_url = random.choice(app.state.e_urls)
    p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
    d_url = random.choice(app.state.d_urls)
    return await _profile_cmd("stop", body, e_url, p_url, d_url)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the proxy CLI parser (kept separate so it can be unit tested)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--encode-servers-urls",
        required=True,
        help='Comma-separated encode URLs ("http://e1:8001,http://e2:8001")',
    )
    parser.add_argument(
        "--prefill-servers-urls",
        required=True,
        help='Comma-separated prefill URLs ("http://p1:8003,http://p2:8004") to enable E->P->D, '
        'set "disable" or "none" to enable E->PD',
    )
    parser.add_argument(
        "--decode-servers-urls",
        required=True,
        help='Comma-separated decode URLs ("http://d1:8005,http://d2:8006")',
    )

    parser.add_argument(
        "--encoder-dispatch-mode",
        choices=["single", "fanout"],
        default="single",
        help="Encoder dispatch mode: single (one request) or fanout (per-MM-item)",
    )

    for stage in ("encode", "prefill", "decode"):
        parser.add_argument(
            f"--{stage}-timeout-seconds",
            type=float,
            default=0.0,
            help=f"{stage.capitalize()} timeout in seconds. 0 keeps the session timeout.",
        )
    parser.add_argument(
        "--shutdown-drain-seconds",
        type=float,
        default=0.0,
        help="Bound Uvicorn request draining in seconds (rounded up); 0 keeps its default graceful shutdown",
    )
    return parser


def configure_app_state(args: argparse.Namespace) -> None:
    """Populate app.state from parsed CLI arguments."""
    app.state.e_urls = [u.strip() for u in args.encode_servers_urls.split(",") if u.strip()]
    app.state.d_urls = [u.strip() for u in args.decode_servers_urls.split(",") if u.strip()]
    if not app.state.e_urls or not app.state.d_urls:
        raise ValueError("At least one encoder and one decode URL are required")
    # handle prefill instances
    if args.prefill_servers_urls.lower() in ("disable", "none", ""):
        app.state.p_urls = []
        logger.info("Disaggregated prefill phase explicitly disabled by user. Running E + PD...")
    else:
        app.state.p_urls = [u.strip() for u in args.prefill_servers_urls.split(",") if u.strip()]
        logger.info("Disaggregated prefill phase is enabled. Running E + P + D...")

    app.state.encoder_dispatch_mode = EncoderDispatchMode(args.encoder_dispatch_mode)
    app.state.stage_timeouts = {
        "encode": args.encode_timeout_seconds,
        "prefill": args.prefill_timeout_seconds,
        "decode": args.decode_timeout_seconds,
    }
    app.state.stats = ProxyStats()


def main() -> None:
    """Parse CLI arguments, configure the app and serve the proxy."""
    args = build_arg_parser().parse_args()
    configure_app_state(args)

    logger.info("Proxy listening on %s:%s", args.host, args.port)
    logger.info("Encode servers: %s", app.state.e_urls)
    logger.info("Prefill instances %s", app.state.p_urls)
    logger.info("Decode servers: %s", app.state.d_urls)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        loop="uvloop",
        access_log=True,
        timeout_graceful_shutdown=math.ceil(args.shutdown_drain_seconds) if args.shutdown_drain_seconds > 0 else None,
    )


if __name__ == "__main__":
    main()
