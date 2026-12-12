#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
disagg_encoder_proxy.py

Proxy that routes OpenAI-compatible “/v1/chat/completions” requests to two
clusters:
  • encode  (multimodal feature extraction)
  • decode  (language-model inference)

For MM input we:
    1. Extract *every* image/audio item.
    2. Fire N concurrent requests to the encoder cluster
       (one request per item, with **all text removed**).
    3. Wait for all of them to succeed.
    4. Forward the *original* request to a decode server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from enum import Enum

import aiohttp
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

###############################################################################
# FastAPI app & global state
###############################################################################

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("proxy")

# Default overall client timeout kept for backwards compatibility; per-stage
# timeouts override it only when the corresponding CLI value is greater than 0.
_LEGACY_TOTAL_TIMEOUT_SECONDS = 100_000.0
_HEALTH_TIMEOUT_SECONDS = 3.0

app = FastAPI()
encode_session: aiohttp.ClientSession | None = None
prefill_session: aiohttp.ClientSession | None = None
decode_session: aiohttp.ClientSession | None = None

###############################################################################
# Utils
###############################################################################


MM_TYPES = {"image_url", "audio_url", "input_audio", "video_url"}


class EncoderDispatchMode(str, Enum):
    SINGLE = "single"
    FANOUT = "fanout"


_STAGE_HISTOGRAM_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
    600.0,
)


def _format_bucket(bound: float) -> str:
    return f"{bound:g}"


class ProxyStats:
    """In-process counters and histograms exposed by the /metrics endpoint."""

    def __init__(self) -> None:
        self.inflight = 0
        self.encoder_requests = 0
        self.mm_items = 0
        self.stage_requests: dict[tuple[str, str], int] = {}
        self.retries: dict[str, int] = {}
        self.stage_histograms: dict[str, dict] = {}

    def record_stage(self, stage: str, status: str, duration_seconds: float) -> None:
        key = (stage, status)
        self.stage_requests[key] = self.stage_requests.get(key, 0) + 1
        histogram = self.stage_histograms.setdefault(
            stage,
            {"buckets": [0] * len(_STAGE_HISTOGRAM_BUCKETS), "sum": 0.0, "count": 0},
        )
        for index, bucket_bound in enumerate(_STAGE_HISTOGRAM_BUCKETS):
            if duration_seconds <= bucket_bound:
                histogram["buckets"][index] += 1
        histogram["sum"] += duration_seconds
        histogram["count"] += 1

    def record_retry(self, stage: str) -> None:
        self.retries[stage] = self.retries.get(stage, 0) + 1

    def record_encoder_requests(self, count: int = 1) -> None:
        self.encoder_requests += count

    def record_mm_items(self, count: int) -> None:
        self.mm_items += count

    def render_prometheus(self) -> str:
        lines = [
            "# HELP epd_requests_total EPD proxy stage requests by stage and status.",
            "# TYPE epd_requests_total counter",
        ]
        for (stage, status), count in sorted(self.stage_requests.items()):
            lines.append(f'epd_requests_total{{stage="{stage}",status="{status}"}} {count}')
        lines.extend(
            [
                "# HELP epd_stage_seconds EPD proxy stage request duration in seconds.",
                "# TYPE epd_stage_seconds histogram",
            ]
        )
        for stage, histogram in sorted(self.stage_histograms.items()):
            for bucket_bound, bucket_count in zip(_STAGE_HISTOGRAM_BUCKETS, histogram["buckets"]):
                le = _format_bucket(bucket_bound)
                lines.append(f'epd_stage_seconds_bucket{{stage="{stage}",le="{le}"}} {bucket_count}')
            lines.append(f'epd_stage_seconds_bucket{{stage="{stage}",le="+Inf"}} {histogram["count"]}')
            lines.append(f'epd_stage_seconds_sum{{stage="{stage}"}} {histogram["sum"]:.6f}')
            lines.append(f'epd_stage_seconds_count{{stage="{stage}"}} {histogram["count"]}')
        lines.extend(
            [
                "# HELP epd_retries_total EPD proxy stage retries.",
                "# TYPE epd_retries_total counter",
            ]
        )
        for stage, count in sorted(self.retries.items()):
            lines.append(f'epd_retries_total{{stage="{stage}"}} {count}')
        lines.extend(
            [
                "# HELP epd_encoder_requests_total Encoder requests sent by the proxy.",
                "# TYPE epd_encoder_requests_total counter",
                f"epd_encoder_requests_total {self.encoder_requests}",
                "# HELP epd_mm_items_total Multimodal items forwarded to encoders.",
                "# TYPE epd_mm_items_total counter",
                f"epd_mm_items_total {self.mm_items}",
                "# HELP epd_requests_inflight Client requests currently being processed.",
                "# TYPE epd_requests_inflight gauge",
                f"epd_requests_inflight {self.inflight}",
            ]
        )
        return "\n".join(lines) + "\n"


def _get_stats() -> ProxyStats:
    """Return the app-wide metrics collector, creating it when configured programmatically."""
    stats = getattr(app.state, "stats", None)
    if stats is None:
        stats = ProxyStats()
        app.state.stats = stats
    return stats


def _stage_status_label(status: int) -> str:
    if 200 <= status < 300:
        return "ok"
    if 400 <= status < 500:
        return "http_4xx"
    return "http_5xx"


def _outbound_error_label(exc: BaseException) -> str:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(exc, aiohttp.ClientConnectionError):
        return "connection"
    return "error"


def _http_exception_status(exc: BaseException) -> int | None:
    """Return the downstream status carried by an HTTPException detail, if any."""
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        status = detail.get("status")
        if isinstance(status, int):
            return status
    return None


def _http_exception_error(exc: BaseException) -> str | None:
    """Return the failure class carried by an HTTPException detail, if any."""
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        error = detail.get("error")
        if isinstance(error, str):
            return error
    return None


def _record_encode_failure(url: str, status: int | None = None, error: str | None = None) -> None:
    """Record a failure only when the encoder instance itself looks unhealthy.

    Only connection errors, stage timeouts and downstream 5xx responses count.
    Client errors (4xx), non-connection client errors and generic exceptions are
    request-side or unrelated failures and must not deprioritize the encoder.
    """
    health_relevant = (status is not None and status >= 500) or (status is None and error in {"timeout", "connection"})
    if not health_relevant:
        return
    if not hasattr(app.state, "encode_failures"):
        app.state.encode_failures = {}
    app.state.encode_failures[url] = time.time()


def _clear_encode_failure(url: str) -> None:
    """Forget a previous failure after a successful encode request."""
    failures = getattr(app.state, "encode_failures", None)
    if failures:
        failures.pop(url, None)


def _encoder_urls_by_health() -> list[str]:
    """Return encoder URLs ordered healthy-first, falling back to all URLs."""
    e_urls = list(getattr(app.state, "e_urls", []))
    cooldown = getattr(app.state, "encoder_failure_cooldown_seconds", 0.0)
    failures = getattr(app.state, "encode_failures", {}) or {}
    if not failures or cooldown <= 0:
        return e_urls
    now = time.time()
    healthy: list[str] = []
    for url in e_urls:
        failed_at = failures.get(url)
        if failed_at is None or now - failed_at > cooldown:
            healthy.append(url)
    if not healthy:
        # Every encoder is inside the cooldown window: best effort, keep all URLs.
        return e_urls
    return healthy


def _stage_timeout(stage: str) -> aiohttp.ClientTimeout | None:
    """Return the configured per-stage timeout; None means keep the session default.

    aiohttp treats an explicit timeout=None as ClientTimeout(total=None) and
    disables the session total timeout, so callers must omit the keyword
    entirely when this returns None.
    """
    seconds = getattr(app.state, "stage_timeouts", {}).get(stage, 0.0)
    return aiohttp.ClientTimeout(total=seconds) if seconds and seconds > 0 else None


def _stage_timeout_kwargs(stage: str) -> dict:
    """Return request kwargs carrying the stage timeout only when it is configured."""
    timeout = _stage_timeout(stage)
    return {"timeout": timeout} if timeout is not None else {}


def _classify_outbound_error(stage: str, url: str, exc: BaseException) -> HTTPException:
    """Map connection or timeout failures of one stage to 502/504."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return HTTPException(status_code=504, detail={"stage": stage, "url": url, "error": "timeout"})
    if isinstance(exc, aiohttp.ClientConnectionError):
        return HTTPException(
            status_code=502,
            detail={"stage": stage, "url": url, "error": "connection", "reason": str(exc)},
        )
    if isinstance(exc, aiohttp.ClientError):
        return HTTPException(
            status_code=502,
            detail={"stage": stage, "url": url, "error": "client_error", "reason": str(exc)},
        )
    return HTTPException(status_code=502, detail={"stage": stage, "url": url, "error": "outbound", "reason": str(exc)})


def _downstream_status_error(stage: str, url: str, status: int, body: bytes) -> HTTPException:
    """Keep downstream HTTP errors; report unexpected non-error statuses as 502."""
    message = body.decode("utf-8", errors="replace")[:500]
    if 400 <= status < 500:
        return HTTPException(
            status_code=status,
            detail={
                "stage": stage,
                "url": url,
                "status": status,
                "error": "downstream_client_error",
                "message": message,
            },
        )
    return HTTPException(
        status_code=status if 500 <= status < 600 else 502,
        detail={"stage": stage, "url": url, "status": status, "error": "downstream_server_error", "message": message},
    )


async def _post_stage(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict,
    headers: dict,
    stage: str,
    req_id: str,
) -> tuple[int, bytes]:
    """POST one stage request; the response is always released by the context manager."""
    if session is None:
        raise HTTPException(status_code=500, detail=f"{stage} session not initialized")
    stats = _get_stats()
    started = time.perf_counter()
    try:
        # Following a 307/308 can replay a cache-consuming POST outside the retry policy.
        async with session.post(
            url, json=payload, headers=headers, allow_redirects=False, **_stage_timeout_kwargs(stage)
        ) as resp:
            status = resp.status
            body = await resp.read()
    except asyncio.CancelledError:
        stats.record_stage(stage, "cancelled", time.perf_counter() - started)
        raise
    except HTTPException:
        stats.record_stage(stage, "error", time.perf_counter() - started)
        raise
    except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
        stats.record_stage(stage, _outbound_error_label(exc), time.perf_counter() - started)
        raise _classify_outbound_error(stage, url, exc) from exc
    except Exception:
        stats.record_stage(stage, "error", time.perf_counter() - started)
        raise
    stats.record_stage(stage, _stage_status_label(status), time.perf_counter() - started)
    logger.debug("[%s] %s stage returned status %d from %s", req_id, stage, status, url)
    return status, body


def extract_mm_items(request_data: dict) -> list[dict]:
    """
    Return *all* image/audio items that appear anywhere in `messages`.

    Each returned dict looks like:
        { "type": "image_url", "image_url": {...} }
    """
    items: list[dict] = []
    messages = request_data.get("messages", [])
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="messages must be a list")
    for msg in messages:
        if not isinstance(msg, dict):
            raise HTTPException(status_code=400, detail="Each message must be an object")
        content = msg.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise HTTPException(status_code=400, detail="Invalid message content")

        for item in content:
            if isinstance(item, str):
                continue
            if not isinstance(item, dict) or not isinstance(item.get("type", ""), str):
                raise HTTPException(status_code=400, detail="Invalid message content part")
            # vLLM also accepts URL parts such as {"image_url": "https://..."}.
            if item.get("type") in MM_TYPES or ("type" not in item and not MM_TYPES.isdisjoint(item)):
                items.append(item)
    return items


async def _encode_fanout(
    orig_request: dict,
    e_urls: list[str],
    req_id: str,
):
    logger.info("[%s] Processing multimodal items...", req_id)

    mm_items = extract_mm_items(orig_request)
    if not mm_items:
        logger.info("[%s] No multimodal items, skipping encoder", req_id)
        return  # nothing to do

    if encode_session is None:
        raise HTTPException(status_code=500, detail="Encode session not initialized")

    logger.info("[%s] got %d multimodal items...", req_id, len(mm_items))

    stats = _get_stats()
    stats.record_encoder_requests(len(mm_items))
    stats.record_mm_items(len(mm_items))

    # Round-robin over encode servers to distribute load a bit
    target_urls = [e_urls[i % len(e_urls)] for i in range(len(mm_items))]

    tasks = []
    for idx, (item, target_url) in enumerate(zip(mm_items, target_urls)):
        # Derive a *child* request id:  <parent>:<index>:<random-short>
        child_req_id = f"{req_id}:{idx}:{uuid.uuid4().hex[:6]}"
        headers = {"x-request-id": child_req_id}

        encoder_req = {
            **{k: orig_request[k] for k in ("mm_processor_kwargs", "media_io_kwargs") if k in orig_request},
            "model": orig_request.get("model"),
            "messages": [
                {"role": "user", "content": [item]},
            ],
            # Only need 1 token so the server actually runs the encoder path
            "max_tokens": 1,
            "stream": False,
        }
        tasks.append(
            _post_stage(
                encode_session,
                f"{target_url}/v1/chat/completions",
                encoder_req,
                headers,
                "encode",
                child_req_id,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    failures: list[tuple[int, str, BaseException]] = []
    for idx, result in enumerate(results):
        if isinstance(result, BaseException):
            failures.append((idx, target_urls[idx], result))
            continue
        status, body = result
        if not (200 <= status < 300):
            error = _downstream_status_error("encode", f"{target_urls[idx]}/v1/chat/completions", status, body)
            failures.append((idx, target_urls[idx], error))
        else:
            _clear_encode_failure(target_urls[idx])

    if failures:
        # A peer can receive multiple items. Apply failures last so another
        # item's success cannot undo the cooldown for this dispatch.
        for _, url, failure in failures:
            _record_encode_failure(url, status=_http_exception_status(failure), error=_http_exception_error(failure))
        logger.error("[%s] %d/%d encoder requests failed", req_id, len(failures), len(mm_items))
        statuses = [error.status_code if isinstance(error, HTTPException) else 502 for _, _, error in failures]
        client_errors = [status for status in statuses if 400 <= status < 500]
        if client_errors:
            status_code = client_errors[0]
        elif 504 in statuses:
            status_code = 504
        else:
            status_code = statuses[0]
        raise HTTPException(
            status_code=status_code,
            detail={
                "stage": "encode",
                "error": "encoder_request_failed",
                "items": [
                    {"index": idx, "url": url, "reason": str(getattr(error, "detail", error))}
                    for idx, url, error in failures
                ],
            },
        )

    logger.info("[%s] All %d encoder requests completed successfully", req_id, len(mm_items))


def _one_token_request(request: dict) -> dict:
    # The proxy consumes E/P responses internally. Decode keeps the caller's sampling options.
    payload = {**request, "max_tokens": 1, "stream": False}
    payload.pop("stream_options", None)
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    if "min_tokens" in payload:
        payload["min_tokens"] = 0
    return payload


async def _encode_single_request(
    orig_request: dict,
    e_url: str,
    req_id: str,
) -> None:
    """Send the full multimodal request to one encoder instance."""
    logger.info("[%s] Processing multimodal items...", req_id)

    request_data = _one_token_request(orig_request)
    headers = {"x-request-id": req_id}

    if encode_session is None:
        raise HTTPException(status_code=500, detail="Encode session not initialized")

    stats = _get_stats()
    stats.record_encoder_requests(1)
    stats.record_mm_items(len(extract_mm_items(orig_request)))
    url = f"{e_url}/v1/chat/completions"
    try:
        status, body = await _post_stage(encode_session, url, request_data, headers, "encode", req_id)
        if not (200 <= status < 300):
            raise _downstream_status_error("encode", url, status, body)
    except HTTPException as exc:
        _record_encode_failure(e_url, status=_http_exception_status(exc), error=_http_exception_error(exc))
        raise
    except Exception:
        # Unexpected failures are not encoder-health signals.
        raise
    _clear_encode_failure(e_url)

    logger.debug("Encoder processing completed successfully for req_id: %s", req_id)


async def fanout_encoder_primer(
    orig_request: dict,
    req_id: str,
):
    mode = app.state.encoder_dispatch_mode
    encoder_urls = _encoder_urls_by_health()

    if mode == EncoderDispatchMode.SINGLE:
        e_url = random.choice(encoder_urls)
        await _encode_single_request(orig_request, e_url, req_id)

    elif mode == EncoderDispatchMode.FANOUT:
        await _encode_fanout(orig_request, encoder_urls, req_id)

    else:
        raise RuntimeError(f"Unknown encoder dispatch mode: {mode}")


async def maybe_prefill(
    req_data: dict,
    p_url: str | None,
    req_id: str,
) -> dict:
    """
    - Do prefill-only task if p_url exist;
    - Return modified request data with kv transfer params (for nixl connector)
    - Else, skip and return the original request data for decode
    """
    if p_url:
        logger.info("[%s] Processing through prefill: %s", req_id, p_url)

        prefill_response_json = await process_prefill_stage(req_data, p_url, req_id)
        kv_params = prefill_response_json.get("kv_transfer_params") if isinstance(prefill_response_json, dict) else None
        if not isinstance(kv_params, dict) or not kv_params:
            raise HTTPException(status_code=502, detail={"stage": "prefill", "error": "missing_kv_transfer_params"})
        return {**req_data, "kv_transfer_params": kv_params}
    return req_data


async def process_prefill_stage(
    req_data: dict,
    p_url: str,
    req_id: str,
) -> dict:
    """Process request through Prefill stage and return its JSON response."""
    logger.info("[%s] Sending prefill request to: %s", req_id, p_url)

    prefill_request = _one_token_request(req_data)
    # Mooncake returns KV only on a length-capped finish. The internal P
    # token must not stop early on EOS or the client's decoding constraints.
    prefill_request["min_tokens"] = 1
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
    if prefill_session is None:
        raise HTTPException(status_code=500, detail="Prefill session not initialized")

    headers = {"x-request-id": req_id}
    url = f"{p_url}/v1/chat/completions"
    status, body = await _post_stage(prefill_session, url, prefill_request, headers, "prefill", req_id)
    if not (200 <= status < 300):
        logger.error("[%s] Prefill request failed with status %d", req_id, status)
        raise _downstream_status_error("prefill", url, status, body)
    try:
        prefill_response_json = json.loads(body)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail={"stage": "prefill", "url": url, "error": "invalid_json", "reason": str(exc)},
        ) from exc
    logger.info("[%s] Prefill request completed successfully", req_id)
    return prefill_response_json


def has_mm_input(request_data: dict) -> bool:
    return bool(extract_mm_items(request_data))


###############################################################################
# Middleware for request/response logging
###############################################################################


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Middleware to log all incoming requests and responses"""
    req_id = request.headers.get("x-request-id", str(uuid.uuid4()))

    # Log incoming request
    logger.info(
        ">>> [%s] %s %s from %s",
        req_id,
        request.method,
        request.url.path,
        request.client.host if request.client else "unknown",
    )

    try:
        # Process request
        response = await call_next(request)

        # Log response
        logger.info(
            "<<< [%s] %s %s completed with status %d",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
        )

        return response
    except Exception as e:
        # Log errors
        logger.exception(
            "!!! [%s] %s %s failed with error: %s",
            req_id,
            request.method,
            request.url.path,
            str(e),
        )
        raise


###############################################################################
# FastAPI lifecycle
###############################################################################


async def _close_sessions() -> None:
    """Close the HTTP client sessions created by on_startup."""
    global encode_session, prefill_session, decode_session
    if encode_session:
        await encode_session.close()
    if prefill_session:
        await prefill_session.close()
    if decode_session:
        await decode_session.close()


async def _peer_healthy(url: str, session: aiohttp.ClientSession | None) -> bool:
    if session is None:
        return False
    try:
        async with session.get(
            f"{url}/health", timeout=aiohttp.ClientTimeout(total=_HEALTH_TIMEOUT_SECONDS), allow_redirects=False
        ) as response:
            return 200 <= response.status < 300
    except (aiohttp.ClientError, TimeoutError):
        return False


async def _probe_encoder_instances() -> None:
    urls = app.state.e_urls
    results = await asyncio.gather(*(_peer_healthy(url, encode_session) for url in urls))
    unreachable = [url for url, healthy in zip(urls, results) if not healthy]
    if unreachable:
        logger.error("Unreachable encoder instances: %s", unreachable)
        await _close_sessions()
        raise RuntimeError(f"Unreachable encoder instances: {unreachable}")
    logger.info("All %d encoder instances are reachable", len(app.state.e_urls))


@app.on_event("startup")
async def on_startup() -> None:
    global encode_session, prefill_session, decode_session
    timeout = aiohttp.ClientTimeout(total=_LEGACY_TOTAL_TIMEOUT_SECONDS)
    connector = aiohttp.TCPConnector(limit=0, force_close=False, keepalive_timeout=0)
    encode_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    if app.state.p_urls:
        # only setup if prefill instance(s) exist
        prefill_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    decode_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    if getattr(app.state, "probe_encoders_on_startup", False):
        await _probe_encoder_instances()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await _close_sessions()


###############################################################################
# Core forwarding
###############################################################################


async def forward_non_stream(req_data: dict, req_id: str, p_url: str | None, d_url: str) -> dict:
    try:
        # Step 1: Process through Encoder instance (if has MM input)
        async def run_encoder():
            await fanout_encoder_primer(req_data, req_id)

        multimodal = has_mm_input(req_data)
        if multimodal:
            await non_stream_retry_wrap(run_encoder, stage="encode")

        # Step 2: Process through Prefill instance
        async def run_prefill():
            return await maybe_prefill(req_data, p_url, req_id)

        req_data = await non_stream_retry_wrap(run_prefill, stage="prefill", consumes_cache=True)

        async def run_decode_non_stream():
            # Step 3: Process through Decode instance
            logger.info("[%s] Forwarding to decode: %s", req_id, d_url)
            headers = {"x-request-id": req_id}
            url = f"{d_url}/v1/chat/completions"

            # Non-streaming response
            if decode_session is None:
                raise HTTPException(status_code=500, detail="Decode session not initialized")

            status, body = await _post_stage(decode_session, url, req_data, headers, "decode", req_id)
            if not (200 <= status < 300):
                raise _downstream_status_error("decode", url, status, body)
            try:
                return json.loads(body)
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=502,
                    detail={"stage": "decode", "url": url, "error": "invalid_json", "reason": str(exc)},
                ) from exc

        return await non_stream_retry_wrap(
            run_decode_non_stream, stage="decode", consumes_cache=multimodal or bool(req_data.get("kv_transfer_params"))
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_non_stream: %s", req_id, str(e))
        raise HTTPException(status_code=500, detail=f"Proxy error: {str(e)}") from e


def _can_retry_stage(exc: Exception, consumes_cache: bool) -> bool:
    if consumes_cache:
        # Once the POST may have reached P/D, retrying can consume the same EC or KV handoff twice.
        return isinstance(exc.__cause__, (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError))
    return not isinstance(exc, HTTPException) or exc.status_code >= 500


async def stream_retry_wrap(
    forward_func, max_retries: int = 3, delay: float = 0.001, *, stage: str = "unknown", consumes_cache: bool = False
):
    for attempt in range(1, max_retries + 1):
        sent = False
        try:
            async with aclosing(forward_func()) as chunks:
                async for chunk in chunks:
                    sent = True
                    yield chunk
            return
        except Exception as exc:
            if sent or attempt == max_retries or not _can_retry_stage(exc, consumes_cache):
                raise
            _get_stats().record_retry(stage)
            logger.warning("Retrying %s after attempt %d: %s", stage, attempt, exc)
            await asyncio.sleep(delay * attempt)


async def non_stream_retry_wrap(
    forward_func, max_retries: int = 3, delay: float = 0.001, *, stage: str = "unknown", consumes_cache: bool = False
):
    for attempt in range(1, max_retries + 1):
        try:
            return await forward_func()
        except Exception as exc:
            if attempt == max_retries or not _can_retry_stage(exc, consumes_cache):
                raise
            _get_stats().record_retry(stage)
            logger.warning("Retrying %s after attempt %d: %s", stage, attempt, exc)
            await asyncio.sleep(delay * attempt)


async def forward_stream(req_data: dict, req_id: str, p_url: str | None, d_url: str) -> AsyncIterator[bytes]:
    try:
        # Step 1: Process through Encoder instance (if has MM input)
        async def run_encoder():
            await fanout_encoder_primer(req_data, req_id)

        multimodal = has_mm_input(req_data)
        if multimodal:
            await non_stream_retry_wrap(run_encoder, stage="encode")

        # Step 2: Process through Prefill instance
        async def run_prefill():
            return await maybe_prefill(req_data, p_url, req_id)

        req_data = await non_stream_retry_wrap(run_prefill, stage="prefill", consumes_cache=True)

        async def run_decode_stream():
            # Step 3: Process through Decode instance
            logger.info("[%s] Starting streaming from decode: %s", req_id, d_url)
            headers = {"x-request-id": req_id}
            url = f"{d_url}/v1/chat/completions"

            # Streaming response
            if decode_session is None:
                raise HTTPException(status_code=500, detail="Decode session not initialized")

            started = time.perf_counter()
            status = "cancelled"
            try:
                async with decode_session.post(
                    url, json=req_data, headers=headers, allow_redirects=False, **_stage_timeout_kwargs("decode")
                ) as resp:
                    if not 200 <= resp.status < 300:
                        body = await resp.read()
                        status = _stage_status_label(resp.status)
                        raise _downstream_status_error("decode", url, resp.status, body)
                    async for chunk in resp.content.iter_chunked(1024):
                        if chunk:
                            yield chunk
                    status = "ok"
            except HTTPException:
                raise
            except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
                status = _outbound_error_label(exc)
                raise _classify_outbound_error("decode", url, exc) from exc
            except Exception:
                status = "error"
                raise
            finally:
                _get_stats().record_stage("decode", status, time.perf_counter() - started)

        consumes_cache = multimodal or bool(req_data.get("kv_transfer_params"))
        async with aclosing(
            stream_retry_wrap(run_decode_stream, stage="decode", consumes_cache=consumes_cache)
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    except HTTPException:
        logger.exception("[%s] HTTPException in forward_stream", req_id)
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_stream: %s", req_id, str(e))
        raise HTTPException(status_code=500, detail=f"Proxy streaming error: {str(e)}") from e


class _TrackedStreamingResponse(StreamingResponse):
    """Streaming response that releases the in-flight gauge at the ASGI boundary.

    Releasing the gauge inside the body generator is not enough: when a client
    disconnects before the first iteration the generator never starts and its
    finally block never runs. The response object's __call__ always runs, so it
    is the reliable place to decrement once and to close the body iterator.
    """

    def __init__(self, *args, stats: ProxyStats, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._stats = stats

    async def stream_response(self, send) -> None:
        # Fetch the first upstream bytes while the HTTP status can still change.
        try:
            first = await anext(self.body_iterator, b"")
        except HTTPException as exc:
            error = JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
            await send({"type": "http.response.start", "status": error.status_code, "headers": error.raw_headers})
            await send({"type": "http.response.body", "body": error.body})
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
            self._stats.inflight = max(0, self._stats.inflight - 1)
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except asyncio.CancelledError:
                    logger.debug("Streaming body close was cancelled")
                except Exception:
                    logger.debug("Failed to close the streaming body iterator", exc_info=True)


###############################################################################
# Public routes
###############################################################################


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


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    stats = _get_stats()
    stats.inflight += 1
    streaming_handed_off = False
    try:
        try:
            req_data = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
        if not isinstance(req_data, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        req_id = request.headers.get("x-request-id", str(uuid.uuid4()))

        p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
        # P returns a single KV allocation. Multiple D children cannot
        # independently consume and release the same remote blocks.
        if p_url and (req_data.get("n") not in (None, 1) or req_data.get("use_beam_search")):
            raise HTTPException(status_code=400, detail="Separate P and D require n=1 and no beam search")
        d_url = random.choice(app.state.d_urls)

        is_streaming = req_data.get("stream", False)

        if is_streaming:
            # Validate before StreamingResponse sends HTTP 200 and starts the generator.
            extract_mm_items(req_data)
            response = _TrackedStreamingResponse(
                forward_stream(req_data, req_id, p_url, d_url),
                media_type="text/event-stream",
                stats=stats,
            )
            # The tracked response releases the gauge at the ASGI boundary.
            streaming_handed_off = True
            return response
        result = await _forward_non_stream_while_connected(request, req_data, req_id, p_url, d_url)
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in chat_completions endpoint: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Request processing error: {str(e)}") from e
    finally:
        if not streaming_handed_off:
            stats.inflight = max(0, stats.inflight - 1)


@app.get("/v1/models")
async def list_models():
    if decode_session is None:
        raise HTTPException(status_code=500, detail="Decode session not initialized")
    async with decode_session.get(f"{app.state.d_urls[0]}/v1/models") as resp:
        resp.raise_for_status()
        return await resp.json()


@app.get("/health")
async def health_check():
    async def cluster(urls, session, *, encoder=False):
        if not urls:
            return "empty"
        results = await asyncio.gather(*(_peer_healthy(url, session) for url in urls))
        if encoder and app.state.encoder_failure_cooldown_seconds > 0:
            for url, healthy in zip(urls, results):
                if healthy:
                    _clear_encode_failure(url)
                else:
                    _record_encode_failure(url, error="connection")
            if any(results):
                return "healthy" if all(results) else "degraded"
        return "healthy" if all(results) else "unhealthy"

    e_status, p_status, d_status = await asyncio.gather(
        cluster(app.state.e_urls, encode_session, encoder=True),
        cluster(app.state.p_urls, prefill_session),
        cluster(app.state.d_urls, decode_session),
    )
    overall_healthy = e_status in ("healthy", "degraded") and p_status != "unhealthy" and d_status == "healthy"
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
    """Expose Prometheus text metrics for the proxy."""
    return PlainTextResponse(_get_stats().render_prometheus())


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
    parser.add_argument(
        "--encode-timeout-seconds",
        type=float,
        default=0.0,
        help="Encode stage timeout in seconds; 0 = shared overall client timeout (legacy behavior)",
    )
    parser.add_argument(
        "--prefill-timeout-seconds",
        type=float,
        default=0.0,
        help="Prefill stage timeout in seconds; 0 = shared overall client timeout (legacy behavior)",
    )
    parser.add_argument(
        "--decode-timeout-seconds",
        type=float,
        default=0.0,
        help="Decode stage timeout in seconds; 0 = shared overall client timeout (legacy behavior)",
    )
    parser.add_argument(
        "--encoder-failure-cooldown-seconds",
        type=float,
        default=0.0,
        help="Seconds a failed encoder is deprioritized; <=0 disables health-aware routing (default)",
    )
    parser.add_argument(
        "--probe-encoders-on-startup",
        action="store_true",
        default=False,
        help="Probe every encoder /health on startup and fail fast when an instance is unreachable",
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
    app.state.encoder_failure_cooldown_seconds = args.encoder_failure_cooldown_seconds
    app.state.probe_encoders_on_startup = args.probe_encoders_on_startup
    app.state.encode_failures = {}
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
