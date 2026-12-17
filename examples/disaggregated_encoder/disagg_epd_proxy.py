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

Use --encoder-dispatch-mode patch-balanced --preprocessor-config /path/to/model
to estimate inline image workloads using the encoders' Qwen smart-resize
settings. The proxy reads preprocessor_config.json once at startup.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import copy
import json
import logging
import math
import os
import random
import struct
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import aiohttp
import uvicorn
from aiohttp import ClientResponse
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

###############################################################################
# FastAPI app & global state
###############################################################################

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("proxy")

app = FastAPI()
encode_session: aiohttp.ClientSession | None = None
prefill_session: aiohttp.ClientSession | None = None
decode_session: aiohttp.ClientSession | None = None

###############################################################################
# Utils
###############################################################################


MM_TYPES = {"image_url", "audio_url", "input_audio"}


class EncoderDispatchMode(str, Enum):
    SINGLE = "single"
    FANOUT = "fanout"
    PATCH_BALANCED = "patch-balanced"


# Probe progressively larger prefixes for JPEGs with long metadata. Cap the
# raw Base64 characters read per image, including any MIME line breaks.
_HEADER_LIMITS = (1024, 4096, 16384, 65536)
# JPEG Start Of Frame markers carrying image dimensions, including baseline
# (SOF0) and progressive (SOF2). Skip non-frame markers such as DHT (0xC4).
_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


@dataclass(frozen=True)
class PatchGeometry:
    patch_size: int
    resize_factor: int
    min_pixels: int
    max_pixels: int

    @classmethod
    def from_path(cls, path: Path) -> PatchGeometry:
        if path.is_dir():
            path = path / "preprocessor_config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("expected a JSON object")
        config = config.get("image_processor", config)
        if not isinstance(config, dict):
            raise ValueError("expected an image_processor object")
        size = config.get("size", {})
        if not isinstance(size, dict):
            raise ValueError("expected a Qwen size object")

        def positive(name: str, value: object) -> int:
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            return value

        patch = positive("patch_size", config.get("patch_size"))
        merge = positive("merge_size", config.get("merge_size", config.get("spatial_merge_size")))
        # Qwen's size keys specify pixel area bounds despite their edge names.
        lower = positive("min_pixels or size.shortest_edge", config.get("min_pixels", size.get("shortest_edge")))
        upper = positive("max_pixels or size.longest_edge", config.get("max_pixels", size.get("longest_edge")))
        if lower > upper:
            raise ValueError("min_pixels must not exceed max_pixels")
        return cls(patch, patch * merge, lower, upper)


def _image_size(data: bytes) -> tuple[int, int] | None:
    """Read width and height from an image prefix without decoding pixels."""
    if data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") and len(data) >= 24:
        return struct.unpack_from(">II", data, 16)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        if data[12:16] == b"VP8X":
            return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
        if data[12:16] == b"VP8L" and data[20] == 0x2F:
            size = int.from_bytes(data[21:25], "little")
            return 1 + (size & 0x3FFF), 1 + ((size >> 14) & 0x3FFF)
        if data[12:16] == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            width, height = struct.unpack_from("<HH", data, 26)
            return width & 0x3FFF, height & 0x3FFF
    if not data.startswith(b"\xff\xd8"):
        return None
    # Skip JPEG metadata up to the first start-of-frame marker.
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos == len(data):
            break
        marker = data[pos]
        pos += 1
        # TEM, RST0..RST7 and SOI stand alone and have no length field.
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue
        # Stop at EOI or SOS. Never scan entropy-coded bytes for a frame header.
        if marker in (0x00, 0xD9, 0xDA) or pos + 2 > len(data):
            break
        length = int.from_bytes(data[pos : pos + 2], "big")
        if length < 2:
            break
        if marker in _JPEG_SOF:
            if length < 8 or pos + 7 > len(data):
                break
            height, width = struct.unpack_from(">HH", data, pos + 3)
            return width, height
        pos += length
    return None


def _estimate_patches(item: dict, geometry: PatchGeometry) -> int | None:
    if item.get("type") != "image_url":
        return None
    url = item.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return None
    start = url.find(",", 0, 128) + 1
    if not url[:start].endswith(";base64,"):
        return None
    for limit in _HEADER_LIMITS:
        at_end = start + limit >= len(url)
        try:
            # Strip only ASCII whitespace within the bounded prefix. Decode
            # complete quartets mid-stream and repair missing padding only at EOF.
            prefix = b"".join(url[start : start + limit].encode("ascii").split())
            if at_end:
                prefix += b"=" * (-len(prefix) % 4)
            else:
                prefix = prefix[: len(prefix) // 4 * 4]
            data = base64.b64decode(prefix, validate=True)
        except (ValueError, binascii.Error):
            return None
        size = _image_size(data)
        if size:
            break
        if at_end or (len(data) >= 30 and not data.startswith(b"\xff\xd8")):
            return None
    else:
        return None
    width, height = size
    if min(size) <= 0 or max(size) > 200 * min(size):
        return None
    # Estimate pre-merge patches after Qwen smart resize. The encoder still
    # validates the image and applies its actual preprocessing configuration.
    factor = geometry.resize_factor
    w, h = round(width / factor) * factor, round(height / factor) * factor
    if w * h > geometry.max_pixels:
        scale = math.sqrt(width * height / geometry.max_pixels)
        w, h = (max(factor, math.floor(x / scale / factor) * factor) for x in size)
    elif w * h < geometry.min_pixels:
        scale = math.sqrt(geometry.min_pixels / (width * height))
        w, h = (math.ceil(x * scale / factor) * factor for x in size)
    return (w // geometry.patch_size) * (h // geometry.patch_size)


def _patch_targets(items: list[dict], urls: list[str], start: int, geometry: PatchGeometry) -> list[str]:
    """Place large images first and return destinations in the original item order."""
    weights = []
    for item in items:
        weight = _estimate_patches(item, geometry)
        if weight is None:
            # Keep the rotating start even when the whole request falls back to round-robin.
            return [urls[(start + i) % len(urls)] for i in range(len(items))]
        weights.append(weight)
    n = len(urls)
    cap = (len(items) + n - 1) // n
    # Loads cover this request only. All encoders start tied, so the first
    # encoder in the rotated order receives the largest image.
    loads = [0] * n
    counts = [0] * n
    order = [(start + i) % n for i in range(n)]
    targets = [""] * len(items)
    for idx in sorted(range(len(items)), key=weights.__getitem__, reverse=True):
        rank = min((i for i in order if counts[i] < cap), key=loads.__getitem__)
        counts[rank] += 1
        loads[rank] += weights[idx]
        targets[idx] = urls[rank]
    return targets


def extract_mm_items(request_data: dict) -> list[dict]:
    """
    Return *all* image/audio items that appear anywhere in `messages`.

    Each returned dict looks like:
        { "type": "image_url", "image_url": {...} }
    """
    items: list[dict] = []
    for msg in request_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") in MM_TYPES:
                items.append(item)
    return items


async def _encode_fanout(
    orig_request: dict,
    e_urls: list[str],
    req_id: str,
    *,
    patch_balanced: bool = False,
):
    logger.info("[%s] Processing multimodal items...", req_id)

    mm_items = extract_mm_items(orig_request)
    if not mm_items:
        logger.info("[%s] No multimodal items, skipping encoder", req_id)
        return  # nothing to do

    logger.info("[%s] got %d multimodal items...", req_id, len(mm_items))

    tasks = []

    if not e_urls:
        raise HTTPException(status_code=503, detail="No encoder servers available")
    if patch_balanced:
        # Keep the cursor update local to this proxy, with no await between read and write.
        start = getattr(app.state, "patch_cursor", 0)
        url_cycle = _patch_targets(mm_items, e_urls, start, app.state.patch_geometry)
        # Advance one encoder per request so each takes a turn with the largest image.
        # With 16 images and 8 encoders, advancing by 16 would always pick the same one.
        app.state.patch_cursor = (start + 1) % len(e_urls)
    else:
        url_cycle = [e_urls[i % len(e_urls)] for i in range(len(mm_items))]

    for idx, (item, target_url) in enumerate(zip(mm_items, url_cycle)):
        # Derive a *child* request id:  <parent>:<index>:<random-short>
        child_req_id = f"{req_id}:{idx}:{uuid.uuid4().hex[:6]}"
        headers = {"x-request-id": child_req_id}

        encoder_req = {
            # You *may* need to keep additional fields
            "model": orig_request.get("model"),
            "messages": [
                {"role": "user", "content": [item]},
            ],
            # Only need 1 token so the server actually runs the encoder path
            "max_tokens": 1,
            "stream": False,
        }
        if encode_session is None:
            raise HTTPException(status_code=500, detail="Encode session not initialized")
        tasks.append(
            encode_session.post(
                f"{target_url}/v1/chat/completions",
                json=encoder_req,
                headers=headers,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Fail fast if any sub-request failed
    for idx, r in enumerate(results):
        if isinstance(r, Exception):
            logger.error(
                "[%s] Encoder request #%d raised exception: %s",
                req_id,
                idx,
                r,
                exc_info=r,
            )
            error_detail = str(r)
            if hasattr(r, "status"):
                error_detail = f"Status: {r.status}, Error: {error_detail}"
            elif hasattr(r, "status_code"):
                error_detail = f"Status: {r.status_code}, Error: {error_detail}"
            raise HTTPException(status_code=502, detail=f"Encoder request failed: {error_detail}")
        if isinstance(r, ClientResponse):
            if hasattr(r, "status") and r.status != 200:
                try:
                    detail = await r.text()
                except Exception:
                    detail = "<unable to read body>"
                logger.error(
                    "[%s] Encoder request #%d returned status %s: %s",
                    req_id,
                    idx,
                    r.status,
                    detail,
                )
                raise HTTPException(
                    status_code=r.status,
                    detail=f"Encoder request failed: {detail}",
                )

    logger.info("[%s] All %d encoder requests completed successfully", req_id, len(mm_items))


async def _encode_single_request(
    orig_request: dict,
    e_url: str,
    req_id: str,
) -> None:
    """
    1. Build one request *per MM item* with all text removed.
    2. Send them concurrently to the encode cluster.
    3. Raise if any of them fails.
    """
    logger.info("[%s] Processing multimodal items...", req_id)

    request_data = copy.deepcopy(orig_request)
    headers = {"x-request-id": req_id}
    request_data["max_tokens"] = 1
    request_data["stream"] = False
    request_data.pop("stream_options", None)
    if "max_completion_tokens" in request_data:
        request_data["max_completion_tokens"] = 1

    try:
        if encode_session is None:
            raise HTTPException(status_code=500, detail="Encode session not initialized")

        encode_response = await encode_session.post(f"{e_url}/v1/chat/completions", json=request_data, headers=headers)
        encode_response.raise_for_status()

        if encode_response.status != 200:
            encode_text = await encode_response.text()
            raise HTTPException(
                status_code=encode_response.status,
                detail={"error": "Encoder request failed", "message": encode_text},
            )
        logger.debug("Encoder processing completed successfully for req_id: %s", req_id)

        return encode_response

    except Exception as e:
        logger.error("Encoder processing failed: %s", str(e))
        raise HTTPException(
            status_code=500,
            detail={"error": "Encoder processing error", "message": str(e)},
        ) from e

    logger.info("[%s] Encoder request completed successfully", req_id)


async def fanout_encoder_primer(
    orig_request: dict,
    req_id: str,
):
    mode = app.state.encoder_dispatch_mode

    if mode == EncoderDispatchMode.SINGLE:
        e_url = random.choice(app.state.e_urls)
        await _encode_single_request(orig_request, e_url, req_id)

    elif mode == EncoderDispatchMode.FANOUT:
        await _encode_fanout(orig_request, app.state.e_urls, req_id)
    elif mode == EncoderDispatchMode.PATCH_BALANCED:
        await _encode_fanout(orig_request, app.state.e_urls, req_id, patch_balanced=True)

    else:
        raise RuntimeError(f"Unknown encoder dispatch mode: {mode}")


async def maybe_prefill(
    req_data: dict,
    p_url: str,
    req_id: str,
) -> dict:
    """
    - Do prefill-only task if p_url exist;
    - Return modified request data with kv transfer params (for nixl connector)
    - Else, skip and return the original request data for decode
    """
    if p_url:
        logger.info("[%s] Processing through prefill: %s", req_id, p_url)

        prefill_response = await process_prefill_stage(req_data, p_url, req_id)
        if isinstance(prefill_response, ClientResponse):
            # for nixl connector to facilitate kv transfer...
            prefill_response_json = await prefill_response.json()
            kv_transfer_params = prefill_response_json.get("kv_transfer_params", {})
            if kv_transfer_params:
                req_data["kv_transfer_params"] = kv_transfer_params
        return req_data
    else:
        return req_data


async def process_prefill_stage(
    req_data: dict,
    p_url: str,
    req_id: str,
) -> ClientResponse:
    """Process request through Prefill stage and return kv_transfer_params"""
    logger.info("[%s] Sending prefill request to: %s", req_id, p_url)

    prefill_request = req_data.copy()
    prefill_request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    prefill_request["stream"] = False
    prefill_request["max_tokens"] = 1
    if "max_completion_tokens" in prefill_request:
        prefill_request["max_completion_tokens"] = 1
    if "stream_options" in prefill_request:
        del prefill_request["stream_options"]

    headers = {"x-request-id": req_id}
    try:
        if prefill_session is None:
            raise HTTPException(status_code=500, detail="Prefill session not initialized")

        prefill_response = await prefill_session.post(
            f"{p_url}/v1/chat/completions", json=prefill_request, headers=headers
        )
        prefill_response.raise_for_status()

        if prefill_response.status != 200:
            error_text = await prefill_response.text()
            logger.error(
                "[%s] Prefill request failed with status %d: %s",
                req_id,
                prefill_response.status,
                error_text,
            )
            raise HTTPException(
                status_code=prefill_response.status,
                detail={"error": "Prefill request failed", "message": error_text},
            )
        logger.info("[%s] Prefill request completed successfully", req_id)

        return prefill_response

    except Exception as e:
        logger.error("Prefill processing failed: %s", str(e))
        raise HTTPException(
            status_code=500,
            detail={"error": "Prefill processing error", "message": str(e)},
        ) from e


def has_mm_input(request_data: dict):
    if "messages" not in request_data:
        return False
    for message in request_data["messages"]:
        if not isinstance(message.get("content"), list):
            continue
        for content_item in message["content"]:
            if content_item.get("type") in ["image_url", "audio_url", "input_audio"]:
                return True
    return False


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


async def forward_non_stream(req_data: dict, req_id: str, p_url: str, d_url: str) -> dict:
    try:
        # Step 1: Process through Encoder instance (if has MM input)
        async def run_encoder():
            await fanout_encoder_primer(req_data, req_id)

        if has_mm_input(req_data):
            await non_stream_retry_wrap(run_encoder)

        # Step 2: Process through Prefill instance
        async def run_prefill():
            return await maybe_prefill(req_data, p_url, req_id)

        req_data = await non_stream_retry_wrap(run_prefill)

        async def run_decode_non_stream():
            # Step 3: Process through Decode instance
            logger.info("[%s] Forwarding to decode: %s", req_id, d_url)
            headers = {"x-request-id": req_id}

            # Non-streaming response
            if decode_session is None:
                raise HTTPException(status_code=500, detail="Decode session not initialized")

            async with decode_session.post(f"{d_url}/v1/chat/completions", json=req_data, headers=headers) as resp:
                resp.raise_for_status()
                return await resp.json()

        return await non_stream_retry_wrap(run_decode_non_stream)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_non_stream: %s", req_id, str(e))
        raise HTTPException(status_code=500, detail=f"Proxy error: {str(e)}") from e


async def stream_retry_wrap(forward_func, max_retries: int = 3, delay: float = 0.001):
    last_exc = None
    first_chunk_sent = False
    for attempt in range(max_retries):
        try:
            async for chunk in forward_func():
                first_chunk_sent = True
                yield chunk
            return
        except Exception as e:
            if first_chunk_sent:
                raise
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


async def forward_stream(req_data: dict, req_id: str, p_url: str, d_url: str) -> AsyncIterator[str]:
    try:
        # Step 1: Process through Encoder instance (if has MM input)
        async def run_encoder():
            await fanout_encoder_primer(req_data, req_id)

        if has_mm_input(req_data):
            await non_stream_retry_wrap(run_encoder)

        # Step 2: Process through Prefill instance
        async def run_prefill():
            return await maybe_prefill(req_data, p_url, req_id)

        req_data = await non_stream_retry_wrap(run_prefill)

        async def run_decode_stream():
            # Step 3: Process through Decode instance
            logger.info("[%s] Starting streaming from decode: %s", req_id, d_url)
            headers = {"x-request-id": req_id}

            # Streaming response
            if decode_session is None:
                raise HTTPException(status_code=500, detail="Decode session not initialized")

            async with decode_session.post(
                f"{d_url}/v1/chat/completions",
                json=req_data,
                headers=headers,
            ) as resp:
                resp.raise_for_status()
                async for chunk in resp.content.iter_chunked(1024):
                    if chunk:
                        yield chunk.decode("utf-8", errors="ignore")

            logger.info("[%s] Streaming completed", req_id)

        async for chunk in stream_retry_wrap(run_decode_stream):
            yield chunk

    except HTTPException:
        logger.exception("[%s] HTTPException in forward_stream", req_id)
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_stream: %s", req_id, str(e))
        raise HTTPException(status_code=500, detail=f"Proxy streaming error: {str(e)}") from e


###############################################################################
# Public routes
###############################################################################


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        req_data = await request.json()
        req_id = request.headers.get("x-request-id", str(uuid.uuid4()))

        p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
        d_url = random.choice(app.state.d_urls)

        is_streaming = req_data.get("stream", False)

        if is_streaming:
            return StreamingResponse(
                forward_stream(req_data, req_id, p_url, d_url),
                media_type="text/event-stream",
            )
        result = await forward_non_stream(req_data, req_id, p_url, d_url)
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in chat_completions endpoint: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Request processing error: {str(e)}") from e


@app.get("/v1/models")
async def list_models():
    if decode_session is None:
        raise HTTPException(status_code=500, detail="Decode session not initialized")
    async with decode_session.get(f"{app.state.d_urls[0]}/v1/models") as resp:
        resp.raise_for_status()
        return await resp.json()


@app.get("/health")
async def health_check():
    async def healthy(urls, session):
        if not urls:
            return "empty"
        for u in urls:
            try:
                if session is None:
                    return "unhealthy"
                async with session.get(f"{u}/health") as resp:
                    resp.raise_for_status()
            except Exception:
                return "unhealthy"
        return "healthy"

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


def main():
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
        choices=[mode.value for mode in EncoderDispatchMode],
        default="single",
        help="single (one request), fanout (round-robin per item), or patch-balanced "
        "(estimated Qwen image patches, requires --preprocessor-config)",
    )
    parser.add_argument(
        "--preprocessor-config",
        type=Path,
        help="Local encoder model directory or path to its preprocessor_config.json for patch-balanced routing.",
    )

    args = parser.parse_args()
    if args.encoder_dispatch_mode == EncoderDispatchMode.PATCH_BALANCED:
        if args.preprocessor_config is None:
            parser.error("--preprocessor-config is required for patch-balanced routing")
        try:
            app.state.patch_geometry = PatchGeometry.from_path(args.preprocessor_config)
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --preprocessor-config {args.preprocessor_config}: {exc}")
        logger.info("Encoder patch geometry from %s: %s", args.preprocessor_config, app.state.patch_geometry)
    app.state.e_urls = [u.strip() for u in args.encode_servers_urls.split(",") if u.strip()]
    app.state.d_urls = [u.strip() for u in args.decode_servers_urls.split(",") if u.strip()]
    # handle prefill instances
    if args.prefill_servers_urls.lower() in ("disable", "none", ""):
        app.state.p_urls = []
        logger.info("Disaggregated prefill phase explicitly disabled by user. Running E + PD...")
    else:
        app.state.p_urls = [u.strip() for u in args.prefill_servers_urls.split(",") if u.strip()]
        logger.info("Disaggregated prefill phase is enabled. Running E + P + D...")

    app.state.encoder_dispatch_mode = EncoderDispatchMode(args.encoder_dispatch_mode)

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
    )


if __name__ == "__main__":
    main()
