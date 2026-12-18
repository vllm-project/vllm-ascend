# SPDX-License-Identifier: Apache-2.0
"""Chat requests, pull allocations and SSE replies for the EPD example."""

import json
from collections.abc import Iterator
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

# Preserve vLLM's field precedence when a UUID is supplied or type is omitted.
_MEDIA_FIELDS = (
    "image_url",
    "image_pil",
    "image_embeds",
    "audio_embeds",
    "video_embeds",
    "audio_url",
    "input_audio",
    "video_url",
)
# SSE accepts LF, CRLF and CR line endings.
_SSE_ENDINGS = (b"\n\n", b"\n\r\n", b"\r\r")
_ADMISSION_REJECTIONS = tuple(
    message + " Please try again later or on a different instance."
    for message in (
        "The engine has faulted and cannot accept new requests.",
        "The engine is currently busy and cannot accept new requests.",
        "The engine has reached its prefill token backlog limit.",
    )
)


def is_admission_rejection(body: bytes) -> bool:
    """Match vLLM's explicit pre-dispatch 503s without importing vLLM in the pull proxy."""
    try:
        error = json.loads(body)["error"]
        return (
            error["type"] == "Service Unavailable"
            and error["code"] == 503
            and error["message"] in _ADMISSION_REJECTIONS
        )
    except (KeyError, TypeError, ValueError):
        return False


class InvalidStageResponse(HTTPException):
    """A possibly accepted POST lost its reply or returned an error. Do not replay it."""

    def __init__(self, detail: str | dict, *, status_code: int = 502) -> None:
        # The OpenAI SDK otherwise retries a 5xx before the first response bytes.
        super().__init__(status_code=status_code, detail=detail, headers={"x-should-retry": "false"})


class _StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    include_usage: bool | None = False


class _RoutingFields(BaseModel):
    n: int | None = 1
    use_beam_search: bool = False
    stream: bool | None = False
    stream_options: _StreamOptions | None = None


def normalize_routing_fields(request: dict) -> dict:
    """Match vLLM 0.34 coercion before choosing a handoff or interpreting the decode stream."""
    params = request.get("kv_transfer_params")
    if isinstance(params, dict) and params.get("do_virtual"):
        raise HTTPException(status_code=400, detail="EPD requires a real KV transfer")
    try:
        normalized = _RoutingFields.model_validate(request)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail="Invalid prompt or generation options") from exc
    # Leave model-specific arguments and omitted defaults to the backend.
    return {**request, **normalized.model_dump(exclude_unset=True)}


def message_parts(payload: dict) -> Iterator[tuple[str, dict]]:
    """Classify parts for routing without rewriting the request sent to the model."""
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="messages must be a list")
    for message in messages:
        if not isinstance(message, dict):
            raise HTTPException(status_code=400, detail="Each message must be an object")
        content = message.get("content")
        if content is None:
            continue
        if isinstance(content, str):
            content = [content]
        if not isinstance(content, list):
            raise HTTPException(status_code=400, detail="Invalid message content")
        for part in content:
            if isinstance(part, str):
                continue
            if not isinstance(part, dict) or not isinstance(part.get("type", ""), str):
                raise HTTPException(status_code=400, detail="Invalid message content part")
            kind = part.get("type", "")
            if not kind or part.get("uuid") is not None:
                for key in _MEDIA_FIELDS:
                    # A video embedding can include its soundtrack in the same part.
                    if key in part and not (kind == "video_embeds" and key == "audio_embeds"):
                        kind = key
                        break
            if kind == "input_image":
                kind = "image_url"
            if kind in _MEDIA_FIELDS:
                yield kind, part


def check_shared_media(kind: str, part: dict) -> None:
    """Separate P and D must process identical media, even with cold processor caches."""
    data = part.get(kind)
    if kind.endswith("_url") and isinstance(data, dict):
        data = data.get("url")
    elif kind == "input_audio" and isinstance(data, dict):
        data = data.get("data")

    if not data:
        raise HTTPException(status_code=400, detail=f"Missing {kind} data for this deployment")
    if kind.endswith("_url") and not (isinstance(data, str) and data.startswith(("data:", "file://"))):
        raise HTTPException(status_code=400, detail="Separate P and D require inline media or a shared file URL")


def one_token_request(request: dict, *, min_tokens: int = 0) -> dict:
    """Keep sampling fan-out on the final stage. Encoder-only cannot run beam search."""
    payload = {**request, "max_tokens": 1, "stream": False}
    payload.pop("stream_options", None)
    payload.pop("use_beam_search", None)
    if "n" in payload:
        payload["n"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    if min_tokens or "min_tokens" in payload:
        payload["min_tokens"] = min_tokens
    return payload


class _PullAllocation(BaseModel):
    """Required Mooncake wire fields. Forward the original dict including connector extensions."""

    model_config = ConfigDict(strict=True, str_min_length=1)
    remote_engine_id: str = Field(pattern=r"^\S+$")
    remote_host: str = Field(pattern=r"^\S+$")
    remote_port: int = Field(gt=0, le=65535)
    remote_block_ids: list[list[NonNegativeInt]]
    do_remote_prefill: bool
    do_remote_decode: bool
    # Virtual transfers complete without filling KV. Never accept one for serving.
    do_virtual: Literal[False] = False
    remote_request_id: str


def validate_pull_allocation(params: dict, expected: str) -> None:
    """Only the matching prefill request may provide blocks for this decode."""
    try:
        allocation = _PullAllocation.model_validate(params)
    except ValidationError as exc:
        raise InvalidStageResponse({"stage": "prefill", "error": "invalid_kv_transfer_params"}) from exc
    actual = allocation.remote_request_id
    # EngineCore normally appends a hyphen and eight hex digits to the external ID.
    base, _, suffix = actual.rpartition("-")
    matches = actual == expected or (
        base == expected and len(suffix) == 8 and all(c in "0123456789abcdef" for c in suffix)
    )
    if (
        not matches
        or not allocation.do_remote_prefill
        or allocation.do_remote_decode
        or not any(allocation.remote_block_ids)
    ):
        raise InvalidStageResponse({"stage": "prefill", "error": "invalid_kv_transfer_params"})


def _finished(choice: dict) -> bool:
    reason = choice.get("finish_reason")
    if reason is None:
        return False
    if not isinstance(reason, str) or not reason or reason in ("error", "abort"):
        raise InvalidStageResponse("Invalid finish reason")
    return True


def parse_stage_response(stage: str, body: bytes, expected_id: str, request: dict) -> dict:
    """Bind a successful JSON response to this request before trusting its contents."""
    try:
        result = json.loads(body)
    except ValueError as exc:
        raise InvalidStageResponse({"stage": stage, "error": "invalid_json"}) from exc
    if not isinstance(result, dict):
        result = {}
    choices = result.get("choices")
    count = request.get("n") or 1
    if (
        result.get("id") != expected_id
        or result.get("error") is not None
        or not isinstance(choices, list)
        or len(choices) != count
        or not all(
            isinstance(c, dict) and type(c.get("index")) is int and isinstance(c.get("message"), dict) and _finished(c)
            for c in choices
        )
        or {c["index"] for c in choices} != set(range(count))
    ):
        raise InvalidStageResponse({"stage": stage, "error": "invalid_stage_response"})
    if stage == "prefill":
        validate_pull_allocation(result.get("kv_transfer_params"), expected_id)
    return result


class _ErrorInfo(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    message: str
    type: str
    param: str | None = None
    code: int = Field(ge=400, lt=600)


class DecodeStreamError(InvalidStageResponse):
    def __init__(self, info: _ErrorInfo) -> None:
        super().__init__(info.model_dump(exclude_unset=True), status_code=info.code)


class SSEBuffer:
    """Validate whole SSE events before forwarding their original bytes."""

    def __init__(self, request: dict, expected_id: str) -> None:
        self._tail = bytearray()
        self._expected_id = expected_id
        self._count = request.get("n") or 1
        self._finished: set[int] = set()
        self._needs_usage = bool((request.get("stream_options") or {}).get("include_usage"))
        self._received_usage = False
        self._done = False

    @property
    def choices_finished(self) -> bool:
        return len(self._finished) == self._count

    @property
    def complete(self) -> bool:
        return self.choices_finished and (not self._needs_usage or self._received_usage)

    def feed(self, chunk: bytes) -> Iterator[bytes]:
        # Hold incomplete JSON and split UTF-8 sequences until the SSE event ends.
        offset = max(0, len(self._tail) - 2)
        self._tail.extend(chunk)
        start = 0
        while True:
            ends = [pos + len(s) for s in _SSE_ENDINGS if (pos := self._tail.find(s, offset)) >= 0]
            if not ends:
                del self._tail[:start]
                return
            offset = min(ends)
            event = bytes(self._tail[start:offset])
            self._validate_event(event)
            yield event
            start = offset

    def finish(self) -> bytes | None:
        tail = bytes(self._tail).strip()
        self._tail.clear()
        if tail:
            self._validate_event(tail)
        if not self.complete:
            raise InvalidStageResponse("Incomplete decode response")
        # The OpenAI SDK dispatches an event only at a blank line.
        return tail + b"\n\n" if tail else None

    def _validate_event(self, raw: bytes) -> None:
        lines = raw.splitlines()
        payload = b"\n".join(line[5:] for line in lines if line.startswith(b"data:")).strip()
        if not payload and all(not line or line.startswith(b":") for line in lines):
            return  # Heartbeat.
        if self._done:
            raise InvalidStageResponse("Unexpected data after [DONE]")
        if payload == b"[DONE]":
            if not self.complete:
                raise InvalidStageResponse("Incomplete decode response")
            self._done = True
            return
        try:
            event = json.loads(payload.decode("utf-8"))
        except ValueError as exc:
            raise InvalidStageResponse("Incomplete decode event") from exc
        # vLLM emits an ErrorResponse without a completion ID on generation failure.
        if isinstance(event, dict) and len(event) == 1 and "error" in event:
            try:
                info = _ErrorInfo.model_validate(event["error"])
            except ValidationError as exc:
                raise InvalidStageResponse("Invalid decode event") from exc
            raise DecodeStreamError(info)
        if not isinstance(event, dict) or event.get("id") != self._expected_id or event.get("error") is not None:
            raise InvalidStageResponse("Invalid decode event")
        choices = event.get("choices")
        if not isinstance(choices, list) or self._received_usage:
            raise InvalidStageResponse("Invalid decode choices")
        if not choices:
            # Continuous per-token usage cannot replace the final aggregate.
            usage = event.get("usage")
            if not self.choices_finished or not isinstance(usage, dict) or not usage:
                raise InvalidStageResponse("Incomplete decode response")
            self._received_usage = True
        for choice in choices:
            index = choice.get("index") if isinstance(choice, dict) else None
            if type(index) is not int or not 0 <= index < self._count or index in self._finished:
                raise InvalidStageResponse("Invalid decode choice index")
            if not isinstance(choice.get("delta"), dict):
                raise InvalidStageResponse("Invalid decode delta")
            if _finished(choice):
                self._finished.add(index)
