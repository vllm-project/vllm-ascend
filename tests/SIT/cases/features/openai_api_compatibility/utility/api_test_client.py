"""Shared HTTP request and response checks for SIT API cases."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import httpx

API_REQUEST_TIMEOUT_SECONDS = 120
API_CONNECT_TIMEOUT_SECONDS = 5
INVALID_REQUEST_STATUSES = (400, 422)
UNKNOWN_MODEL_STATUSES = (400, 404)
UNKNOWN_MODEL = "sit-motor-nonexistent-model"


@dataclass(frozen=True)
class ApiCase:
    name: str
    payload: dict | str
    check: Callable[[bytes, str], None] | None = None
    expected_statuses: tuple[int, ...] = (200,)
    follow_up: Callable[[bytes, str], "ApiCase"] | None = None


class _ResponseMetadata(TypedDict, total=False):
    status: int
    headers: dict[str, str]


async def capture_request(
    client: httpx.AsyncClient,
    path: str,
    payload: dict | str,
    artifact_dir: Path,
    *,
    headers: dict[str, str] | None = None,
    expected_statuses: tuple[int, ...] = (200,),
) -> tuple[bytes, str]:
    """Save the request and the response bytes received even on a timeout."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    request_headers = {"X-Request-Id": str(uuid4()), "Content-Type": "application/json", **(headers or {})}
    request_record = {"path": path, "headers": request_headers, "body": payload}
    (artifact_dir / "request.json").write_text(json.dumps(request_record, indent=2), encoding="utf-8")
    metadata: _ResponseMetadata = {}
    with (artifact_dir / "response.raw").open("wb") as output:

        async def receive() -> None:
            content = payload.encode("utf-8") if isinstance(payload, str) else None
            json_body = payload if isinstance(payload, dict) else None
            async with client.stream(
                "POST", path, headers=request_headers, content=content, json=json_body
            ) as response:
                metadata["status"] = response.status_code
                metadata["headers"] = dict(response.headers)
                async for chunk in response.aiter_bytes():
                    output.write(chunk)

        try:
            await asyncio.wait_for(receive(), timeout=API_REQUEST_TIMEOUT_SECONDS)
        finally:
            (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    raw = (artifact_dir / "response.raw").read_bytes()
    assert metadata["status"] in expected_statuses, (path, metadata["status"], expected_statuses, raw[:2000])
    return raw, metadata["headers"].get("content-type", "")


def assert_request_error(raw: bytes, content_type: str) -> None:
    assert content_type.split(";", 1)[0].strip().lower() == "application/json", content_type
    response = json.loads(raw)
    assert isinstance(response, dict) and "detail" not in response, response
    error = response.get("error")
    assert isinstance(error, dict), response
    for field in ("type", "message"):
        value = error.get(field)
        assert isinstance(value, str) and value.strip(), (field, response)


def parse_sse(raw: bytes, content_type: str, *, require_event_name: bool = False) -> list[dict]:
    assert content_type.split(";", 1)[0].strip().lower() == "text/event-stream", content_type
    events = []
    data = []
    event_name = None
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    for line in text.removesuffix("\n").split("\n"):
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif line.startswith("event:"):
            event_name = line[6:].removeprefix(" ")
        elif not line:
            if data:
                payload = "\n".join(data)
                if payload != "[DONE]":
                    event = json.loads(payload)
                    if require_event_name:
                        assert isinstance(event, dict) and event_name and event_name == event.get("type"), (
                            f"SSE event name {event_name!r} does not match JSON type in {event!r}"
                        )
                    events.append(event)
                data.clear()
            event_name = None
    assert not data, "SSE ended with an incomplete frame"
    assert events, "SSE contained no events"
    return events
