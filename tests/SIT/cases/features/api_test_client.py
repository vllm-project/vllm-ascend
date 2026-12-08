import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx

API_REQUEST_TIMEOUT_SECONDS = 120
API_CONNECT_TIMEOUT_SECONDS = 5


async def capture_request(
    client: httpx.AsyncClient,
    path: str,
    payload: dict,
    artifact_dir: Path,
    *,
    headers: dict[str, str] | None = None,
    expected_status: int = 200,
) -> tuple[bytes, str]:
    """Save the request and the response bytes received even on a timeout."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    request_headers = {"X-Request-Id": str(uuid4()), **(headers or {})}
    request_record = {"path": path, "headers": request_headers, "body": payload}
    (artifact_dir / "request.json").write_text(json.dumps(request_record, indent=2), encoding="utf-8")
    metadata = {}
    with (artifact_dir / "response.raw").open("wb") as output:

        async def receive() -> None:
            async with client.stream("POST", path, json=payload, headers=request_headers) as response:
                metadata.update(status=response.status_code, headers=dict(response.headers))
                async for chunk in response.aiter_bytes():
                    output.write(chunk)

        try:
            await asyncio.wait_for(receive(), timeout=API_REQUEST_TIMEOUT_SECONDS)
        finally:
            (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    raw = (artifact_dir / "response.raw").read_bytes()
    assert metadata["status"] == expected_status, (path, metadata["status"], raw[:2000])
    return raw, metadata["headers"].get("content-type", "")


def parse_sse(raw: bytes, content_type: str) -> list[dict]:
    assert content_type.split(";", 1)[0].strip().lower() == "text/event-stream", content_type
    events = []
    data = []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            payload = "\n".join(data)
            if payload != "[DONE]":
                events.append(json.loads(payload))
            data.clear()
    assert not data, "SSE ended with an incomplete frame"
    assert events, "SSE contained no events"
    return events
