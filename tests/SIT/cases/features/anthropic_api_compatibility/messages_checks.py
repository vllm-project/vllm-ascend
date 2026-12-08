import json
from pathlib import Path

import httpx

from tests.SIT.cases.features.api_test_client import capture_request, parse_sse

MESSAGES_PATH = "/v1/messages"
MESSAGES_HEADERS = {"anthropic-version": "2023-06-01"}
TEXT_OUTPUT_BUDGET = 1024
WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the weather in a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


async def run_messages_checks(client: httpx.AsyncClient, model: str, artifact_dir: Path) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Briefly explain what Python is."}],
        "max_tokens": TEXT_OUTPUT_BUDGET,
        "stream": False,
    }
    raw, _ = await capture_request(client, MESSAGES_PATH, payload, artifact_dir / "text", headers=MESSAGES_HEADERS)
    message = json.loads(raw)
    assert message["type"] == "message" and message["role"] == "assistant", message
    assert message["stop_reason"] == "end_turn", message
    assert any(block["type"] == "text" and block.get("text", "").strip() for block in message["content"]), message

    streaming = {**payload, "stream": True}
    raw, content_type = await capture_request(
        client, MESSAGES_PATH, streaming, artifact_dir / "stream", headers=MESSAGES_HEADERS
    )
    events = parse_sse(raw, content_type)
    types = [event["type"] for event in events]
    assert types[0] == "message_start" and types.count("message_start") == 1, types
    assert types[-1] == "message_stop" and types.count("message_stop") == 1, types
    assert "error" not in types, types
    assert any(
        event["type"] == "content_block_delta"
        and event["delta"]["type"] == "text_delta"
        and event["delta"]["text"].strip()
        for event in events
    ), events
    stop_reasons = [event["delta"].get("stop_reason") for event in events if event["type"] == "message_delta"]
    assert [reason for reason in stop_reasons if reason is not None] == ["end_turn"], stop_reasons

    tool_request = {
        **payload,
        "messages": [{"role": "user", "content": "Use the weather tool for New York."}],
        "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "tool", "name": WEATHER_TOOL["name"]},
    }
    raw, _ = await capture_request(client, MESSAGES_PATH, tool_request, artifact_dir / "tool", headers=MESSAGES_HEADERS)
    message = json.loads(raw)
    assert message["stop_reason"] == "tool_use", message
    assert any(
        block["type"] == "tool_use"
        and block["name"] == WEATHER_TOOL["name"]
        and "new york" in block["input"].get("city", "").lower()
        for block in message["content"]
    ), message
