import json
from pathlib import Path

import httpx

from tests.SIT.cases.features.api_test_client import capture_request, parse_sse

RESPONSES_PATH = "/v1/responses"
TEXT_OUTPUT_BUDGET = 1024
TRUNCATED_OUTPUT_BUDGET = 1
TERMINAL_EVENTS = {"response.completed", "response.incomplete", "response.failed", "error"}


def assert_completed_text(response: dict) -> None:
    assert response["object"] == "response" and response["status"] == "completed", response
    assert any(
        part["type"] == "output_text" and part.get("text", "").strip()
        for item in response["output"]
        if item["type"] == "message"
        for part in item["content"]
    ), response


def terminal_response(events: list[dict], expected: str) -> dict:
    assert events[0]["type"] == "response.created", events[0]
    terminal = [event for event in events if event["type"] in TERMINAL_EVENTS]
    assert [event["type"] for event in terminal] == [expected], terminal
    assert terminal[0] is events[-1], "SSE events received after the terminal response"
    return terminal[0]["response"]


async def run_responses_checks(client: httpx.AsyncClient, model: str, artifact_dir: Path) -> None:
    payload = {
        "model": model,
        "input": "Briefly explain what Python is.",
        "max_output_tokens": TEXT_OUTPUT_BUDGET,
        "store": False,
        "stream": False,
    }
    raw, _ = await capture_request(client, RESPONSES_PATH, payload, artifact_dir / "text")
    assert_completed_text(json.loads(raw))

    payload["stream"] = True
    raw, content_type = await capture_request(client, RESPONSES_PATH, payload, artifact_dir / "stream")
    events = parse_sse(raw, content_type)
    assert_completed_text(terminal_response(events, "response.completed"))
    assert any(event["type"] == "response.output_text.delta" and event.get("delta") for event in events)

    truncated = {**payload, "max_output_tokens": TRUNCATED_OUTPUT_BUDGET}
    raw, content_type = await capture_request(client, RESPONSES_PATH, truncated, artifact_dir / "truncated")
    response = terminal_response(parse_sse(raw, content_type), "response.incomplete")
    assert response["status"] == "incomplete", response
    assert response["incomplete_details"]["reason"] == "max_output_tokens", response
    assert response["usage"]["output_tokens"] == TRUNCATED_OUTPUT_BUDGET, response

    payload["stream"] = False
    raw, _ = await capture_request(client, RESPONSES_PATH, payload, artifact_dir / "after_truncation")
    assert_completed_text(json.loads(raw))
