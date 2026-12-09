import json
from functools import partial

from tests.SIT.cases.features.api_test_client import (
    INVALID_REQUEST_STATUSES,
    UNKNOWN_MODEL,
    UNKNOWN_MODEL_STATUSES,
    ApiCase,
    assert_request_error,
    parse_sse,
)

RESPONSES_PATH = "/v1/responses"
TEXT_OUTPUT_BUDGET = 1024
TRUNCATED_OUTPUT_BUDGET = 1
TERMINAL_EVENTS = {"response.completed", "response.incomplete", "response.failed", "error"}
WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the weather in a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": True,
}


def completed_text(response: dict) -> str:
    assert response["object"] == "response" and response["status"] == "completed", response
    text = "".join(
        part["text"]
        for item in response["output"]
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    )
    assert text.strip(), response
    return text


def terminal_response(events: list[dict], expected: str) -> dict:
    assert events[0]["type"] == "response.created", events[0]
    terminal = [event for event in events if event["type"] in TERMINAL_EVENTS]
    assert [event["type"] for event in terminal] == [expected], terminal
    assert terminal[0] is events[-1], "SSE events received after the terminal response"
    return terminal[0]["response"]


def assert_text_response(raw: bytes, _content_type: str, *, marker: str = "") -> None:
    text = completed_text(json.loads(raw))
    assert marker in text, text


def assert_json_response(raw: bytes, _content_type: str) -> None:
    text = completed_text(json.loads(raw))
    assert json.loads(text) == {"city": "北京"}, text


def assert_streamed_text(raw: bytes, content_type: str) -> None:
    events = parse_sse(raw, content_type)
    text = completed_text(terminal_response(events, "response.completed"))
    deltas = "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta")
    assert deltas == text, (deltas, text)


def assert_truncated_response(response: dict) -> None:
    assert response["status"] == "incomplete", response
    assert response["incomplete_details"]["reason"] == "max_output_tokens", response
    assert response["usage"]["output_tokens"] == TRUNCATED_OUTPUT_BUDGET, response


def assert_truncated_json(raw: bytes, _content_type: str) -> None:
    assert_truncated_response(json.loads(raw))


def assert_truncated_stream(raw: bytes, content_type: str) -> None:
    assert_truncated_response(terminal_response(parse_sse(raw, content_type), "response.incomplete"))


def weather_call(response: dict) -> dict:
    assert response["status"] == "completed", response
    calls = [item for item in response["output"] if item["type"] == "function_call"]
    assert len(calls) == 1, calls
    call = calls[0]
    assert call["id"] and call["call_id"] and call["name"] == WEATHER_TOOL["name"], call
    assert "new york" in json.loads(call["arguments"])["city"].lower(), call
    return call


def assert_tool_response(raw: bytes, _content_type: str) -> None:
    weather_call(json.loads(raw))


def assert_streamed_tool(raw: bytes, content_type: str) -> None:
    events = parse_sse(raw, content_type)
    response = terminal_response(events, "response.completed")
    call = weather_call(response)
    arguments = [event for event in events if event["type"].startswith("response.function_call_arguments.")]
    assert arguments and arguments[-1]["type"] == "response.function_call_arguments.done", arguments
    assert all(response["output"][event["output_index"]]["id"] == event["item_id"] == call["id"] for event in arguments)
    deltas = arguments[:-1]
    assert deltas and all(event["type"] == "response.function_call_arguments.delta" for event in deltas), arguments
    assert "".join(event["delta"] for event in deltas) == arguments[-1]["arguments"] == call["arguments"], arguments


def responses_cases(model: str) -> list[ApiCase]:
    payload = {
        "model": model,
        "input": "Briefly explain what Python is.",
        "max_output_tokens": TEXT_OUTPUT_BUDGET,
        "store": False,
        "stream": False,
    }
    marker = "MOTOR-924"
    history_request = {
        **payload,
        "input": [
            {"role": "user", "content": f"Remember this test code: {marker}."},
            {"role": "assistant", "content": "I will remember the test code."},
            {"role": "user", "content": [{"type": "input_text", "text": "What was the test code?"}]},
        ],
    }
    json_request = {
        **payload,
        "instructions": "Reply only with a JSON object containing the given city. Keep the original characters.",
        "input": "Return a JSON object with the key city and the value 北京.",
        "text": {"format": {"type": "json_object"}},
    }
    tool_request = {
        **payload,
        "input": "Use the weather tool for New York.",
        "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "function", "name": WEATHER_TOOL["name"]},
    }
    truncated = {**payload, "max_output_tokens": TRUNCATED_OUTPUT_BUDGET}
    return [
        ApiCase("text", payload, assert_text_response),
        ApiCase("stream", {**payload, "stream": True}, assert_streamed_text),
        ApiCase("history", history_request, partial(assert_text_response, marker=marker)),
        ApiCase("json_object", json_request, assert_json_response),
        ApiCase("tool", tool_request, assert_tool_response),
        ApiCase("tool_stream", {**tool_request, "stream": True}, assert_streamed_tool),
        ApiCase("truncated", {**truncated, "stream": True}, assert_truncated_stream),
        ApiCase("truncated_nonstream", truncated, assert_truncated_json),
        ApiCase("after_truncation", payload, assert_text_response),
        ApiCase(
            "invalid_max_output_tokens",
            {**payload, "max_output_tokens": -1},
            assert_request_error,
            INVALID_REQUEST_STATUSES,
        ),
        ApiCase("unknown_model", {**payload, "model": UNKNOWN_MODEL}, assert_request_error, UNKNOWN_MODEL_STATUSES),
        ApiCase("after_errors", payload, assert_text_response),
    ]
