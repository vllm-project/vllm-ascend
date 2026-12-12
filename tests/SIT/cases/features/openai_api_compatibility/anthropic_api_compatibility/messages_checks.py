import json
from functools import partial

from tests.SIT.cases.features.openai_api_compatibility.utility.api_test_client import (
    INVALID_REQUEST_STATUSES,
    UNKNOWN_MODEL,
    ApiCase,
    assert_request_error,
    parse_sse,
)

MESSAGES_PATH = "/v1/messages"
MESSAGES_HEADERS = {"anthropic-version": "2023-06-01"}
TEXT_OUTPUT_BUDGET = 1024
TRUNCATED_OUTPUT_BUDGET = 1
TOOL_RESULT_MARKER = "MOTOR-WEATHER-715"
STOP_PREFIX = "MOTOR BEGIN"
STOP_SEQUENCE = " :: "
WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the weather in a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


def assert_text_message(raw: bytes, _content_type: str, *, marker: str = "") -> None:
    message = json.loads(raw)
    assert message["type"] == "message" and message["role"] == "assistant", message
    assert message["stop_reason"] == "end_turn", message
    text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
    assert text.strip() and marker in text, message
    assert message["usage"]["input_tokens"] > 0 and message["usage"]["output_tokens"] > 0, message


def assert_truncated_message(raw: bytes, _content_type: str) -> None:
    message = json.loads(raw)
    assert message["type"] == "message" and message["role"] == "assistant", message
    assert message["stop_reason"] == "max_tokens", message
    assert message["usage"]["output_tokens"] == TRUNCATED_OUTPUT_BUDGET, message


def message_events(raw: bytes, content_type: str, stop_reason: str) -> list[dict]:
    events = parse_sse(raw, content_type, require_event_name=True)
    types = [event["type"] for event in events]
    assert types[0] == "message_start" and types.count("message_start") == 1, types
    assert types[-1] == "message_stop" and types.count("message_stop") == 1, types
    assert "error" not in types, types
    stop_reasons = [event["delta"].get("stop_reason") for event in events if event["type"] == "message_delta"]
    assert [reason for reason in stop_reasons if reason is not None] == [stop_reason], stop_reasons
    return events


def assert_streamed_truncation(raw: bytes, content_type: str) -> None:
    events = message_events(raw, content_type, "max_tokens")
    usage = next(event["usage"] for event in events if event["type"] == "message_delta")
    assert usage["output_tokens"] == TRUNCATED_OUTPUT_BUDGET, usage


def assert_streamed_stop_sequence(raw: bytes, content_type: str) -> None:
    events = message_events(raw, content_type, "stop_sequence")
    stop = next(
        event["delta"]
        for event in events
        if event["type"] == "message_delta" and event["delta"].get("stop_reason") == "stop_sequence"
    )
    assert stop.get("stop_sequence") == STOP_SEQUENCE, stop
    text = "".join(
        event["delta"]["text"]
        for event in events
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta"
    )
    assert text.strip() == STOP_PREFIX, text


def assert_streamed_text(raw: bytes, content_type: str) -> None:
    events = message_events(raw, content_type, "end_turn")
    assert any(
        event["type"] == "content_block_delta"
        and event["delta"]["type"] == "text_delta"
        and event["delta"]["text"].strip()
        for event in events
    ), events


def assert_weather_tool(block: dict) -> None:
    assert block["id"] and block["name"] == WEATHER_TOOL["name"], block
    assert "new york" in block["input"]["city"].lower(), block


def assert_tool_message(raw: bytes, _content_type: str) -> None:
    message = json.loads(raw)
    assert message["stop_reason"] == "tool_use", message
    tools = [block for block in message["content"] if block["type"] == "tool_use"]
    assert len(tools) == 1, tools
    assert_weather_tool(tools[0])


def streamed_tool_block(raw: bytes, content_type: str) -> dict:
    events = message_events(raw, content_type, "tool_use")
    starts = [
        (position, event)
        for position, event in enumerate(events)
        if event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use"
    ]
    assert len(starts) == 1, starts
    start_position, start = starts[0]
    tool_events = [(position, event) for position, event in enumerate(events) if event.get("index") == start["index"]]
    stops = [position for position, event in tool_events if event["type"] == "content_block_stop"]
    assert len(stops) == 1, tool_events
    fragments = [
        (position, event["delta"]["partial_json"])
        for position, event in tool_events
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta"
    ]
    assert fragments and all(start_position < position < stops[0] for position, _ in fragments), tool_events
    tool_input = json.loads("".join(fragment for _, fragment in fragments))
    return {**start["content_block"], "input": tool_input}


def assert_streamed_tool(raw: bytes, content_type: str) -> None:
    assert_weather_tool(streamed_tool_block(raw, content_type))


def tool_result_case(raw: bytes, content_type: str, *, request: dict) -> ApiCase:
    tool = streamed_tool_block(raw, content_type)
    follow_up = {
        **request,
        "stream": False,
        "tool_choice": {"type": "none"},
        "messages": [
            *request["messages"],
            {"role": "assistant", "content": [tool]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tool["id"], "content": TOOL_RESULT_MARKER},
                    {"type": "text", "text": "Repeat the verification code from the tool result exactly."},
                ],
            },
        ],
    }
    return ApiCase("tool_result", follow_up, partial(assert_text_message, marker=TOOL_RESULT_MARKER))


def assert_message_error(raw: bytes, content_type: str, *, error_type: str) -> None:
    assert_request_error(raw, content_type)
    response = json.loads(raw)
    assert response.get("type") == "error" and response["error"]["type"] == error_type, response


def assert_structured_message(raw: bytes, _content_type: str) -> None:
    message = json.loads(raw)
    assert message["stop_reason"] == "end_turn", message
    text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
    assert json.loads(text) == {"city": "Beijing"}, message


def structured_message_case(payload: dict) -> ApiCase:
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }
    request = {
        **payload,
        "messages": [{"role": "user", "content": "Extract the city from: I live in Beijing."}],
        "thinking": {"type": "disabled"},
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    return ApiCase("json_schema", request, assert_structured_message)


def messages_cases(model: str) -> list[ApiCase]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Briefly explain what Python is."}],
        "max_tokens": TEXT_OUTPUT_BUDGET,
        "stream": False,
    }
    marker = "MOTOR-715"
    system_request = {
        **payload,
        "system": f"If asked for the test code, reply with {marker}.",
        "messages": [{"role": "user", "content": "What is the test code?"}],
    }
    tool_request = {
        **payload,
        "messages": [{"role": "user", "content": "Use the weather tool for New York."}],
        "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "tool", "name": WEATHER_TOOL["name"]},
    }
    time_tool = {**WEATHER_TOOL, "name": "get_local_time", "description": "Get the local time in a city."}
    auto_tool_request = {**tool_request, "tools": [time_tool, WEATHER_TOOL], "tool_choice": {"type": "auto"}}
    history_marker = "MOTOR-HISTORY-138"
    history_request = {
        **payload,
        "messages": [
            {"role": "user", "content": f"Remember this code: {history_marker}."},
            {"role": "assistant", "content": "I will remember the code."},
            {"role": "user", "content": [{"type": "text", "text": "What was the code?"}]},
        ],
    }
    stop_request = {
        **payload,
        "messages": [{"role": "user", "content": f"Repeat exactly: {STOP_PREFIX}{STOP_SEQUENCE}MOTOR END"}],
        "stop_sequences": [STOP_SEQUENCE],
        "thinking": {"type": "disabled"},
        "temperature": 0,
        "stream": True,
    }
    invalid_request = partial(assert_message_error, error_type="invalid_request_error")
    return [
        ApiCase("text", payload, assert_text_message),
        ApiCase("stream", {**payload, "stream": True}, assert_streamed_text),
        ApiCase("system", system_request, partial(assert_text_message, marker=marker)),
        ApiCase(
            "system_text_blocks",
            {**system_request, "system": [{"type": "text", "text": system_request["system"]}]},
            partial(assert_text_message, marker=marker),
        ),
        ApiCase("history", history_request, partial(assert_text_message, marker=history_marker)),
        structured_message_case(payload),
        ApiCase("temperature_zero", {**payload, "temperature": 0}, assert_text_message),
        ApiCase("top_p", {**payload, "top_p": 0.7}, assert_text_message),
        ApiCase("tool", tool_request, assert_tool_message),
        ApiCase(
            "tool_stream",
            {**tool_request, "stream": True},
            assert_streamed_tool,
            follow_up=partial(tool_result_case, request=tool_request),
        ),
        ApiCase("tool_auto", auto_tool_request, assert_tool_message),
        ApiCase("truncated", {**payload, "max_tokens": TRUNCATED_OUTPUT_BUDGET}, assert_truncated_message),
        ApiCase(
            "truncated_stream",
            {**payload, "max_tokens": TRUNCATED_OUTPUT_BUDGET, "stream": True},
            assert_streamed_truncation,
        ),
        ApiCase("stop_sequence", stop_request, assert_streamed_stop_sequence),
        ApiCase("invalid_max_tokens", {**payload, "max_tokens": -1}, expected_statuses=(400,)),
        ApiCase(
            "missing_messages",
            {key: value for key, value in payload.items() if key != "messages"},
            expected_statuses=(400,),
        ),
        ApiCase("invalid_messages_type", {**payload, "messages": 42}, expected_statuses=(400,)),
        ApiCase("invalid_temperature", {**payload, "temperature": -1}, invalid_request, INVALID_REQUEST_STATUSES),
        ApiCase("invalid_top_p", {**payload, "top_p": 1.1}, invalid_request, INVALID_REQUEST_STATUSES),
        ApiCase(
            "unknown_model",
            {**payload, "model": UNKNOWN_MODEL},
            partial(assert_message_error, error_type="not_found_error"),
            (404,),
        ),
        ApiCase("after_errors", payload, assert_text_message),
    ]
