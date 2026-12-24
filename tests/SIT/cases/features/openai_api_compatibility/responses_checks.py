import json
from functools import partial

from tests.SIT.cases.features.openai_api_compatibility.utility.api_test_client import (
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
TOOL_RESULT_MARKER = "MOTOR-WEATHER-614"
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
LOCAL_TIME_TOOL = {**WEATHER_TOOL, "name": "get_local_time", "description": "Get the local time in a city."}


def responses_cases(model: str) -> list[ApiCase]:
    """List the Responses API cases in the order used by the Motor runner."""
    payload = {
        "model": model,
        "input": "Briefly explain what Python is.",
        "max_output_tokens": TEXT_OUTPUT_BUDGET,
        "store": False,
        "stream": False,
    }
    return [
        # Text, history, and structured output.
        case_text(payload),
        case_stream(payload),
        # Re-enable when Weekly uses a vLLM build containing vllm-project/vllm#71191.
        # Without min_tokens, this case can trip Motor's Prefill circuit breaker.
        # case_history(payload),
        case_json_object(payload),
        case_instructions(payload),
        case_json_schema(payload),
        ApiCase("temperature_zero", {**payload, "temperature": 0}, assert_text_response),
        ApiCase("top_p", {**payload, "top_p": 0.7}, assert_text_response),
        # Tool calls.
        case_tool(payload),
        case_tool_stream(payload),
        case_tool_auto(payload),
        case_parallel_tools(payload, enabled=False),
        case_parallel_tools(payload, enabled=True),
        # Output limits and recovery.
        case_truncated(payload),
        case_truncated_nonstream(payload),
        case_after_truncation(payload),
        # Request errors and recovery.
        case_invalid_max_output_tokens(payload),
        case_unknown_model(payload),
        ApiCase("malformed_json", "{", assert_request_error, INVALID_REQUEST_STATUSES),
        ApiCase(
            "missing_model",
            {key: value for key, value in payload.items() if key != "model"},
            assert_request_error,
            INVALID_REQUEST_STATUSES,
        ),
        ApiCase(
            "missing_input",
            {key: value for key, value in payload.items() if key != "input"},
            assert_request_error,
            INVALID_REQUEST_STATUSES,
        ),
        ApiCase("invalid_input_type", {**payload, "input": 42}, assert_request_error, INVALID_REQUEST_STATUSES),
        ApiCase("invalid_temperature", {**payload, "temperature": -1}, assert_request_error, INVALID_REQUEST_STATUSES),
        ApiCase("invalid_top_p", {**payload, "top_p": 1.1}, assert_request_error, INVALID_REQUEST_STATUSES),
        case_after_errors(payload),
    ]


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


def case_text(payload: dict) -> ApiCase:
    return ApiCase("text", payload, assert_text_response)


def case_stream(payload: dict) -> ApiCase:
    return ApiCase("stream", {**payload, "stream": True}, assert_streamed_text)


def case_history(payload: dict) -> ApiCase:
    marker = "MOTOR-924"
    history_request = {
        **payload,
        "input": [
            {"role": "user", "content": f"Remember this test code: {marker}."},
            {"role": "assistant", "content": "I will remember the test code."},
            {"role": "user", "content": [{"type": "input_text", "text": "What was the test code?"}]},
        ],
    }
    return ApiCase("history", history_request, partial(assert_text_response, marker=marker))


def case_json_object(payload: dict) -> ApiCase:
    request = {
        **payload,
        "instructions": "Reply only with a JSON object containing the given city. Keep the original characters.",
        "input": "Return a JSON object with the key city and the value 北京.",
        "text": {"format": {"type": "json_object"}},
    }
    return ApiCase("json_object", request, assert_json_response)


def case_instructions(payload: dict) -> ApiCase:
    marker = "MOTOR-INSTRUCTIONS-641"
    request = {
        **payload,
        "instructions": f"When asked for the verification code, reply with {marker}.",
        "input": "What is the verification code?",
    }
    return ApiCase("instructions", request, partial(assert_text_response, marker=marker))


def assert_json_schema_response(raw: bytes, _content_type: str) -> None:
    result = json.loads(completed_text(json.loads(raw)))
    assert result == {"location": {"city": "北京"}, "conditions": ["clear"]}, result


def case_json_schema(payload: dict) -> ApiCase:
    schema = {
        "type": "object",
        "properties": {
            "location": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
            "conditions": {"type": "array", "items": {"type": "string", "enum": ["clear", "cloudy"]}},
        },
        "required": ["location", "conditions"],
        "additionalProperties": False,
    }
    request = {
        **payload,
        "input": "Report the weather for 北京 with a one-element conditions array containing clear.",
        "text": {"format": {"type": "json_schema", "name": "weather_report", "schema": schema, "strict": True}},
    }
    return ApiCase("json_schema", request, assert_json_schema_response)


def assert_truncated_response(response: dict) -> None:
    assert response["status"] == "incomplete", response
    assert response["incomplete_details"]["reason"] == "max_output_tokens", response
    assert response["usage"]["output_tokens"] == TRUNCATED_OUTPUT_BUDGET, response


def assert_truncated_json(raw: bytes, _content_type: str) -> None:
    assert_truncated_response(json.loads(raw))


def assert_truncated_stream(raw: bytes, content_type: str) -> None:
    assert_truncated_response(terminal_response(parse_sse(raw, content_type), "response.incomplete"))


def case_truncated(payload: dict) -> ApiCase:
    request = {**payload, "max_output_tokens": TRUNCATED_OUTPUT_BUDGET, "stream": True}
    return ApiCase("truncated", request, assert_truncated_stream)


def case_truncated_nonstream(payload: dict) -> ApiCase:
    request = {**payload, "max_output_tokens": TRUNCATED_OUTPUT_BUDGET}
    return ApiCase("truncated_nonstream", request, assert_truncated_json)


def case_after_truncation(payload: dict) -> ApiCase:
    return ApiCase("after_truncation", payload, assert_text_response)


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


def _weather_tool_request(payload: dict) -> dict:
    return {
        **payload,
        "input": "Use the weather tool for New York.",
        "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "function", "name": WEATHER_TOOL["name"]},
    }


def case_tool(payload: dict) -> ApiCase:
    return ApiCase("tool", _weather_tool_request(payload), assert_tool_response)


def case_tool_stream(payload: dict) -> ApiCase:
    request = {**_weather_tool_request(payload), "stream": True}
    return ApiCase("tool_stream", request, assert_streamed_tool, follow_up=partial(tool_result_case, request=request))


def tool_result_case(raw: bytes, content_type: str, *, request: dict) -> ApiCase:
    response = terminal_response(parse_sse(raw, content_type), "response.completed")
    call = weather_call(response)
    follow_up = {
        **request,
        "stream": False,
        "tool_choice": "none",
        "input": [
            {"role": "user", "content": request["input"] + " Report the verification code from the tool result."},
            *response["output"],
            {"type": "function_call_output", "call_id": call["call_id"], "output": TOOL_RESULT_MARKER},
        ],
    }
    return ApiCase("tool_result", follow_up, assert_tool_result_response)


def assert_tool_result_response(raw: bytes, _content_type: str) -> None:
    response = json.loads(raw)
    assert TOOL_RESULT_MARKER in completed_text(response), response
    assert not any(item["type"] == "function_call" for item in response["output"]), response


def case_tool_auto(payload: dict) -> ApiCase:
    request = {**_weather_tool_request(payload), "tools": [LOCAL_TIME_TOOL, WEATHER_TOOL], "tool_choice": "auto"}
    return ApiCase("tool_auto", request, assert_tool_response)


def assert_parallel_tools(raw: bytes, _content_type: str, *, enabled: bool) -> None:
    response = json.loads(raw)
    assert response["status"] == "completed", response
    names = [item["name"] for item in response["output"] if item["type"] == "function_call"]
    expected_names = {WEATHER_TOOL["name"], LOCAL_TIME_TOOL["name"]}
    if enabled:
        assert len(names) == len(expected_names) and set(names) == expected_names, response
    else:
        assert len(names) == 1 and names[0] in expected_names, response


def case_parallel_tools(payload: dict, *, enabled: bool) -> ApiCase:
    request = {
        **payload,
        "input": "Call both tools now: get_weather for Tokyo AND get_local_time for Paris.",
        "tools": [WEATHER_TOOL, LOCAL_TIME_TOOL],
        "tool_choice": "required",
        "parallel_tool_calls": enabled,
        "temperature": 0,
    }
    name = "parallel_tools_enabled" if enabled else "parallel_tools_disabled"
    return ApiCase(name, request, partial(assert_parallel_tools, enabled=enabled))


def case_invalid_max_output_tokens(payload: dict) -> ApiCase:
    request = {**payload, "max_output_tokens": -1}
    return ApiCase("invalid_max_output_tokens", request, assert_request_error, INVALID_REQUEST_STATUSES)


def case_unknown_model(payload: dict) -> ApiCase:
    request = {**payload, "model": UNKNOWN_MODEL}
    return ApiCase("unknown_model", request, assert_request_error, UNKNOWN_MODEL_STATUSES)


def case_after_errors(payload: dict) -> ApiCase:
    return ApiCase("after_errors", payload, assert_text_response)
