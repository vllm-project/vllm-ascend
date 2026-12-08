# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest
from transformers import PreTrainedTokenizerBase
from vllm.config.model import ModelConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.renderers import ChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.hf import CachedHfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.tool_parsers import ToolParserManager

from vllm_ascend.patch.platform import patch_qwen4_frontend
from vllm_ascend.patch.platform._qwen4_frontend import (
    Qwen4EngineToolParser,
    Qwen4ParserReasoningAdapter,
    Qwen4Renderer,
    _reorder_tool_results,
)

_VOCAB: dict[str, int] = {
    "<think>": 200,
    "</think>": 201,
    "<tool_call>": 202,
    "</tool_call>": 203,
}


def _make_mock_tokenizer(vocab: dict[str, int]) -> MagicMock:
    id_to_text = {v: k for k, v in vocab.items()}
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.get_vocab.return_value = dict(vocab)
    tokenizer.decode.side_effect = lambda ids: "".join(id_to_text.get(i, chr(i) if i < 128 else f"<{i}>") for i in ids)
    tokenizer.all_special_tokens = list(vocab.keys())
    tokenizer.all_special_ids = list(vocab.values())
    return tokenizer


def _make_delegating_request() -> MagicMock:
    req = MagicMock(spec=ChatCompletionRequest)
    req.tools = []
    req.tool_choice = "auto"
    req.include_reasoning = True
    return req


class StubTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **kwargs,
    ) -> list[int]:
        self.conversations.append(conversation)
        call = dict(
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        self.calls.append({key: value for key, value in call.items() if value is not None} | kwargs)
        return [7, 8, 9]


class PooledStubTokenizer(StubTokenizer, ThreadSafeHFTokenizerMixin):
    def apply_chat_template(self, *args, **kwargs) -> list[int]:
        return super().apply_chat_template(*args, **kwargs)


class GenericHFTokenizer:
    apply_chat_template = PreTrainedTokenizerBase.apply_chat_template


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "qwen4_exp"


@dataclass(slots=True)
class MockModelConfig:
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    hf_config: MockHFConfig = field(default_factory=MockHFConfig)
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


def _make_renderer(tokenizer: Any) -> Qwen4Renderer:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    return Qwen4Renderer(config, tokenizer)  # type: ignore[arg-type]


def test_qwen4_frontend_registries_are_registered() -> None:
    patch_qwen4_frontend.apply_qwen4_frontend_patch()

    assert TokenizerRegistry.load_tokenizer_cls("qwen4") is CachedHfTokenizer
    assert RENDERER_REGISTRY.load_renderer_cls("qwen4") is Qwen4Renderer
    assert ReasoningParserManager.get_reasoning_parser("qwen4") is Qwen4ParserReasoningAdapter
    tool_parser_cls = ToolParserManager.get_tool_parser("qwen4")
    assert tool_parser_cls is Qwen4EngineToolParser
    assert tool_parser_cls.structural_tag_model == "qwen_3_coder"

    tokenizer = StubTokenizer()
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    renderer = RENDERER_REGISTRY.load_renderer("qwen4", config, tokenizer)  # type: ignore[arg-type]
    assert isinstance(renderer, Qwen4Renderer)


def test_qwen4_frontend_patch_preserves_upstream_registrations(monkeypatch) -> None:
    sentinel_tok = ("vllm.tokenizers.upstream_sentinel", "SentinelTokenizer")
    sentinel_renderer = ("vllm.renderers.upstream_sentinel", "SentinelRenderer")
    sentinel_reasoning = ("vllm.reasoning.upstream_sentinel", "SentinelReasoning")
    sentinel_tool = ("vllm.tool_parsers.upstream_sentinel", "SentinelTool")

    monkeypatch.setitem(TokenizerRegistry.tokenizers, "qwen4", sentinel_tok)
    monkeypatch.setitem(RENDERER_REGISTRY.renderers, "qwen4", sentinel_renderer)
    monkeypatch.setitem(ReasoningParserManager.lazy_parsers, "qwen4", sentinel_reasoning)
    monkeypatch.setitem(ToolParserManager.lazy_parsers, "qwen4", sentinel_tool)

    patch_qwen4_frontend.apply_qwen4_frontend_patch()

    assert TokenizerRegistry.tokenizers["qwen4"] == sentinel_tok
    assert RENDERER_REGISTRY.renderers["qwen4"] == sentinel_renderer
    assert ReasoningParserManager.lazy_parsers["qwen4"] == sentinel_reasoning
    assert ToolParserManager.lazy_parsers["qwen4"] == sentinel_tool


@pytest.mark.parametrize(
    ("architecture", "initial_mode", "expected_mode"),
    [
        ("Qwen4MoeForConditionalGeneration", "auto", "qwen4"),
        ("Qwen4MoeForConditionalGeneration", "hf", "hf"),
        ("Qwen4ExpForConditionalGeneration", "auto", "auto"),
    ],
)
def test_model_config_auto_selects_qwen4_tokenizer_mode(
    monkeypatch, architecture: str, initial_mode: str, expected_mode: str
) -> None:
    def fake_orig_post_init(self, model_path, *, revision) -> None:
        assert (model_path, revision) == ("checkpoint", "main")
        self._architecture = architecture

    monkeypatch.setattr(ModelConfig, "__post_init__", fake_orig_post_init)
    patch_qwen4_frontend._patch_model_config_tokenizer_mode()
    # Calling a second time must be idempotent and not double-wrap.
    wrapped = ModelConfig.__post_init__
    patch_qwen4_frontend._patch_model_config_tokenizer_mode()
    assert ModelConfig.__post_init__ is wrapped

    fake_cfg = type("FakeModelConfig", (), {"tokenizer_mode": initial_mode})()
    ModelConfig.__post_init__(fake_cfg, "checkpoint", revision="main")  # type: ignore[arg-type]
    assert fake_cfg.tokenizer_mode == expected_mode


def test_apply_chat_template_uses_native_token_ids() -> None:
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    params = ChatParams(
        chat_template_kwargs={
            "tools": tools,
            "tokenize": False,
            "continue_final_message": False,
        }
    )

    token_ids = renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert token_ids == [7, 8, 9]
    kwargs = tokenizer.calls[-1]
    assert kwargs["tokenize"] is True
    assert kwargs["return_dict"] is False
    assert kwargs["tools"] == tools
    assert "chat_template" not in kwargs
    assert "continue_final_message" not in kwargs


def test_apply_chat_template_maps_standard_reasoning_none() -> None:
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "none",
            "enable_thinking": False,
            "documents": [],
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "off"
    assert kwargs["enable_thinking"] is False
    assert "documents" not in kwargs


def test_apply_chat_template_accepts_thinking_alias_and_filters_unknown_kwargs() -> None:
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"thinking": False, "unsupported": "ignored"})

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["enable_thinking"] is False
    assert "thinking" not in kwargs
    assert "unsupported" not in kwargs


def test_apply_chat_template_uses_native_signature_through_pool_wrapper() -> None:
    tokenizer = PooledStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "low",
            "enable_thinking": True,
            "add_generation_prompt": False,
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["enable_thinking"] is True
    assert kwargs["add_generation_prompt"] is False


def test_apply_chat_template_rejects_generic_hf_tokenizer() -> None:
    renderer = _make_renderer(GenericHFTokenizer())
    with pytest.raises(VLLMValidationError, match="native chat encoding"):
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], ChatParams())


@pytest.mark.parametrize("key", ["chat_template", "continue_final_message"])
def test_apply_chat_template_rejects_unsupported_options(key: str) -> None:
    renderer = _make_renderer(StubTokenizer())
    values = {
        "chat_template": "{{ messages }}",
        "continue_final_message": True,
    }
    params = ChatParams(chat_template_kwargs={key: values[key]})
    with pytest.raises(VLLMValidationError, match="Qwen4"):
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)


def test_tool_result_reordering_happens_before_media_collection() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": "{}"}},
                {"id": "b", "function": {"name": "second", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "image-b"},
        {"role": "tool", "tool_call_id": "a", "content": "image-a"},
    ]

    normalized = _reorder_tool_results(messages)

    assert [message["content"] for message in normalized[1:]] == [
        "image-a",
        "image-b",
    ]


def test_tool_result_reordering_keeps_order_when_unresolved() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "unknown", "content": "first-received"},
        {"role": "tool", "tool_call_id": "a", "content": "second-received"},
    ]

    normalized = _reorder_tool_results(messages)

    assert [message["content"] for message in normalized[1:]] == [
        "first-received",
        "second-received",
    ]


def test_sync_and_async_render_return_native_token_ids() -> None:
    messages = [{"role": "user", "content": "hi"}]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            _, prompt = renderer.render_messages(messages, ChatParams())
        else:
            _, prompt = asyncio.run(renderer.render_messages_async(messages, ChatParams()))
        assert prompt == {"prompt_token_ids": [7, 8, 9]}
        assert tokenizer.conversations == [[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]]


def test_render_keeps_native_tool_parts() -> None:
    # The native encoder tokenizes each tool-result part separately, so
    # Jinja-oriented joining must not run.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"x": 1}'},
                },
                {
                    "id": "call-b",
                    "type": "function",
                    "function": {"name": "g", "arguments": "{}"},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-b",
            "content": None,
        },
        {
            "role": "tool",
            "tool_call_id": "call-a",
            "name": "f",
            "content": [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
            ],
        },
    ]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            renderer.render_messages(messages, ChatParams())
        else:
            asyncio.run(renderer.render_messages_async(messages, ChatParams()))
        _, _, tool_a, tool_b = tokenizer.conversations[-1]
        assert tool_a["tool_call_id"] == "call-a"
        assert tool_a["name"] == "f"
        assert tool_a["content"] == [
            {"type": "text", "text": "foo"},
            {"type": "text", "text": "bar"},
        ]
        assert tool_b["tool_call_id"] == "call-b"
        assert tool_b["content"] == []


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", ""])
def test_render_coerces_replayed_malformed_tool_arguments(arguments: str) -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": arguments},
                }
            ],
        },
    ]
    tokenizer = StubTokenizer()
    _make_renderer(tokenizer).render_messages(messages, ChatParams())
    _, assistant = tokenizer.conversations[-1]
    assert assistant["tool_calls"][0]["function"]["arguments"] == {}


@pytest.mark.parametrize(
    ("chat_template_kwargs", "thinking"),
    [
        ({}, True),
        ({"reasoning_effort": "low"}, True),
        ({"reasoning_effort": "off"}, False),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "none", "enable_thinking": False}, False),
        ({"thinking": False}, False),
        ({"thinking": True, "enable_thinking": False}, True),
        ({"thinking": True, "reasoning_effort": "off"}, False),
    ],
)
def test_qwen4_parser_follows_native_thinking_controls(chat_template_kwargs: dict[str, Any], thinking: bool) -> None:
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(_make_mock_tokenizer(_VOCAB), chat_template_kwargs=chat_template_kwargs)
    reasoning, content, _ = parser.parse("ab", _make_delegating_request(), model_output_token_ids=[ord("a"), ord("b")])
    assert (reasoning, content) == (("ab", None) if thinking else (None, "ab"))


def test_qwen4_parser_opens_tool_calls_only_on_control_tokens() -> None:
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    call = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
    wrapped = f"<tool_call>\n{call}</tool_call>"
    request = _make_delegating_request()
    request.tools = [MagicMock()]
    token_text = {v: k for k, v in _VOCAB.items()}

    def make_parser():
        return parser_cls(_make_mock_tokenizer(_VOCAB), chat_template_kwargs={"thinking": False})

    def stream(token_ids: list[int]) -> tuple[str, list[str]]:
        parser = make_parser()
        content, names = "", []
        for i, token_id in enumerate(token_ids):
            delta = parser.parse_delta(
                token_text.get(token_id, chr(token_id)),
                [token_id],
                request,
                prompt_token_ids=[1],
                finished=i == len(token_ids) - 1,
            )
            if delta is None:
                continue
            content += delta.content or ""
            names += [c.function.name for c in delta.tool_calls or [] if c.function]
        return content, [name for name in names if name]

    assert stream([ord(c) for c in call]) == (call, [])
    assert stream([ord(c) for c in wrapped]) == (wrapped, [])
    control = [_VOCAB["<tool_call>"], *map(ord, f"\n{call}"), _VOCAB["</tool_call>"]]
    assert stream(control) == ("", ["f"])

    _, content, tool_calls = make_parser().parse(
        call,
        request,
        enable_auto_tools=True,
        model_output_token_ids=[ord(c) for c in call],
    )
    assert content == call
    assert not tool_calls


@pytest.mark.parametrize(
    ("request_kwargs", "spaces"),
    [({}, False), ({"spaces_between_special_tokens": True}, True)],
)
def test_qwen4_parser_decodes_without_spaces_around_special_tokens(
    request_kwargs: dict[str, Any], spaces: bool
) -> None:
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], **request_kwargs)
    request = parser_cls(_make_mock_tokenizer(_VOCAB)).adjust_request(request)
    params = request.to_sampling_params(max_tokens=8, default_sampling_params={})
    assert params.skip_special_tokens is False
    assert params.spaces_between_special_tokens is spaces

    responses_req = ResponsesRequest(model="m", input="hi", **request_kwargs)
    responses_req = parser_cls(_make_mock_tokenizer(_VOCAB)).adjust_request(responses_req)
    assert responses_req.skip_special_tokens is False
    assert responses_req.spaces_between_special_tokens is spaces


def test_qwen4_parser_standalone_reasoning_and_tool_modes() -> None:
    reasoning_only_cls = ParserManager.get_parser(reasoning_parser_name="qwen4")
    assert reasoning_only_cls is not None
    reasoning_parser = reasoning_only_cls(_make_mock_tokenizer(_VOCAB), chat_template_kwargs={"thinking": True})
    reasoning, content, tool_calls = reasoning_parser.parse(
        "thought</think>answer",
        _make_delegating_request(),
        model_output_token_ids=[
            *map(ord, "thought"),
            _VOCAB["</think>"],
            *map(ord, "answer"),
        ],
    )
    assert (reasoning, content, tool_calls) == ("thought", "answer", [])

    tool_only_cls = ParserManager.get_parser(tool_parser_name="qwen4", enable_auto_tools=True)
    assert tool_only_cls is not None
    request = _make_delegating_request()
    request.tools = [MagicMock()]
    tool_parser = tool_only_cls(_make_mock_tokenizer(_VOCAB))
    call = "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
    _, parsed_content, parsed_tools = tool_parser.parse(
        call,
        request,
        enable_auto_tools=True,
        model_output_token_ids=[
            _VOCAB["<tool_call>"],
            *map(ord, "\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n"),
            _VOCAB["</tool_call>"],
        ],
    )
    assert parsed_content is None
    assert [(tc.name, tc.arguments) for tc in parsed_tools] == [("f", '{"x": "1"}')]


def test_render_delegates_normalize_for_jinja_when_supported_upstream(monkeypatch) -> None:
    from vllm_ascend.patch.platform import _qwen4_frontend

    captured: list[dict[str, Any]] = []

    def fake_parse_chat_messages(
        messages,
        model_config,
        content_format,
        media_io_kwargs=None,
        mm_processor_kwargs=None,
        normalize_for_jinja=True,
    ):
        captured.append({"sync": True, "normalize_for_jinja": normalize_for_jinja})
        return ([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], {"image": ["img"]}, {"image": ["u1"]})

    async def fake_parse_chat_messages_async(
        messages,
        model_config,
        content_format,
        media_io_kwargs=None,
        mm_processor_kwargs=None,
        normalize_for_jinja=True,
    ):
        captured.append({"sync": False, "normalize_for_jinja": normalize_for_jinja})
        return ([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], {"image": ["img"]}, {"image": ["u1"]})

    monkeypatch.setattr(_qwen4_frontend, "parse_chat_messages", fake_parse_chat_messages)
    monkeypatch.setattr(_qwen4_frontend, "parse_chat_messages_async", fake_parse_chat_messages_async)

    renderer = _make_renderer(StubTokenizer())
    _, sync_prompt = renderer.render_messages([{"role": "user", "content": "hi"}], ChatParams())
    _, async_prompt = asyncio.run(renderer.render_messages_async([{"role": "user", "content": "hi"}], ChatParams()))

    assert sync_prompt == {
        "prompt_token_ids": [7, 8, 9],
        "multi_modal_data": {"image": ["img"]},
        "multi_modal_uuids": {"image": ["u1"]},
    }
    assert async_prompt == sync_prompt
    assert captured == [
        {"sync": True, "normalize_for_jinja": False},
        {"sync": False, "normalize_for_jinja": False},
    ]
