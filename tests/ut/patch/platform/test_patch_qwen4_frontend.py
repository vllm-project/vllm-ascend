# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from transformers import PreTrainedTokenizerBase
from vllm.config import vllm as vllm_config
from vllm.config.model import ModelConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.pooling.base.io_processor import PoolingIOProcessor
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.renderers import ChatParams
from vllm.renderers.base import BaseRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.hf import CachedHfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.tool_parsers import ToolParserManager

from vllm_ascend.patch.platform import patch_qwen4_config, patch_qwen4_renderer
from vllm_ascend.patch.platform.patch_qwen4_config import register_qwen4_frontend
from vllm_ascend.patch.platform.patch_qwen4_parser import (
    Qwen4EngineToolParser,
    Qwen4ParserReasoningAdapter,
)
from vllm_ascend.patch.platform.patch_qwen4_renderer import Qwen4Renderer, _reorder_tool_results
from vllm_ascend.utils import vllm_version_is

_VOCAB = {"<think>": 200, "</think>": 201, "<tool_call>": 202, "</tool_call>": 203}


def _make_mock_tokenizer(vocab: dict[str, int] = _VOCAB) -> MagicMock:
    id_to_text = {v: k for k, v in vocab.items()}
    tok = MagicMock()
    tok.encode.return_value = [1, 2, 3]
    tok.get_vocab.return_value = dict(vocab)
    tok.decode.side_effect = lambda ids: "".join(id_to_text.get(i, chr(i) if i < 128 else f"<{i}>") for i in ids)
    tok.all_special_tokens = list(vocab.keys())
    tok.all_special_ids = list(vocab.values())
    return tok


def _make_req(tools: list[Any] | None = None) -> MagicMock:
    req = MagicMock(spec=ChatCompletionRequest)
    req.tools = tools or []
    req.tool_choice = "auto"
    req.include_reasoning = True
    return req


class StubTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[Any] = []

    def apply_chat_template(
        self,
        conversation: Any,
        tools: Any = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        return_dict: bool = False,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
    ) -> list[int]:
        self.conversations.append(conversation)
        self.calls.append(
            dict(
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                tokenize=tokenize,
                return_dict=return_dict,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
        )
        return [7, 8, 9]


class PooledStubTokenizer(StubTokenizer, ThreadSafeHFTokenizerMixin):
    pass


class GenericHFTokenizer:
    apply_chat_template = PreTrainedTokenizerBase.apply_chat_template


@dataclass
class _MockModelConfig:
    model: str = "qwen4"
    runner_type: str = "generate"
    max_model_len: int = 1024
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    hf_config: Any = field(default_factory=lambda: type("HF", (), {"model_type": "qwen4_exp"})())
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1


@dataclass
class _MockVllmConfig:
    model_config: _MockModelConfig = field(default_factory=_MockModelConfig)
    parallel_config: Any = field(
        default_factory=lambda: type("P", (), {"data_parallel_size": 1, "_api_process_rank": 0})()
    )


def _make_renderer(tokenizer: Any) -> Qwen4Renderer:
    return Qwen4Renderer(_MockVllmConfig(), tokenizer)  # type: ignore[arg-type]


def test_qwen4_frontend_fallback_registration(monkeypatch) -> None:
    monkeypatch.delitem(TokenizerRegistry.tokenizers, "qwen4", raising=False)
    monkeypatch.delitem(RENDERER_REGISTRY.renderers, "qwen4", raising=False)
    monkeypatch.delitem(ReasoningParserManager.reasoning_parsers, "qwen4", raising=False)
    monkeypatch.delitem(ReasoningParserManager.lazy_parsers, "qwen4", raising=False)
    monkeypatch.delitem(ToolParserManager.tool_parsers, "qwen4", raising=False)
    monkeypatch.delitem(ToolParserManager.lazy_parsers, "qwen4", raising=False)

    register_qwen4_frontend()
    assert TokenizerRegistry.load_tokenizer_cls("qwen4") is CachedHfTokenizer
    assert RENDERER_REGISTRY.load_renderer_cls("qwen4") is Qwen4Renderer
    assert ReasoningParserManager.get_reasoning_parser("qwen4") is Qwen4ParserReasoningAdapter
    tool_cls = ToolParserManager.get_tool_parser("qwen4")
    assert tool_cls is Qwen4EngineToolParser and tool_cls.structural_tag_model == "qwen_3_coder"
    assert isinstance(RENDERER_REGISTRY.load_renderer("qwen4", _MockVllmConfig(), StubTokenizer()), Qwen4Renderer)  # type: ignore[arg-type]


def test_qwen4_frontend_preserves_existing_upstream_entries(monkeypatch) -> None:
    sentinels = {
        "tok": ("vllm.tokenizers.upstream_sentinel", "SentinelTokenizer"),
        "ren": ("vllm.renderers.upstream_sentinel", "SentinelRenderer"),
        "rea": ("vllm.reasoning.upstream_sentinel", "SentinelReasoning"),
        "tool": ("vllm.tool_parsers.upstream_sentinel", "SentinelTool"),
    }
    monkeypatch.setitem(TokenizerRegistry.tokenizers, "qwen4", sentinels["tok"])
    monkeypatch.setitem(RENDERER_REGISTRY.renderers, "qwen4", sentinels["ren"])
    monkeypatch.delitem(ReasoningParserManager.reasoning_parsers, "qwen4", raising=False)
    monkeypatch.setitem(ReasoningParserManager.lazy_parsers, "qwen4", sentinels["rea"])
    monkeypatch.delitem(ToolParserManager.tool_parsers, "qwen4", raising=False)
    monkeypatch.setitem(ToolParserManager.lazy_parsers, "qwen4", sentinels["tool"])
    register_qwen4_frontend()
    assert TokenizerRegistry.tokenizers["qwen4"] == sentinels["tok"]
    assert RENDERER_REGISTRY.renderers["qwen4"] == sentinels["ren"]
    assert ReasoningParserManager.lazy_parsers["qwen4"] == sentinels["rea"]
    assert ToolParserManager.lazy_parsers["qwen4"] == sentinels["tool"]


@pytest.mark.parametrize(("initial_mode", "expected_mode"), [("auto", "qwen4"), ("hf", "hf")])
def test_qwen4_config_patch_verifier_and_narrow_guards(monkeypatch, initial_mode: str, expected_mode: str) -> None:
    called: list[Any] = []

    class DummyExpVerifier(VerifyAndUpdateConfig):
        @classmethod
        def verify_and_update_model_config(cls, model_cfg: ModelConfig) -> None:
            called.append(model_cfg)

    monkeypatch.setitem(MODELS_CONFIG_MAP, "Qwen4ExpForConditionalGeneration", DummyExpVerifier)
    monkeypatch.delitem(MODELS_CONFIG_MAP, "Qwen4MoeForConditionalGeneration", raising=False)
    patch_qwen4_config.apply_qwen4_config_patch()

    assert not getattr(ModelConfig.__post_init__, "_vllm_ascend_qwen4_frontend_patched", False)
    model_cfg = object.__new__(ModelConfig)
    model_cfg._architecture = "Qwen4MoeForConditionalGeneration"
    model_cfg.tokenizer_mode = initial_mode
    model_cfg._try_verify_and_update_model_config()
    assert called == [model_cfg] and model_cfg.tokenizer_mode == expected_mode

    monkeypatch.setattr(patch_qwen4_config, "_Qwen4ExpConfig", None)
    monkeypatch.delitem(MODELS_CONFIG_MAP, "Qwen4ExpForConditionalGeneration", raising=False)
    monkeypatch.delitem(MODELS_CONFIG_MAP, "Qwen4MoeForConditionalGeneration", raising=False)
    monkeypatch.setattr(vllm_config, "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES", frozenset(), raising=False)
    patch_qwen4_config.apply_qwen4_config_patch()
    assert "Qwen4MoeForConditionalGeneration" in MODELS_CONFIG_MAP
    assert "Qwen4MoeForConditionalGeneration" not in vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES


def _make_serving(renderer: Qwen4Renderer) -> Any:
    if not vllm_version_is("0.35.0"):
        return OnlineRenderer(renderer.model_config, renderer, request_logger=None)
    return SimpleNamespace(
        renderer=renderer,
        model_config=renderer.model_config,
        trust_request_mm_kwargs=False,
        reasoning_effort_map=None,
        enable_prompt_token_ids=False,
        parser=None,
    )


def _call_preprocess_chat(serving: Any, request: ChatCompletionRequest, default_kwargs: dict[str, Any] | None = None):
    if vllm_version_is("0.35.0"):
        return asyncio.run(
            OnlineRenderer.preprocess_chat(serving, request, request.messages, None, "auto", default_kwargs)
        )
    if default_kwargs is not None:
        from vllm.renderers.types import ChatTemplateConfig

        serving.renderer.chat_template_config = ChatTemplateConfig(default_chat_template_kwargs=default_kwargs)
    return asyncio.run(OnlineRenderer.preprocess_chat(serving, request, request.messages))


@pytest.mark.parametrize(
    "key", ["tokenize", "padding", "max_length", "tokenizer_kwargs", "return_dict", "return_tensors"]
)
def test_qwen4_rejects_server_owned_request_kwargs(key):
    renderer = _make_renderer(StubTokenizer())
    serving = _make_serving(renderer)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], chat_template_kwargs={key: False})
    with pytest.raises(VLLMValidationError, match=f"server-owned tokenizer options: {key}") as error:
        _call_preprocess_chat(serving, request)
    assert error.value.parameter == "chat_template_kwargs"
    if hasattr(PoolingIOProcessor, "_validate_chat_template"):
        with pytest.raises(VLLMValidationError, match=f"server-owned tokenizer options: {key}"):
            PoolingIOProcessor._validate_chat_template(serving, None, request.chat_template_kwargs, False)


def test_qwen4_online_validation_preserves_server_defaults_and_other_renderers():
    renderer = _make_renderer(StubTokenizer())
    renderer.render_chat_async = AsyncMock(return_value=([[]], [{}]))
    serving = _make_serving(renderer)
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], chat_template_kwargs={"thinking": False}
    )
    _call_preprocess_chat(serving, request, {"return_dict": False})
    await_args = renderer.render_chat_async.await_args
    assert await_args is not None
    params = await_args.args[1]
    assert params.chat_template_kwargs["thinking"] is False
    assert params.chat_template_kwargs["return_dict"] is False

    if hasattr(PoolingIOProcessor, "_validate_chat_template"):
        PoolingIOProcessor._validate_chat_template(
            SimpleNamespace(renderer=BaseRenderer), None, {"return_tensors": "pt"}, False
        )


@pytest.mark.parametrize(
    ("tok_cls", "chat_kwargs", "expected"),
    [
        (
            StubTokenizer,
            {
                "tools": [{"type": "function", "function": {"name": "s"}}],
                "tokenize": False,
                "continue_final_message": False,
            },
            {"tokenize": True, "return_dict": False, "tools": [{"type": "function", "function": {"name": "s"}}]},
        ),
        (
            StubTokenizer,
            {"reasoning_effort": "none", "thinking": False, "documents": [], "unsupported": "ignored"},
            {"reasoning_effort": "off", "enable_thinking": False},
        ),
        (
            PooledStubTokenizer,
            {"reasoning_effort": "low", "enable_thinking": True, "add_generation_prompt": False},
            {"reasoning_effort": "low", "enable_thinking": True, "add_generation_prompt": False},
        ),
    ],
)
def test_apply_chat_template_normalizes_and_filters_kwargs(tok_cls, chat_kwargs, expected) -> None:
    tok = tok_cls()
    token_ids = _make_renderer(tok)._apply_chat_template(
        [{"role": "user", "content": "hi"}], ChatParams(chat_template_kwargs=chat_kwargs)
    )
    assert token_ids == [7, 8, 9]
    recorded = tok.calls[-1]
    for key, val in expected.items():
        assert recorded[key] == val
    for forbidden in ("chat_template", "continue_final_message", "thinking", "documents", "unsupported"):
        assert forbidden not in recorded


@pytest.mark.parametrize(
    ("tok_cls", "template", "kwargs", "match"),
    [
        (GenericHFTokenizer, None, {}, "native chat encoding"),
        (StubTokenizer, "{{ messages }}", {}, "Qwen4"),
        (StubTokenizer, None, {"continue_final_message": True}, "Qwen4"),
    ],
)
def test_apply_chat_template_rejects_invalid_inputs(tok_cls, template, kwargs, match) -> None:
    with pytest.raises(VLLMValidationError, match=match):
        _make_renderer(tok_cls())._apply_chat_template(
            [{"role": "user", "content": "hi"}], ChatParams(chat_template=template, chat_template_kwargs=kwargs)
        )


@pytest.mark.parametrize(
    ("tool_ids", "expected"),
    [(["b", "a"], ["img-a", "img-b"]), (["unknown", "a"], ["img-unknown", "img-a"])],
)
def test_tool_result_reordering(tool_ids: list[str], expected: list[str]) -> None:
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "f1", "arguments": "{}"}},
                {"id": "b", "function": {"name": "f2", "arguments": "{}"}},
            ],
        },
        *[{"role": "tool", "tool_call_id": tid, "content": f"img-{tid}"} for tid in tool_ids],
    ]
    assert [m["content"] for m in _reorder_tool_results(messages)[1:]] == expected


def test_sync_and_async_render_keep_native_tool_parts_and_coerce_bad_args() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-a", "type": "function", "function": {"name": "f", "arguments": "{bad json"}},
                {"id": "call-b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call-b", "content": None},
        {
            "role": "tool",
            "tool_call_id": "call-a",
            "name": "f",
            "content": [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}],
        },
    ]
    for is_async in (False, True):
        tok = StubTokenizer()
        renderer = _make_renderer(tok)
        _, prompt = (
            asyncio.run(renderer.render_messages_async(messages, ChatParams()))
            if is_async
            else renderer.render_messages(messages, ChatParams())
        )
        assert prompt == {"prompt_token_ids": [7, 8, 9]}
        _, assistant, tool_a, tool_b = tok.conversations[-1]
        assert assistant["tool_calls"][0]["function"]["arguments"] == {}
        assert tool_a["tool_call_id"] == "call-a" and tool_a["name"] == "f"
        assert tool_a["content"] == [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}]
        assert tool_b["tool_call_id"] == "call-b" and tool_b["content"] == []


@pytest.mark.parametrize(
    ("chat_kwargs", "thinking"),
    [
        ({}, True),
        ({"reasoning_effort": "low"}, True),
        ({"reasoning_effort": "off"}, False),
        ({"reasoning_effort": "none"}, False),
        ({"thinking": False}, False),
        ({"thinking": True, "enable_thinking": False}, True),
        ({"thinking": True, "reasoning_effort": "off"}, False),
    ],
)
def test_qwen4_parser_thinking_controls(chat_kwargs: dict[str, Any], thinking: bool) -> None:
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4", enable_auto_tools=True
    )
    assert parser_cls is not None
    parser = parser_cls(_make_mock_tokenizer(), chat_template_kwargs=chat_kwargs)
    reasoning, content, _ = parser.parse("ab", _make_req(), model_output_token_ids=[ord("a"), ord("b")])
    assert (reasoning, content) == (("ab", None) if thinking else (None, "ab"))


def test_qwen4_parser_control_tokens_standalone_and_spacing() -> None:
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4", enable_auto_tools=True
    )
    assert parser_cls is not None
    call = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
    req = _make_req(tools=[MagicMock()])
    tok_text = {v: k for k, v in _VOCAB.items()}

    def stream(ids: list[int]) -> tuple[str, list[str]]:
        p = parser_cls(_make_mock_tokenizer(), chat_template_kwargs={"thinking": False})
        content, names = "", []
        for i, tid in enumerate(ids):
            delta = p.parse_delta(
                tok_text.get(tid, chr(tid)), [tid], req, prompt_token_ids=[1], finished=i == len(ids) - 1
            )
            if delta:
                content += delta.content or ""
                names += [c.function.name for c in delta.tool_calls or [] if c.function and c.function.name]
        return content, names

    assert stream([ord(c) for c in call]) == (call, [])
    assert stream([ord(c) for c in f"<tool_call>\n{call}</tool_call>"]) == (f"<tool_call>\n{call}</tool_call>", [])
    assert stream([_VOCAB["<tool_call>"], *map(ord, f"\n{call}"), _VOCAB["</tool_call>"]]) == ("", ["f"])

    # Standalone reasoning and tool modes.
    r_cls = ParserManager.get_parser(reasoning_parser_name="qwen4")
    assert r_cls is not None
    r_res = r_cls(_make_mock_tokenizer(), chat_template_kwargs={"thinking": True}).parse(
        "t</think>a", _make_req(), model_output_token_ids=[ord("t"), _VOCAB["</think>"], ord("a")]
    )
    assert r_res == ("t", "a", [])

    t_cls = ParserManager.get_parser(tool_parser_name="qwen4", enable_auto_tools=True)
    assert t_cls is not None
    _, parsed_content, parsed_tools = t_cls(_make_mock_tokenizer()).parse(
        f"<tool_call>\n{call}</tool_call>",
        req,
        enable_auto_tools=True,
        model_output_token_ids=[_VOCAB["<tool_call>"], *map(ord, f"\n{call}"), _VOCAB["</tool_call>"]],
    )
    assert parsed_content is None and [(tc.name, tc.arguments) for tc in parsed_tools] == [("f", '{"a": "1"}')]

    # Default spaces_between_special_tokens=False while preserving explicit caller choice.
    for kwargs, expected_spaces in (({}, False), ({"spaces_between_special_tokens": True}, True)):
        chat_req = parser_cls(_make_mock_tokenizer()).adjust_request(
            ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], **kwargs)
        )
        sp = chat_req.to_sampling_params(max_tokens=8, default_sampling_params={})
        assert sp.skip_special_tokens is False and sp.spaces_between_special_tokens is expected_spaces
        resp_req = parser_cls(_make_mock_tokenizer()).adjust_request(ResponsesRequest(model="m", input="hi", **kwargs))
        assert resp_req.skip_special_tokens is False and resp_req.spaces_between_special_tokens is expected_spaces


def test_render_delegates_normalize_for_jinja_when_supported_upstream(monkeypatch) -> None:
    captured: list[tuple[bool, bool]] = []

    def fake_sync(
        messages, model_config, content_format, media_io_kwargs=None, mm_processor_kwargs=None, normalize_for_jinja=True
    ):
        captured.append((True, normalize_for_jinja))
        return ([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], {"image": ["img"]}, {"image": ["u1"]})

    async def fake_async(
        messages, model_config, content_format, media_io_kwargs=None, mm_processor_kwargs=None, normalize_for_jinja=True
    ):
        captured.append((False, normalize_for_jinja))
        return ([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], {"image": ["img"]}, {"image": ["u1"]})

    monkeypatch.setattr(patch_qwen4_renderer, "parse_chat_messages", fake_sync)
    monkeypatch.setattr(patch_qwen4_renderer, "parse_chat_messages_async", fake_async)

    renderer = _make_renderer(StubTokenizer())
    _, sync_prompt = renderer.render_messages([{"role": "user", "content": "hi"}], ChatParams())
    _, async_prompt = asyncio.run(renderer.render_messages_async([{"role": "user", "content": "hi"}], ChatParams()))
    assert (
        sync_prompt
        == async_prompt
        == {
            "prompt_token_ids": [7, 8, 9],
            "multi_modal_data": {"image": ["img"]},
            "multi_modal_uuids": {"image": ["u1"]},
        }
    )
    assert captured == [(True, False), (False, False)]


def _make_qwen4_tiktoken_encoding():
    tiktoken = pytest.importorskip("tiktoken")
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    # Add multi-byte and ASCII merges so BPE merges span characters inside tokens.
    next_id = 256
    for piece in (
        b" the",
        b" and",
        b"Hello",
        b" world",
        b"Qwen",
        b"don",
        b"'t",
        b"\n\n",
        "中文".encode(),
        "测试".encode(),
    ):
        mergeable_ranks[piece] = next_id
        next_id += 1
    special_tokens = {
        "<|im_start|>": next_id,
        "<|im_end|>": next_id + 1,
        "<|endoftext|>": next_id + 2,
    }
    return tiktoken.Encoding(
        name="qwen4_test",
        pat_str=patch_qwen4_renderer._QWEN4_PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )


class _TiktokenStubTokenizer:
    max_chars_per_token = 64

    def __init__(self, enc: Any, *, add_bos: bool = False, pat_str: str | None = None) -> None:
        self.model = enc
        self.pat_str = patch_qwen4_renderer._QWEN4_PAT_STR if pat_str is None else pat_str
        self._add_bos = add_bos
        self.fallback_calls: list[tuple[str, dict[str, Any]]] = []

    def build_inputs_with_special_tokens(self, token_ids: list[int]) -> list[int]:
        return [999, *token_ids] if self._add_bos else list(token_ids)

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        self.fallback_calls.append((text, dict(kwargs)))
        ids = self.model.encode(text, allowed_special="all", disallowed_special=())
        if kwargs.get("add_special_tokens", True):
            ids = self.build_inputs_with_special_tokens(ids)
        return {"input_ids": ids}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello world! don't split <|im_end|>",
        ("Hello world, Qwen4 doesn't drop tokens! 12345.\nParagraph two with <|im_start|>user\n中文测试。\n\n" * 600),
        ("Hello world and the Qwen4 tokenizer don't merge across words " * 900),
        ("中文测试混合 English cafe\u0301 2026!\n下一段开始 Hello world.\n" * 700),
    ],
    ids=["empty", "short", "long-multiline-special", "long-singleline-spaces", "long-unicode-cjk"],
)
@pytest.mark.parametrize("allow_special_tokens", [True, False])
def test_qwen4_fast_tiktoken_matches_serial_bit_for_bit(text: str, allow_special_tokens: bool) -> None:
    enc = _make_qwen4_tiktoken_encoding()
    tok = _TiktokenStubTokenizer(enc)
    allowed: Any = "all" if allow_special_tokens else set()
    expected = enc.encode(text, allowed_special=allowed, disallowed_special=()) if text else []

    actual = patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(
        tok,
        text,
        {"add_special_tokens": False, "allow_special_tokens": allow_special_tokens},
    )
    assert actual == expected
    assert tok.fallback_calls == []


def test_qwen4_renderer_tokenize_prompt_sync_and_async_use_fast_path() -> None:
    from vllm.renderers.params import TokenizeParams

    enc = _make_qwen4_tiktoken_encoding()
    tok = _TiktokenStubTokenizer(enc)
    renderer = _make_renderer(tok)
    long_text = "Hello world and the Qwen4 model.\nNext paragraph starts here.\n" * 600
    expected = enc.encode(long_text, allowed_special="all", disallowed_special=())

    params = TokenizeParams(max_total_tokens=131072, add_special_tokens=False)
    sync_res = renderer.tokenize_prompt({"prompt": long_text}, params)
    async_res = asyncio.run(renderer.tokenize_prompt_async({"prompt": long_text}, params))

    assert sync_res["prompt_token_ids"] == expected
    assert async_res["prompt_token_ids"] == expected
    assert tok.fallback_calls == []


def test_qwen4_fast_tiktoken_fallbacks_preserve_semantics() -> None:
    from vllm.renderers.params import TokenizeParams

    enc = _make_qwen4_tiktoken_encoding()

    # BOS-injecting tokenizer must fall back when add_special_tokens=True.
    bos_tok = _TiktokenStubTokenizer(enc, add_bos=True)
    assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(bos_tok, "Hello", {"add_special_tokens": True}) is None
    assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(
        bos_tok, "Hello", {"add_special_tokens": False}
    ) == enc.encode("Hello", allowed_special="all", disallowed_special=())

    # Padding / return_offsets_mapping / return_tensors / invalid truncation / unknown kwargs must fall back.
    tok = _TiktokenStubTokenizer(enc)
    for bad_kwargs in (
        {"truncation": True},
        {"truncation": True, "max_length": True},
        {"truncation": "only_second", "max_length": 4},
        {"padding": True},
        {"max_length": 16},
        {"return_tensors": "pt"},
        {"return_offsets_mapping": True},
        {"unexpected_flag": 1},
    ):
        assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(tok, "Hello", bad_kwargs) is None

    # split_special_tokens=True and dynamic added tokens outside tiktoken special_tokens_set must fall back.
    tok.split_special_tokens = True
    assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(tok, "Hello", {"add_special_tokens": False}) is None
    tok.split_special_tokens = False
    tok.added_tokens_encoder = {"<|dynamic_custom|>": 9999}
    assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(tok, "Hello", {"add_special_tokens": False}) is None
    tok.added_tokens_encoder = {"<|im_start|>": 100}
    assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(tok, "Hello", {"add_special_tokens": False}) is not None
    del tok.added_tokens_encoder

    # Valid right/left truncation with max_length matches exact slicing.
    full = enc.encode("Hello world and the Qwen", allowed_special="all", disallowed_special=())
    assert len(full) > 3
    assert (
        patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(
            tok, "Hello world and the Qwen", {"add_special_tokens": False, "truncation": True, "max_length": 3}
        )
        == full[:3]
    )
    tok.truncation_side = "left"
    assert (
        patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(
            tok, "Hello world and the Qwen", {"add_special_tokens": False, "truncation": True, "max_length": 3}
        )
        == full[-3:]
    )
    assert (
        patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(
            tok, "Hello world and the Qwen", {"add_special_tokens": False, "truncation": True, "max_length": 0}
        )
        == []
    )

    # Renderer falls back cleanly for BOS tokenizer with add_special_tokens=True.
    renderer = _make_renderer(bos_tok)
    res = renderer.tokenize_prompt({"prompt": "Hello"}, TokenizeParams(max_total_tokens=128, add_special_tokens=True))
    assert res["prompt_token_ids"][0] == 999
    assert len(bos_tok.fallback_calls) == 1

    # Special token containing a newline must skip parallel split and still match single-call encode.
    class _SpaceSpecialEnc:
        special_tokens_set = frozenset({"<|bad\ntok|>"})

        def __init__(self) -> None:
            self.single_calls = 0
            self.batch_calls = 0

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            self.single_calls += 1
            return [len(text)]

        def encode_batch(self, chunks: list[str], **kwargs: Any) -> list[list[int]]:
            self.batch_calls += 1
            return [[len(c)] for c in chunks]

    special_enc = _SpaceSpecialEnc()
    special_tok = _TiktokenStubTokenizer(special_enc)
    long_text = "Alpha\nBeta\n" * 3000
    assert patch_qwen4_renderer._try_fast_qwen4_tiktoken_encode(
        special_tok, long_text, {"add_special_tokens": False}
    ) == [len(long_text)]
    assert special_enc.single_calls == 1 and special_enc.batch_calls == 0
