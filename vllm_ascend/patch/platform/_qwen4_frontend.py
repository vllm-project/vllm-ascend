# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen4 frontend compatibility: native chat renderer and reasoning/tool parser.

Backports the Python frontend components from upstream vLLM PR #71659
(``vllm/renderers/qwen4.py``, ``vllm/parser/qwen4.py``, and its reasoning/tool
parser adapters) until both the pinned release and verified-main vLLM versions
include them natively.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any, cast

from transformers import PreTrainedTokenizerBase
from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
from vllm.parser.qwen3 import Qwen3Parser, qwen3_config
from vllm.renderers.chat_utils import (
    AsyncMultiModalItemTracker,
    BaseMultiModalItemTracker,
    ChatCompletionContentPartTextParam,
    ChatCompletionMessageParam,
    ConversationMessage,
    MultiModalItemTracker,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.inputs import DictPrompt
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.renderers.params import ChatParams
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw

try:
    from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
    from vllm.renderers.hf import BaseHfRenderer as _BaseQwen4Renderer
except ImportError:
    # Older pins merge request and server kwargs without a validation hook.
    from vllm.renderers.base import BaseRenderer as _BaseQwen4Renderer  # type: ignore[assignment]

    HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS = frozenset(
        {"tokenize", "padding", "max_length", "tokenizer_kwargs", "return_dict", "return_tensors"}
    )

try:
    from vllm.renderers.chat_utils.chat_message import (
        _postprocess_messages,
        parse_chat_message_content,
        parse_chat_message_content_parts,
    )
except ImportError:
    from vllm.renderers.chat_utils import (  # type: ignore[no-redef]
        _parse_chat_message_content as parse_chat_message_content,
    )
    from vllm.renderers.chat_utils import (
        _parse_chat_message_content_parts as parse_chat_message_content_parts,
    )
    from vllm.renderers.chat_utils import (
        _postprocess_messages,
    )

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.multimodal.inputs import MultiModalDataDict, MultiModalUUIDDict
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


def _reorder_tool_results(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Match Qwen4's rendering order before collecting multimodal payloads."""
    normalized: list[ChatCompletionMessageParam] = []
    id_index: dict[str, int] = {}
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "assistant":
            id_index = {}
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for position, tool_call in enumerate(tool_calls):
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = tool_call.get("id")
                    if call_id is not None:
                        id_index.setdefault(str(call_id), position)
        if role != "tool":
            normalized.append(message)
            i += 1
            continue

        run: list[tuple[int, ChatCompletionMessageParam]] = []
        unresolved = False
        while i < len(messages) and messages[i].get("role") == "tool":
            tool_message = messages[i]
            call_id = tool_message.get("tool_call_id", tool_message.get("id"))
            position = id_index.get(str(call_id), -1) if call_id is not None else -1
            unresolved |= position < 0
            run.append((position, tool_message))
            i += 1
        if not unresolved:
            run.sort(key=lambda item: item[0])
        normalized.extend(item[1] for item in run)
    return normalized


def _parse_qwen4_tool_message(
    message: ChatCompletionMessageParam,
    mm_tracker: BaseMultiModalItemTracker,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> list[ConversationMessage]:
    """Parse a tool message without Jinja-oriented text-part joining."""
    content = message.get("content")
    if content is None:
        content = []
    elif isinstance(content, str):
        content = [ChatCompletionContentPartTextParam(type="text", text=content)]
    result = parse_chat_message_content_parts(
        "tool",
        content,  # type: ignore[arg-type]
        mm_tracker,
        wrap_dicts=True,
        interleave_strings=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    for result_msg in result:
        if "tool_call_id" in message:
            result_msg["tool_call_id"] = message["tool_call_id"]  # type: ignore[typeddict-item]
        if "name" in message and isinstance(message["name"], str):
            result_msg["name"] = message["name"]
        if "task" in message and isinstance(message["task"], str):
            result_msg["task"] = message["task"]
    return result


def _populate_qwen4_conversation(
    messages: list[ChatCompletionMessageParam],
    mm_tracker: BaseMultiModalItemTracker,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> list[ConversationMessage]:
    conversation: list[ConversationMessage] = []
    for msg in messages:
        if msg.get("role") == "tool":
            sub_messages = _parse_qwen4_tool_message(
                msg,
                mm_tracker,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        else:
            sub_messages = parse_chat_message_content(
                msg,
                mm_tracker,
                "openai",
                interleave_strings=False,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        conversation.extend(sub_messages)
    _postprocess_messages(conversation)
    return conversation


def _parse_qwen4_messages(
    messages: list[ChatCompletionMessageParam],
    model_config: Any,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> tuple[
    list[ConversationMessage],
    MultiModalDataDict | None,
    MultiModalUUIDDict | None,
]:
    if supports_kw(parse_chat_messages, "normalize_for_jinja"):
        return parse_chat_messages(
            messages,
            model_config,
            content_format="openai",
            media_io_kwargs=media_io_kwargs,
            mm_processor_kwargs=mm_processor_kwargs,
            # The native encoder tokenizes each tool-result part separately;
            # Jinja-oriented joining changes its token IDs.
            normalize_for_jinja=False,
        )

    mm_tracker = MultiModalItemTracker(
        model_config,
        media_io_kwargs=media_io_kwargs,
    )
    conversation = _populate_qwen4_conversation(
        messages,
        mm_tracker,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    mm_data, mm_uuids = mm_tracker.resolve_items()
    return conversation, mm_data, mm_uuids


async def _parse_qwen4_messages_async(
    messages: list[ChatCompletionMessageParam],
    model_config: Any,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> tuple[
    list[ConversationMessage],
    MultiModalDataDict | None,
    MultiModalUUIDDict | None,
]:
    if supports_kw(parse_chat_messages_async, "normalize_for_jinja"):
        return await parse_chat_messages_async(
            messages,
            model_config,
            content_format="openai",
            media_io_kwargs=media_io_kwargs,
            mm_processor_kwargs=mm_processor_kwargs,
            # The native encoder tokenizes each tool-result part separately;
            # Jinja-oriented joining changes its token IDs.
            normalize_for_jinja=False,
        )

    mm_tracker = AsyncMultiModalItemTracker(
        model_config,
        media_io_kwargs=media_io_kwargs,
    )
    conversation = _populate_qwen4_conversation(
        messages,
        mm_tracker,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    mm_data, mm_uuids = await mm_tracker.resolve_items()
    return conversation, mm_data, mm_uuids


class Qwen4Renderer(_BaseQwen4Renderer[HfTokenizer]):  # type: ignore[misc]
    """Render prompts with the checkpoint's native Qwen4 chat encoder."""

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._apply_chat_template_async = make_async(self._apply_chat_template, executor=self._executor)

    def _apply_chat_template(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            tokenizer_cls = cast(type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0])
        if tokenizer_cls.apply_chat_template is PreTrainedTokenizerBase.apply_chat_template:
            raise VLLMValidationError(
                "The qwen4 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.pop("chat_template", None) is not None:
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not accept a Jinja chat template.",
                parameter="chat_template",
            )
        if kwargs.pop("continue_final_message", False):
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not support continuing a final message.",
                parameter="continue_final_message",
            )
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        tools = kwargs.pop("tools", None)
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if supports_kw(tokenizer_cls.apply_chat_template, key, allow_var_kwargs=False)
        }
        kwargs["tokenize"] = True
        return tokenizer.apply_chat_template(conversation, tools=tools, **kwargs)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        conversation, mm_data, mm_uuids = _parse_qwen4_messages(
            messages,
            self.model_config,
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt = parse_dec_only_prompt(self._apply_chat_template(conversation, params))
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        conversation, mm_data, mm_uuids = await _parse_qwen4_messages_async(
            messages,
            self.model_config,
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = await self._apply_chat_template_async(conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt


def _backport_qwen4_request_validation() -> None:
    """Validate raw HTTP request kwargs before vLLM adds tokenizer defaults."""
    # Load the legacy entry points only when the native validation hook is absent.
    from vllm.entrypoints.pooling.base.io_processor import PoolingIOProcessor
    from vllm.renderers.online_renderer import OnlineRenderer

    def _validate_qwen4_request_kwargs(renderer: Any, kwargs: dict[str, Any] | None) -> None:
        if isinstance(renderer, Qwen4Renderer) and kwargs:
            reserved = renderer._server_owned_chat_template_kwargs.intersection(kwargs)
            if reserved:
                raise VLLMValidationError(
                    f"chat_template_kwargs contains server-owned tokenizer options: {', '.join(sorted(reserved))}.",
                    parameter="chat_template_kwargs",
                )

    preprocess_chat = OnlineRenderer.preprocess_chat
    validate_pooling_chat_template = PoolingIOProcessor._validate_chat_template

    @functools.wraps(preprocess_chat)
    async def _preprocess_qwen4_chat(self, request, *args, **kwargs):
        _validate_qwen4_request_kwargs(self.renderer, getattr(request, "chat_template_kwargs", None))
        return await preprocess_chat(self, request, *args, **kwargs)

    @functools.wraps(validate_pooling_chat_template)
    def _validate_qwen4_pooling_chat_template(
        self, request_chat_template, chat_template_kwargs, trust_request_chat_template
    ):
        result = validate_pooling_chat_template(
            self, request_chat_template, chat_template_kwargs, trust_request_chat_template
        )
        _validate_qwen4_request_kwargs(self.renderer, chat_template_kwargs)
        return result

    OnlineRenderer.preprocess_chat = _preprocess_qwen4_chat
    PoolingIOProcessor._validate_chat_template = _validate_qwen4_pooling_chat_template


if not hasattr(_BaseQwen4Renderer, "validate_request_chat_template_kwargs"):
    _backport_qwen4_request_validation()


@functools.cache
def qwen4_config(thinking: bool) -> ParserEngineConfig:
    config = qwen3_config(
        thinking,
        name=Qwen4Parser.CONFIG_NAME,
        turn_boundary_tokens=Qwen4Parser.TURN_BOUNDARIES,
    )
    # Drop Qwen3's bare `<function=` fallback outside a `<tool_call>` block.
    transitions = dict(config.transitions)
    transitions.pop((ParserState.CONTENT, "FUNC_PREFIX"), None)
    return dataclasses.replace(config, transitions=transitions)


class Qwen4Parser(Qwen3Parser):
    """Qwen4 parser: the Qwen3 grammar with Qwen4's protocol rules.

    - Qwen4's native encoder also disables thinking through ``thinking=False``
      and ``reasoning_effort="off"``, which the Qwen3 parser (keyed on
      ``enable_thinking``) would miss and then misread the whole answer as
      reasoning.
    - Like the checkpoint's ``parse_assistant_response_ids``, a tool call opens
      only on the ``<tool_call>`` control token, so ordinary text spelling a
      call stays content.
    """

    CONFIG_NAME = "qwen4"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        # Same precedence as `Qwen4Renderer`: `thinking` overrides `enable_thinking`.
        toggle = chat_kwargs.get("thinking", chat_kwargs.get("enable_thinking"))
        effort = chat_kwargs.get("reasoning_effort")
        thinking = toggle is not False and effort not in ("off", "none")
        chat_kwargs["enable_thinking"] = thinking
        kwargs["chat_template_kwargs"] = chat_kwargs
        kwargs.setdefault("parser_engine_config", qwen4_config(thinking))
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        # Qwen4's tokenizer is a slow (tiktoken) one, whose detokenizer by default
        # joins special tokens to their neighbors with a space: `</think>391`
        # would surface as content " 391". Keep an explicit caller choice.
        if "spaces_between_special_tokens" not in request.model_fields_set:
            request.spaces_between_special_tokens = False
        return request


(
    Qwen4ParserReasoningAdapter,
    Qwen4ParserToolAdapter,
) = make_adapters(Qwen4Parser)


class Qwen4EngineToolParser(Qwen4ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "qwen_3_coder"


__all__ = [
    "Qwen4EngineToolParser",
    "Qwen4Parser",
    "Qwen4ParserReasoningAdapter",
    "Qwen4ParserToolAdapter",
    "Qwen4Renderer",
    "_reorder_tool_results",
    "qwen4_config",
]
