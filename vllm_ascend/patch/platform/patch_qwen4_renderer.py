# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen4 native chat renderer backport from vLLM #71659."""

import functools
from typing import Any, cast

from transformers import PreTrainedTokenizerBase
from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict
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
from vllm.renderers.chat_utils.chat_message import (
    _postprocess_messages,
    parse_chat_message_content,
    parse_chat_message_content_parts,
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


def _build_prompt(
    token_ids: list[int], mm_data: MultiModalDataDict | None, mm_uuids: MultiModalUUIDDict | None
) -> DictPrompt:
    prompt = parse_dec_only_prompt(token_ids)
    if mm_data is not None:
        prompt["multi_modal_data"] = mm_data
    if mm_uuids is not None:
        prompt["multi_modal_uuids"] = mm_uuids
    return prompt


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
        token_ids = tokenizer.apply_chat_template(conversation, tools=tools, **kwargs)
        # Start reasoning on a new line only when the generation prompt ends with an open think block.
        if (
            kwargs.get("add_generation_prompt", True)
            and token_ids
            and token_ids[-1] == tokenizer.convert_tokens_to_ids("<think>")
        ):
            return [*token_ids, *tokenizer.encode("\n", add_special_tokens=False)]
        return token_ids

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        if supports_kw(parse_chat_messages, "normalize_for_jinja"):
            conversation, mm_data, mm_uuids = parse_chat_messages(
                messages,
                self.model_config,
                content_format="openai",
                media_io_kwargs=params.media_io_kwargs,
                mm_processor_kwargs=params.mm_processor_kwargs,
                normalize_for_jinja=False,
            )
        else:
            tracker = MultiModalItemTracker(self.model_config, media_io_kwargs=params.media_io_kwargs)
            conversation = _populate_qwen4_conversation(messages, tracker, params.mm_processor_kwargs)
            mm_data, mm_uuids = tracker.resolve_items()
        token_ids = self._apply_chat_template(conversation, params)
        return conversation, _build_prompt(token_ids, mm_data, mm_uuids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        if supports_kw(parse_chat_messages_async, "normalize_for_jinja"):
            conversation, mm_data, mm_uuids = await parse_chat_messages_async(
                messages,
                self.model_config,
                content_format="openai",
                media_io_kwargs=params.media_io_kwargs,
                mm_processor_kwargs=params.mm_processor_kwargs,
                normalize_for_jinja=False,
            )
        else:
            tracker = AsyncMultiModalItemTracker(self.model_config, media_io_kwargs=params.media_io_kwargs)
            conversation = _populate_qwen4_conversation(messages, tracker, params.mm_processor_kwargs)
            mm_data, mm_uuids = await tracker.resolve_items()
        token_ids = await self._apply_chat_template_async(conversation, params)
        return conversation, _build_prompt(token_ids, mm_data, mm_uuids)


def _backport_qwen4_request_validation() -> None:
    """Validate raw HTTP request kwargs before vLLM adds tokenizer defaults."""
    # Load the legacy entry points only when the native validation hook is absent.
    from vllm.entrypoints.pooling.base.io_processor import PoolingIOProcessor
    from vllm.renderers.online_renderer import OnlineRenderer

    if getattr(OnlineRenderer.preprocess_chat, "_vllm_ascend_qwen4_validation_patched", False):
        return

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

    _preprocess_qwen4_chat._vllm_ascend_qwen4_validation_patched = True  # type: ignore[attr-defined]
    OnlineRenderer.preprocess_chat = _preprocess_qwen4_chat
    PoolingIOProcessor._validate_chat_template = _validate_qwen4_pooling_chat_template


if not hasattr(_BaseQwen4Renderer, "validate_request_chat_template_kwargs"):
    _backport_qwen4_request_validation()
