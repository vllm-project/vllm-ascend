# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen4 native chat renderer backport from vLLM #71659."""

import functools
import os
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


_QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_QWEN4_PARALLEL_ENCODE_MIN_CHARS = 16384
_QWEN4_PARALLEL_SPLIT_SCAN_WINDOW = 8192
_QWEN4_PARALLEL_MAX_THREADS = 16
_QWEN4_ALLOWED_FAST_ENCODE_KWARGS = frozenset(
    {
        "add_special_tokens",
        "allow_special_tokens",
        "truncation",
        "padding",
        "max_length",
        "return_tensors",
        "return_offsets_mapping",
    }
)


def _find_qwen4_safe_split_offsets(text: str, target_chunks: int) -> list[int]:
    """Find chunk boundaries that are exact pre-tokenizer split points for Qwen4's regex.

    Under ``_QWEN4_PAT_STR``:
    - Splitting immediately after ``\\n`` when the next character satisfies ``isalnum()``
      is exact because neither ``\\s*[\\r\\n]+`` nor ``[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+``
      can cross ``\\n -> alnum``.
    - As a fallback for long single-line paragraphs, splitting immediately before ``' '``
      between two ``isalpha()`` characters is exact because the left word terminates before
      ``' '`` and the right match starts at ``' '`` + letter.
    """
    n = len(text)
    step = max(_QWEN4_PARALLEL_SPLIT_SCAN_WINDOW, n // max(1, target_chunks))
    cuts = [0]
    pos = step
    while pos < n - 4096:
        limit = min(n - 2, pos + _QWEN4_PARALLEL_SPLIT_SCAN_WINDOW)
        found = -1
        idx = text.find("\n", pos, limit)
        while idx != -1:
            if text[idx + 1].isalnum():
                found = idx + 1
                break
            idx = text.find("\n", idx + 1, limit)
        if found == -1:
            idx = text.find(" ", pos, limit)
            while idx != -1:
                if idx > 0 and text[idx - 1].isalpha() and text[idx + 1].isalpha():
                    found = idx
                    break
                idx = text.find(" ", idx + 1, limit)
        if found != -1 and found > cuts[-1]:
            cuts.append(found)
            pos = found + step
        else:
            pos += step
    cuts.append(n)
    return cuts


def _try_fast_qwen4_tiktoken_encode(
    tokenizer: Any,
    text: str,
    kwargs: dict[str, Any],
) -> list[int] | None:
    """Fast-path Qwen4 tiktoken encoding, bypassing PreTrainedTokenizerBase Python round-trips.

    Qwen4Tokenizer wraps a Rust ``tiktoken.Encoding`` on ``tokenizer.model`` but falls back
    to ``PreTrainedTokenizerBase`` (token-by-token ``decoder[id]`` -> trie -> ``encoder[tok]``)
    whenever ``kwargs`` such as ``add_special_tokens=False`` or ``truncation=True`` are
    passed. For plain text requests without offsets, padding, return_tensors, or BOS/EOS
    injection, call ``tiktoken`` directly, parallelize long prompts across regex-safe chunk
    boundaries, and apply exact ``max_length`` truncation when requested.
    """
    if not kwargs.keys() <= _QWEN4_ALLOWED_FAST_ENCODE_KWARGS:
        return None
    if kwargs.get("padding") or kwargs.get("return_tensors") is not None or kwargs.get("return_offsets_mapping"):
        return None

    truncation = kwargs.get("truncation", False)
    max_length = kwargs.get("max_length")
    truncation_side = getattr(tokenizer, "truncation_side", "right")
    if truncation:
        if truncation not in (True, "longest_first", "only_first"):
            return None
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 0
            or truncation_side not in ("right", "left")
        ):
            return None
    elif max_length is not None:
        return None

    if getattr(tokenizer, "split_special_tokens", False):
        return None

    enc = getattr(tokenizer, "model", None)
    if (
        enc is None
        or not callable(getattr(enc, "encode", None))
        or not callable(getattr(enc, "encode_batch", None))
        or not hasattr(enc, "special_tokens_set")
    ):
        return None

    added_tokens = getattr(tokenizer, "added_tokens_encoder", None)
    if isinstance(added_tokens, dict) and not added_tokens.keys() <= enc.special_tokens_set:
        return None

    if kwargs.get("add_special_tokens", True):
        build_special = getattr(tokenizer, "build_inputs_with_special_tokens", None)
        if not callable(build_special) or build_special([0]) != [0]:
            return None

    if not text:
        return []

    allow_special = bool(kwargs.get("allow_special_tokens", True))
    allowed: Any = "all" if allow_special else set()

    token_ids: list[int] | None = None
    num_threads = min(_QWEN4_PARALLEL_MAX_THREADS, max(1, os.cpu_count() or 1))
    if (
        len(text) >= _QWEN4_PARALLEL_ENCODE_MIN_CHARS
        and num_threads > 1
        and getattr(tokenizer, "pat_str", None) == _QWEN4_PAT_STR
        and all("\n" not in tok and " " not in tok for tok in enc.special_tokens_set)
    ):
        cuts = _find_qwen4_safe_split_offsets(text, num_threads)
        if len(cuts) > 2:
            chunks = [text[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1)]
            parts = enc.encode_batch(
                chunks,
                num_threads=min(num_threads, len(chunks)),
                allowed_special=allowed,
                disallowed_special=(),
            )
            token_ids = []
            for part in parts:
                token_ids.extend(part)

    if token_ids is None:
        token_ids = enc.encode(text, allowed_special=allowed, disallowed_special=())

    if truncation and max_length is not None and len(token_ids) > max_length:
        if truncation_side == "right":
            return token_ids[:max_length]
        return token_ids[-max_length:] if max_length else []
    return token_ids


class Qwen4Renderer(_BaseQwen4Renderer[HfTokenizer]):  # type: ignore[misc]
    """Render prompts with the checkpoint's native Qwen4 chat encoder."""

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._apply_chat_template_async = make_async(self._apply_chat_template, executor=self._executor)

    def _tokenize_prompt(self, prompt: Any, params: Any) -> Any:
        if not self._wants_offsets(prompt, params) and isinstance(prompt.get("prompt"), str):
            token_ids = _try_fast_qwen4_tiktoken_encode(
                self.get_tokenizer(),
                prompt["prompt"],
                params.get_encode_kwargs(),
            )
            if token_ids is not None:
                return self._build_tokens_prompt(token_ids, prompt, offset_mapping=None)
        return super()._tokenize_prompt(prompt, params)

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
