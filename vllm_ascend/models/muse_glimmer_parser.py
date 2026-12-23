# SPDX-License-Identifier: Apache-2.0
"""Recipient-aware output parser for Muse Glimmer.

Muse emits private planning under ``to=self`` and the completed response after
``to=user``.  Only the latter is user-visible content.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

try:
    from vllm.entrypoints.openai.engine.protocol import DeltaMessage
except ModuleNotFoundError:
    # vLLM 0.32 exposes DeltaMessage from the chat-completion protocol module.
    from vllm.entrypoints.openai.chat_completion.protocol import DeltaMessage
from vllm.reasoning import ReasoningParser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

_REASONING_RECIPIENTS = ("to=self", "to=commentary")
_FINAL_RECIPIENT = "to=user"


def _clean_reasoning(text: str) -> str | None:
    value = text.strip()
    for prefix in ("assistant to=self", "to=self", "assistant"):
        if value.startswith(prefix):
            value = value[len(prefix) :].strip()
            break
    if value.endswith("assistant"):
        value = value[: -len("assistant")].strip()
    return value or None


def _split_output(model_output: str) -> tuple[str | None, str | None]:
    marker = model_output.rfind(_FINAL_RECIPIENT)
    if marker < 0:
        if any(marker in model_output for marker in _REASONING_RECIPIENTS):
            return _clean_reasoning(model_output), None
        return None, model_output
    reasoning = _clean_reasoning(model_output[:marker])
    content = model_output[marker + len(_FINAL_RECIPIENT) :].lstrip()
    return reasoning, content or None


def _delta_suffix(previous: str | None, current: str | None) -> str | None:
    if not current:
        return None
    previous = previous or ""
    if current.startswith(previous):
        return current[len(previous) :] or None
    return current


class MuseGlimmerReasoningParser(ReasoningParser):
    """Separate Muse Glimmer private planning from its final user response."""

    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        if not self.model_tokenizer:
            raise ValueError("Muse Glimmer reasoning parser requires a tokenizer")

    @property
    def reasoning_start_str(self) -> str:
        return "to=self"

    @property
    def reasoning_end_str(self) -> str:
        return _FINAL_RECIPIENT

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        text = self.model_tokenizer.decode(input_ids, skip_special_tokens=False)
        return _FINAL_RECIPIENT in text or not any(marker in text for marker in _REASONING_RECIPIENTS)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        text = self.model_tokenizer.decode(input_ids, skip_special_tokens=False)
        if _FINAL_RECIPIENT not in text:
            return [] if any(m in text for m in _REASONING_RECIPIENTS) else input_ids
        marker_ids = self.model_tokenizer.encode(_FINAL_RECIPIENT, add_special_tokens=False)
        matches = (
            [
                index
                for index in range(len(input_ids) - len(marker_ids) + 1)
                if input_ids[index : index + len(marker_ids)] == marker_ids
            ]
            if marker_ids
            else []
        )
        if matches:
            return input_ids[matches[-1] + len(marker_ids) :]

        # Context-sensitive tokenization can split the marker across IDs that
        # differ from its independently encoded form. Find decoded boundaries.
        last_boundary = None
        markers_seen = 0
        for index in range(1, len(input_ids) + 1):
            prefix = self.model_tokenizer.decode(input_ids[:index], skip_special_tokens=False)
            marker_count = prefix.count(_FINAL_RECIPIENT)
            if marker_count > markers_seen:
                last_boundary = index
                markers_seen = marker_count
        if last_boundary is None:
            raise ValueError("Muse Glimmer final-recipient text has no matching token IDs")
        return input_ids[last_boundary:]

    def extract_reasoning(
        self,
        model_output: str,
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> tuple[str | None, str | None]:
        del request
        return _split_output(model_output)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids
        previous_reasoning, previous_content = _split_output(previous_text)
        reasoning, content = _split_output(current_text)
        reasoning_delta = _delta_suffix(previous_reasoning, reasoning)
        content_delta = _delta_suffix(previous_content, content)
        if reasoning_delta is None and content_delta is None:
            return None
        return DeltaMessage(reasoning=reasoning_delta, content=content_delta)
