# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backport Kimi-K3 reasoning extraction and usage to the v0.30.0 parser.

Upstream: vllm-project/vllm#57098 and vllm-project/vllm#58372.
Remove when the supported vLLM revision includes both changes.
"""

from collections.abc import Sequence

from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser, _match_at


def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
    if not self._thinking_enabled:
        return 0
    think_open = self._think_open_ids
    think_close = self._think_close_ids
    # Cache the marker on first use so we can preserve the upstream constructor.
    response_open = getattr(self, "_response_open_ids", None)
    if response_open is None:
        response_open = self.model_tokenizer.encode(self._response_open, add_special_tokens=False)
        self._response_open_ids = response_open
    first_ids = {m[0] for m in (think_open, think_close, response_open) if m}
    n = len(token_ids)
    count = 0
    in_reasoning = True
    seen_open = False
    i = 0
    while i < n:
        head = token_ids[i]
        if head in first_ids:
            if i + len(think_open) <= n and _match_at(token_ids, i, think_open):
                in_reasoning = True
                seen_open = True
                i += len(think_open)
                continue
            if i + len(think_close) <= n and _match_at(token_ids, i, think_close):
                in_reasoning = False
                i += len(think_close)
                continue
            if not seen_open and i + len(response_open) <= n and _match_at(token_ids, i, response_open):
                in_reasoning = False
                i += len(response_open)
                continue
        if in_reasoning:
            count += 1
        i += 1
    return count


def extract_reasoning(self, model_output, request):
    """The generation prefix may already have opened the think channel."""
    if not self._thinking_enabled:
        return None, self._content_after_reasoning(model_output, request)

    m_open = self._think_open_re.search(model_output)
    # reasoning content begins right after think-open (or at start if the
    # open marker was already consumed as a generation prefix)
    content_start = m_open.end() if m_open is not None else 0

    m_close = self._think_close_re.search(model_output, content_start)
    if m_open is None and m_close is None and self._response_open_re.search(model_output) is not None:
        return None, self._content_after_reasoning(model_output, request)
    if m_close is not None:
        reasoning = model_output[content_start : m_close.start()]
        rest = model_output[m_close.end() :]
        return (reasoning or None, self._content_after_reasoning(rest, request))
    # think not closed -> still reasoning, no content yet
    return (model_output[content_start:] or None, None)


# The later upstream change (#58372) introduces the Kimi-specific counter.
if "count_reasoning_tokens" not in KimiK3ReasoningParser.__dict__:
    KimiK3ReasoningParser.extract_reasoning = extract_reasoning  # type: ignore[method-assign]
    KimiK3ReasoningParser.count_reasoning_tokens = count_reasoning_tokens  # type: ignore[method-assign]
