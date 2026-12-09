# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grammar-as-a-Drafter (GaaD) draft-row planner.

Where a structured-output request's grammar admits exactly one continuation
string, the tokens of that string go into the request's draft row with flag
``GRAMMAR``; the model drafter's tokens keep flag ``MODEL``. The planner runs
in the engine-core process when the drafter's proposals reach the scheduler
(``Scheduler.update_draft_token_ids``). With sync scheduling the grammar has
already accepted the previous step's tokens there, so it starts from the
committed state.

The row merge follows the GaaD specification:

* a model draft that equals the forced token is flagged ``GRAMMAR``;
* a model draft at a free position that the grammar accepts is flagged
  ``MODEL``;
* a model draft that differs from the forced token, or that the grammar
  rejects, ends the model part of the row;
* the rest of the row, up to ``num_speculative_tokens``, is filled with forced
  tokens.

A row that ends early is padded to its width with ``EMPTY`` slots that repeat
the last token, so every decode step keeps one shape and stays on its captured
graph. ``EMPTY`` slots are verified like model drafts: a grammar-invalid one is
masked out and rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

DRAFT_FLAG_EMPTY = 0
DRAFT_FLAG_MODEL = 1
DRAFT_FLAG_GRAMMAR = 2


class GrammarCursor:
    """Walks a grammar matcher along a draft row; ``rollback`` restores it.

    The forced token is the next token of the canonical encoding of the
    matcher's jump-forward string. The encoding is used whole or not at all: a
    jump whose encoding the grammar rejects anywhere forces nothing.
    """

    def __init__(self, matcher: Any, tokenizer: Any):
        self._matcher = matcher
        self._tokenizer = tokenizer
        self._advanced = 0
        # The rest of the current jump run, or None before it is looked up.
        self._run: list[int] | None = None

    def forced_next(self) -> int | None:
        """The only token the grammar lets the row continue with, or None."""
        if self._run is None:
            self._run = self._jump_tokens()
        return self._run[0] if self._run else None

    def advance(self, token: int) -> bool:
        """Advances past ``token`` if the grammar allows it."""
        if not self._matcher.accept_token(token):
            return False
        self._advanced += 1
        if self._run and self._run[0] == token:
            # An exhausted run is looked up again: the grammar may force more.
            self._run = self._run[1:] or None
        else:
            self._run = None
        return True

    def rollback(self) -> None:
        if self._advanced:
            self._matcher.rollback(self._advanced)
        self._advanced = 0
        self._run = None

    def _jump_tokens(self) -> list[int]:
        if self._matcher.is_terminated():
            return []
        jump = self._matcher.find_jump_forward_string()
        if not jump:
            return []
        tokens = list(self._tokenizer.encode(jump, add_special_tokens=False))
        probe = self._matcher.fork()
        if not all(probe.accept_token(t) for t in tokens):
            return []
        return tokens


def plan_draft_row(model_draft: Sequence[int], cursor: GrammarCursor, width: int) -> tuple[list[int], list[int]]:
    """Merges the model draft with grammar-forced tokens into <= ``width`` slots."""
    tokens: list[int] = []
    flags: list[int] = []
    for token in model_draft[:width]:
        if token < 0:
            break
        forced = cursor.forced_next()
        if (forced is not None and forced != token) or not cursor.advance(token):
            break
        tokens.append(token)
        flags.append(DRAFT_FLAG_GRAMMAR if forced == token else DRAFT_FLAG_MODEL)
    while len(tokens) < width:
        forced = cursor.forced_next()
        if forced is None or not cursor.advance(forced):
            break
        tokens.append(forced)
        flags.append(DRAFT_FLAG_GRAMMAR)
    return tokens, flags


def pad_draft_row(tokens: list[int], flags: list[int], width: int, filler: int) -> None:
    """Pads a row to ``width`` with ``EMPTY`` slots that repeat ``filler``.

    A pad is a real token id, not ``-1``, so the scheduler's grammar bitmask
    and the runner's draft buffer agree on every slot.
    """
    if tokens:
        filler = tokens[-1]
    num_pad = width - len(tokens)
    if num_pad > 0:
        tokens.extend([filler] * num_pad)
        flags.extend([DRAFT_FLAG_EMPTY] * num_pad)


def _has_penalties(params: Any) -> bool:
    return params.presence_penalty != 0.0 or params.frequency_penalty != 0.0 or params.repetition_penalty != 1.0


class GrammarDrafter:
    """Scheduler-side GaaD state: plans rows and, in fast mode, forces their
    ``GRAMMAR`` slots in the grammar bitmask."""

    def __init__(self, num_speculative_tokens: int, fast: bool, structured_output_manager: Any):
        self.num_speculative_tokens = num_speculative_tokens
        self.fast = fast
        self.structured_output_manager = structured_output_manager
        # req_id -> (planned row, its flags), for the rows planned this round.
        self._rows: dict[str, tuple[list[int], list[int]]] = {}

    def begin_round(self) -> None:
        """Forgets the rows of the previous step; a row is used once."""
        self._rows.clear()

    def _cursor(self, request: Any) -> tuple[GrammarCursor, int] | None:
        """A cursor at ``request``'s committed grammar state and the row width,
        or None when GaaD skips the request."""
        if request.is_prefill_chunk or request.num_output_placeholders:
            return None
        structured = request.structured_output_request
        if structured is None:
            return None
        grammar = structured.grammar
        # xgrammar only: the planner needs the matcher's jump-forward string.
        # A grammar still compiling is a Future and has no matcher.
        matcher = getattr(grammar, "matcher", None)
        if matcher is None or not hasattr(matcher, "find_jump_forward_string") or not hasattr(matcher, "fork"):
            return None
        if grammar.is_terminated():
            return None
        manager = self.structured_output_manager
        if manager._get_constraint_bounds(request, ()).constraint_start != 0:
            return None  # still reasoning: the grammar does not constrain yet
        params = request.sampling_params
        # Fast mode would report the logprob of a token the target never
        # scored; penalties are kept on the verified path too.
        if params is None or params.logprobs is not None or _has_penalties(params):
            return None
        width = min(self.num_speculative_tokens, request.max_tokens - request.num_output_tokens - 1)
        if width <= 0:
            return None
        return GrammarCursor(matcher, manager.tokenizer), width

    def plan(self, request: Any) -> bool:
        """Replaces ``request.spec_token_ids`` with its planned row.

        Returns whether the request was planned. A request GaaD skips keeps the
        drafter's proposal.
        """
        start = self._cursor(request)
        if start is None:
            return False
        cursor, width = start
        try:
            tokens, flags = plan_draft_row(request.spec_token_ids, cursor, width)
        finally:
            cursor.rollback()
        pad_draft_row(tokens, flags, width, request.all_token_ids[-1])
        request.spec_token_ids = tokens
        self._rows[request.request_id] = (tokens, flags)
        return True

    def _get_vocab_size(self) -> int | None:
        backend = getattr(self.structured_output_manager, "backend", None)
        vocab_size = getattr(backend, "vocab_size", None)
        if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0:
            return vocab_size
        vllm_config = getattr(self.structured_output_manager, "vllm_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        get_vocab_size = getattr(model_config, "get_vocab_size", None)
        if callable(get_vocab_size):
            vocab_size = get_vocab_size()
            if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0:
                return vocab_size
        return None

    def force_grammar_slots(
        self,
        grammar_bitmask: np.ndarray,
        structured_output_request_ids: Sequence[str],
        scheduled_spec_decode_tokens: dict[str, list[int]],
    ) -> int:
        """Fast mode: each scheduled ``GRAMMAR`` slot's bitmask row allows only
        its drafted token, so verification accepts it.

        ``StructuredOutputManager.grammar_bitmask`` gives each request a block
        of ``num_speculative_tokens + 1`` rows; row ``base + i`` constrains the
        target's token at draft slot ``i``. Returns how many slots it forced.
        """
        if not self.fast or not self._rows or grammar_bitmask is None:
            return 0
        words = grammar_bitmask.view(np.uint32)
        stride = self.num_speculative_tokens + 1
        vocab_size = self._get_vocab_size()
        num_forced = 0
        for index, req_id in enumerate(structured_output_request_ids):
            planned = self._rows.get(req_id)
            scheduled = scheduled_spec_decode_tokens.get(req_id)
            if planned is None or not scheduled:
                continue
            tokens, flags = planned
            # The scheduler may schedule a prefix of the row (token budget);
            # anything else means the row is not the one planned.
            if list(scheduled) != tokens[: len(scheduled)]:
                continue
            base = index * stride
            for slot, (token, flag) in enumerate(zip(scheduled, flags)):
                if flag != DRAFT_FLAG_GRAMMAR:
                    continue
                if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
                    continue
                token_id = int(token)
                row_idx = base + slot
                if token_id < 0 or row_idx >= words.shape[0]:
                    continue
                if vocab_size is not None and token_id >= vocab_size:
                    continue
                row = words[row_idx]
                word_idx = token_id >> 5
                if word_idx >= row.shape[0]:
                    continue
                row[:] = 0
                row[word_idx] = np.uint32(1 << (token_id & 31))
                num_forced += 1
        return num_forced
