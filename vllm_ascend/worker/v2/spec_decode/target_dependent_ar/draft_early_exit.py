# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend draft early exit for autoregressive drafters.

Reuses the upstream stop predicate kernel and the per-request draft count
state, but captures the multi-step draft decode loop with ACL Graph ``if``
nodes instead of a CUDA Graph ``WHILE`` node.  Each ``if`` node owns one
fixed draft step, which lets the existing per-step attention metadata
capture path be reused unchanged.
"""

import contextlib
from collections.abc import Callable
from typing import Any

import torch
from vllm.v1.worker.gpu.spec_decode.draft_early_exit import DraftEarlyExit


class AscendDraftEarlyExit(DraftEarlyExit):
    """Draft early exit state with an IF-node-chain draft decode capture."""

    def __init__(self, max_num_reqs: int, num_speculative_steps: int, device: torch.device):
        super().__init__(max_num_reqs, num_speculative_steps, device)
        # The predicate's own step counter.  The speculator's
        # ``current_draft_step`` is set to the fixed step of each captured
        # branch and must not be consumed by the predicate kernel.
        self._current_step = torch.zeros((), dtype=torch.int64, device=device)

    @staticmethod
    def validate(
        *,
        supports_decode_metadata_update: bool,
        attention_architecture: str | None,
        full_decode_graphs: bool,
        has_acceptance_estimator: bool,
        advances_draft_positions: bool,
        single_device: bool,
    ) -> None:
        """Validate the Ascend single-device merged-graph implementation."""
        if attention_architecture not in ("GQA", "MLA"):
            raise ValueError(
                "draft_early_exit on Ascend currently supports only the merged "
                f"GQA/MLA draft decode path; got attention architecture {attention_architecture!r}."
            )
        if supports_decode_metadata_update:
            raise ValueError(
                "draft_early_exit on Ascend currently supports the merged "
                "multi-step draft decode path only; the fused draft decode "
                "path (FA v1) is not supported yet."
            )
        if not full_decode_graphs:
            raise ValueError("draft_early_exit needs FULL ACL graphs for draft decodes.")
        if not has_acceptance_estimator:
            raise ValueError(
                "draft_early_exit needs the acceptance estimator of adaptive verification to score each draft."
            )
        if not advances_draft_positions:
            raise ValueError("draft_early_exit needs draft steps that advance their positions.")
        if not single_device:
            raise ValueError("draft_early_exit on Ascend currently supports TP=DP=PCP=DCP=1 only.")

    def capture_collectives(
        self, model: Any, vllm_config: Any, default_vocab_size: int
    ) -> contextlib.AbstractContextManager:
        # HCCL works inside an ACL Graph if-node on Ascend, so no collective
        # switching (the CUDA SymmMemAllGather equivalent) is needed.
        return contextlib.nullcontext()

    def capture_loop(
        self,
        draft_step: Callable[[int], None],
        *,
        confidences: torch.Tensor,
        draft_tokens: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_speculative_steps: int,
    ) -> None:
        """Capture draft steps 1..k-1 as a chain of ACL Graph ``if`` nodes.

        ``draft_step(step)`` captures one fixed draft step for the batch.
        ``confidences``, ``draft_tokens`` and ``idx_mapping`` are the drafter's
        buffers.  On exit ``num_drafted`` holds the number of draft positions
        this propose produced.
        """
        graph = torch.npu.NPUGraph.get_currently_capturing_graph()
        step = self._current_step
        step.fill_(1)
        self._decide(
            step,
            confidences,
            idx_mapping,
            num_reqs,
            num_speculative_steps,
            advance=False,
        )
        for draft_step_index in range(1, num_speculative_steps):
            graph.begin_capture_to_if_node(self._continue)
            try:
                draft_step(draft_step_index)
                self._decide(
                    step,
                    confidences,
                    idx_mapping,
                    num_reqs,
                    num_speculative_steps,
                    advance=True,
                )
            finally:
                graph.end_capture_to_conditional_node()

        self.num_drafted.copy_(step)
        # Skipped positions still hold an earlier propose's confidences, and
        # draft tokens that may be -1 (a propose that drafted nothing, as with
        # skip_drafts).  Verification treats their slots as placeholders, but
        # the target still reads their tokens, so they must be valid token ids.
        skipped = self._positions >= step
        confidences[:num_reqs].masked_fill_(skipped, 0.0)
        draft_tokens[:num_reqs].masked_fill_(skipped, 0)
