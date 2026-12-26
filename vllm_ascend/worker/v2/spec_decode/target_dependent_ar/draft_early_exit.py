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

    @staticmethod
    def validate(
        *,
        supports_decode_metadata_update: bool,
        full_decode_graphs: bool,
        has_acceptance_estimator: bool,
        advances_draft_positions: bool,
        single_device: bool,
    ) -> None:
        """Validate the Ascend single-device merged-graph implementation."""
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

    def begin_loop(
        self,
        current_draft_step: torch.Tensor,
        *,
        confidences: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_speculative_steps: int,
    ) -> None:
        """Reset the device-side predicate state for one propose."""
        current_draft_step.fill_(1)
        self._decide(
            current_draft_step,
            confidences,
            idx_mapping,
            num_reqs,
            num_speculative_steps,
            advance=False,
        )

    def capture_step(
        self,
        draft_step: Callable[[], None],
        *,
        current_draft_step: torch.Tensor,
        confidences: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_speculative_steps: int,
    ) -> None:
        """Capture one reusable ACL Graph ``if`` body for a draft step.

        The host replays this graph up to K-1 times for fixed maximum K
        iterations; each replay checks the device predicate and skips the body
        once early exit stops drafting.  Only one copy of the draft forward is
        captured, avoiding per-branch graph memory growth on current torch_npu.
        """
        graph = torch.npu.NPUGraph.get_currently_capturing_graph()
        graph.begin_capture_to_if_node(self._continue)
        try:
            draft_step()
            self._decide(
                current_draft_step,
                confidences,
                idx_mapping,
                num_reqs,
                num_speculative_steps,
                advance=True,
            )
        finally:
            graph.end_capture_to_conditional_node()

    def finish_loop(
        self,
        current_draft_step: torch.Tensor,
        *,
        confidences: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Publish the draft count after the fixed number of replays."""
        self.num_drafted.copy_(current_draft_step)
        # Skipped positions still hold an earlier propose's confidences, and
        # draft tokens that may be -1 (a propose that drafted nothing, as with
        # skip_drafts).  Verification treats their slots as placeholders, but
        # the target still reads their tokens, so they must be valid token ids.
        skipped = self._positions >= current_draft_step
        confidences[:num_reqs].masked_fill_(skipped, 0.0)
        draft_tokens[:num_reqs].masked_fill_(skipped, 0)
