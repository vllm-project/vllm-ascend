# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MTP terminal-fork drafting without a separately trained tree head."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.mtp_head import (
    compact_mtp_target_rows,
    fill_terminal_candidates,
    pack_terminal_tree,
    terminal_tree_topology,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch


class AscendMTPTreeSpeculator(AscendMTPSpeculator):
    """Run the ordinary MTP spine and retain alternatives at its final depth.

    ``num_speculative_tokens`` remains the number of autoregressive MTP passes.
    The tree budget sizes an independent proposal buffer and the target's
    verification width. This first topology adds alternatives without an extra
    draft forward or any DFlash2-specific weights.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        # Top-k leaves require vocabulary logits, not the optional argmax-only
        # collective. Copy the config so the target and other speculators keep
        # their own sampling policy.
        draft_config = copy(vllm_config)
        draft_config.speculative_config = copy(vllm_config.speculative_config)
        draft_config.speculative_config.use_local_argmax_reduction = False
        super().__init__(draft_config, device)
        tree = get_tree_spec_config(vllm_config)
        assert tree is not None
        self.tree_budget = tree.budget or self.num_speculative_steps
        self.tree_parent_indices, self.tree_node_depths = terminal_tree_topology(
            self.num_speculative_steps, self.tree_budget
        )
        leaf_width = self.tree_budget - self.num_speculative_steps + 1
        if leaf_width > self.vocab_size:
            raise ValueError("MTP tree leaf width exceeds the draft vocabulary")
        self._sample_call = 0
        self._terminal_step = self.num_speculative_steps - 1
        self._terminal_candidates = self.draft_tokens.new_zeros((self.max_num_reqs, leaf_width))
        self._tree_proposals = self.draft_tokens.new_zeros((self.max_num_reqs, self.tree_budget))
        self.spec_tree_parents = torch.tensor(self.tree_parent_indices, dtype=torch.int32, device=device).repeat(
            self.max_num_reqs, 1
        )

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int],
    ) -> None:
        # The target uses B-wide buffers while this proposer retains depth K.
        # Bind immutable host topology explicitly instead of hiding K in config.
        model_state.bind_mtp_tree_topology(self.tree_parent_indices, self.tree_node_depths)
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes=kernel_block_sizes,
        )

    def sample_draft(
        self,
        hidden_states,
        sample_src_positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
        spec_step_idx=0,
        num_steps=1,
        *,
        logits_as_input=False,
    ):
        if draft_logits is not None:
            raise ValueError("MTP terminal trees require greedy draft sampling")
        if self.tree_budget == self.num_speculative_steps:
            return super().sample_draft(
                hidden_states,
                sample_src_positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
                spec_step_idx,
                num_steps,
                logits_as_input=logits_as_input,
            )
        logits = hidden_states if logits_as_input else self.compute_draft_logits(hidden_states, spec_step_idx)
        greedy = super().sample_draft(
            logits,
            sample_src_positions,
            idx_mapping,
            temperature,
            seeds,
            draft_step,
            draft_logits,
            spec_step_idx,
            num_steps,
            logits_as_input=True,
        )
        # This eager-only implementation selects alternatives once, at the
        # terminal parent, rather than sorting vocabulary logits at every pass.
        if self._sample_call == self._terminal_step:
            fill_terminal_candidates(logits, greedy, self._terminal_candidates[: logits.shape[0]])
        self._sample_call += 1
        return greedy

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        path = None if dummy_run else self.model_state.tree.path
        if path is not None:
            compact_mtp_target_rows(input_batch, path, last_hidden_states, aux_hidden_states)
        requested = self.tree_budget if num_speculative_tokens is None else num_speculative_tokens
        if not 0 <= requested <= self.tree_budget:
            raise ValueError("requested MTP tree width must fit the configured node budget")
        depth = min(requested, self.num_speculative_steps)
        self._sample_call = 0
        self._terminal_step = depth - 1
        chain = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=depth,
        )
        if self.tree_budget == self.num_speculative_steps:
            return chain
        n = input_batch.num_reqs
        proposals = self._tree_proposals[:n]
        if depth == self.num_speculative_steps:
            pack_terminal_tree(chain[:, :depth], self._terminal_candidates[:n], proposals)
        else:
            # Profiling and length-boundary calls can request a short chain or
            # zero drafts. Its leading nodes retain the static tree's parents.
            proposals.fill_(-1)
            proposals[:, :depth].copy_(chain[:, :depth])
        return proposals

    def commit_spec_tree(self, input_batch: InputBatch, num_sampled: torch.Tensor) -> None:
        self.model_state.commit_tree_step(input_batch, num_sampled)
