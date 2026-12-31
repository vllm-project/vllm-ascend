# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark proposals on MRV2's existing tree input and rejection sampler."""

from typing import Any

import torch
from vllm.v1.worker.gpu.input_batch import InputBatch

from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import compact_draft_inputs

from .scoring import BestFirstTable
from .verify_state import DSparkVerifyState, TreeShape


class DSparkTreeSpeculator(AscendDSparkSpeculator):
    def __init__(self, vllm_config, device, tree):
        # The base constructor sizes its context staging via this hook.
        self._target_width = tree.budget + 1
        super().__init__(vllm_config, device)
        self.tree_shape = TreeShape(self.num_speculative_steps, tree.budget)
        self.table = BestFirstTable.allocate(
            self.max_num_reqs, tree.budget, tree.topk, self.num_speculative_steps, device
        )
        self.draft_tokens = self.draft_tokens.new_zeros((self.max_num_reqs, tree.budget))
        self._parents = torch.full((self.max_num_reqs, self._target_width), -1, dtype=torch.int32, device=device)
        self._counts = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        self.spec_tree_parents = torch.full_like(self._parents, -1)
        self.tree_verify_state = DSparkVerifyState(self.tree_shape, torch.zeros_like(self._counts))

    def _num_graph_context_tokens(self, num_reqs):
        return min(num_reqs * self._target_width, self.max_num_tokens)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        self.tree_verify_state.num_nodes[req_index] = 0
        self.spec_tree_parents[req_index] = -1

    def commit_spec_tree(self, input_batch: InputBatch, num_sampled: torch.Tensor) -> None:
        self.model_state.commit_tree_step(input_batch, num_sampled)

    def _prepare_graph_replay(self, *args, **kwargs):
        super()._prepare_graph_replay(*args, **kwargs)
        self._draft_executed = True

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        # DSpark owns the backbone, context projection, and query graph. Only
        # replace its single Markov chain with a bounded set of child rows.
        self._draft_executed = True
        depth = self.num_speculative_steps
        sample = head_hidden[self.sample_indices[: num_reqs * depth]]
        logits = self.model.compute_draft_logits(sample).reshape(num_reqs, depth, -1)
        roots = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req : self.num_query_per_req]
        self.table.populate(self.model, logits, roots)
        build_tree_from_sorted_child_scores(
            self.table.ids[:num_reqs],
            self.table.values[:num_reqs],
            self.table.slots[:num_reqs],
            self.draft_tokens[:num_reqs],
            self._parents[:num_reqs],
            child_counts=self.table.child_counts[:num_reqs],
            num_nodes=self._counts[:num_reqs],
        )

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
        live = (
            not (
                dummy_run
                or is_profile
                or getattr(input_batch, "is_dummy", False)
                or getattr(getattr(self, "model_state", None), "is_runtime_idle_dp_run", False)
            )
            and input_batch.num_reqs > 0
        )
        if live and getattr(input_batch, "tree_plan", None) is not None:
            if not input_batch.tree_committed:
                raise RuntimeError("DSpark context compaction requires a committed path")
            # Auxiliary layers may alias the last hidden state.
            context = (last_hidden_states, *(aux_hidden_states or ()))
            unique = list({x.data_ptr(): x for x in context if x is not None}.values())
            compact_draft_inputs(input_batch, input_batch.spec_tree_path, unique[0], unique[1:])
        self._draft_executed = False
        tokens = super().propose(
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
            num_speculative_tokens=num_speculative_tokens,
        )
        if live:
            indices = input_batch.idx_mapping[: input_batch.num_reqs]
            # DP may execute a dummy query or skip drafting on this rank.
            if num_speculative_tokens == 0 or not self._draft_executed:
                self.tree_verify_state.num_nodes[indices] = 0
                self.spec_tree_parents[indices] = -1
            else:
                self.spec_tree_parents[indices] = self._parents[: input_batch.num_reqs]
                self.tree_verify_state.num_nodes[indices] = self._counts[: input_batch.num_reqs]
        return tokens
