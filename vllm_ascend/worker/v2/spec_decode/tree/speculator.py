# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.head import MegaTreeHead
from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import compact_draft_inputs


class AscendDFlash2TreeSpeculator(DFlash2Speculator, AscendDFlashSpeculator):
    """DFlash2 with the MegaTree head and vLLM tree state hooks."""

    _speculator_name = "DFlash2Tree"
    draft_tokens: torch.Tensor

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if self.use_local_argmax_reduction:
            raise ValueError("MegaTree requires use_local_argmax_reduction=False")

        tree_cfg = get_tree_spec_config(vllm_config)
        assert tree_cfg is not None
        self.candidate_size = tree_cfg.candidate_size
        budget = tree_cfg.budget or self.num_speculative_steps
        if budget != self.num_speculative_steps:
            self.draft_tokens = self.draft_tokens.new_zeros((self.max_num_reqs, budget))

        self._parents = torch.full((self.max_num_reqs, budget + 1), -1, dtype=torch.int32, device=device)
        # TODO(vllm-project/vllm#71962): [PATCH] Reuse LiteTree parent storage when it supports per-request updates.
        self.spec_tree_parents = torch.arange(-1, budget, dtype=torch.int32, device=device).repeat(self.max_num_reqs, 1)

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int],
    ) -> None:
        # Native private-draft cache validation belongs to the base setup.
        # Bind only afterwards, using this drafter's real depth K, never the
        # target's expanded verification budget B.
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes=kernel_block_sizes,
        )
        bind_depth = getattr(model_state, "bind_dflash_tree_depth", None)
        if bind_depth is not None:
            bind_depth(self.num_speculative_steps)

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        tree_cfg = get_tree_spec_config(self.vllm_config)
        assert tree_cfg is not None
        self.tree_head = MegaTreeHead(self.model, self.candidate_size, tree_cfg.score_temperature)

    # TODO(vllm-project/vllm): [PATCH] Drop both DFlash overrides when replay stages the complete tree context once.
    def _num_graph_context_tokens(self, num_reqs: int) -> int:
        # DFlash stages the suffix beyond this count before replay. Keep the
        # accepted tree context together so its projection matches eager mode.
        return 0

    # TODO(vllm-project/vllm): [PATCH] Restore the base hook together with _num_graph_context_tokens.
    def _prepare_graph_forward(self, num_reqs: int, attn_metadata: dict[str, Any] | None) -> None:
        # Context KV is already complete. Only the draft FA3 tiling belongs here.
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    # TODO(vllm-project/vllm#71962): [PATCH] Share LiteTree proposal hooks once they handle batched DFlash2 compaction.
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
        # DFlash consumes a contiguous context prefix, even for a non-linear accepted path.
        path = None if dummy_run else self.model_state.tree.path
        if path is not None:
            compact_draft_inputs(input_batch, path, last_hidden_states, aux_hidden_states)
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
        if not dummy_run and num_speculative_tokens != 0:
            # TODO(vllm-project/vllm#71962): [PATCH] Keep request indexing until LiteTree supports batched parents.
            self.spec_tree_parents[input_batch.idx_mapping] = self._parents[: input_batch.num_reqs]
        return tokens

    # TODO(vllm-project/vllm#71940): [PATCH] Keep this BaseSpeculator hook when sample_tokens takes over the call.
    def commit_spec_tree(self, input_batch: InputBatch, num_sampled: torch.Tensor) -> None:
        self.model_state.commit_tree_step(input_batch, num_sampled)

    # TODO(vllm-project/vllm#71962): [PATCH] Reuse draft dispatch when LiteTree accepts the MegaTree candidate head.
    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.num_speculative_steps
        draft_hidden = hidden[self.sample_indices[:num_sample]].view(num_reqs, self.num_speculative_steps, -1)
        query_ids = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req]
        root_token_ids = query_ids.view(num_reqs, self.num_query_per_req)[:, 0]
        self.tree_head.draft(
            draft_hidden,
            draft_hidden,
            root_token_ids,
            self.seeds,
            self.temperature,
            self.sample_pos[:num_sample],
            self.sample_idx_mapping[:num_sample],
            self.use_fp64_gumbel,
            self._parents[:num_reqs],
            self.draft_tokens[:num_reqs],
        )
