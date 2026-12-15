# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import triton
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

from vllm_ascend.ops.triton.spec_decode.tree.input_prep import (
    fused_tree_spec_prep,
    prepare_tree_decode_inputs,
    prepare_tree_spec_pos_seq_lens,
)
from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator, TreeDraftTokensHandler
from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

if TYPE_CHECKING:
    import numpy as np
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.tree.commit import TreeCommitCoordinator
    from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape


class AscendTreeSpecManager:
    """Connect tree speculation to the v2 model runner lifecycle."""

    def __init__(self, runner: "NPUModelRunner", shape: "TreeShape") -> None:
        self.runner = runner
        self.shape = shape
        tree_layout = runner.req_states.tree_layout
        assert tree_layout is not None
        self.tree_layout = tree_layout
        self._commit: TreeCommitCoordinator | None = None
        self._sample_state: ExecuteModelState | None = None

    def install_draft_tokens_handler(self) -> None:
        runner = self.runner
        if isinstance(runner.speculator, AscendDFlash2TreeSpeculator):
            # Both scheduler modes publish the full tree budget. Async
            # scheduling still keeps the draft-depth generation contract.
            with torch_cuda_wrapper():
                runner.draft_tokens_handler = TreeDraftTokensHandler(runner.device, runner.req_states)

    def bind_model(self) -> None:
        from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState
        from vllm_ascend.worker.v2.spec_decode.tree.commit import TreeCommitCoordinator

        runner = self.runner
        assert isinstance(runner.speculator, AscendDFlash2TreeSpeculator)
        assert isinstance(runner.model_state, AscendTreeMambaHybridModelState)
        # Upstream load_model sizes the target from the draft depth.
        runner.decode_query_len = self.shape.target_verification_width
        # Keep the structured-outputs mirror consistent: the core builds the
        # worker with the chain-shaped decode_query_len before bind_model
        # widens it to the tree verification width.
        if runner.structured_outputs_worker is not None:
            runner.structured_outputs_worker.mask_stride = runner.decode_query_len
        self._commit = TreeCommitCoordinator(runner, runner.model_state)
        with runner.jit_warmup_registry.activate():
            fused_tree_spec_prep.register_warmup(
                draft_tokens_stride=runner.req_states.draft_tokens.stride(0),
                tree_depths_stride=self.tree_layout.depths.stride(0),
                max_num_reqs=runner.input_buffers.seq_lens.shape[0],
                num_new_sampled_tokens=runner.model_state.num_new_sampled_tokens_per_step,
                block_t=triton.next_power_of_2(runner.decode_query_len),
            )

    def prepare_decode_inputs(
        self,
        idx_mapping: torch.Tensor,
        cu_num_logits: torch.Tensor,
        query_start_loc: torch.Tensor,
        total_num_logits: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        runner = self.runner
        req_states = runner.req_states
        buffers = runner.input_buffers
        return prepare_tree_decode_inputs(
            idx_mapping,
            cu_num_logits,
            query_start_loc,
            req_states.num_computed_tokens.gpu,
            req_states.prefill_len.gpu,
            req_states.last_sampled_tokens,
            req_states.draft_tokens,
            self.tree_layout.depths,
            buffers.positions,
            buffers.kv_cache_positions,
            buffers.seq_lens,
            buffers.input_ids,
            total_num_logits,
            runner.model_state.num_new_sampled_tokens_per_step,
            block_t=triton.next_power_of_2(runner.decode_query_len),
        )

    def prepare_positions(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        is_prefilling_np: "np.ndarray",
    ) -> None:
        runner = self.runner
        buffers = runner.input_buffers
        is_prefilling = async_copy_to_gpu(torch.from_numpy(is_prefilling_np), device=runner.device)
        prepare_tree_spec_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            is_prefilling,
            runner.req_states.num_computed_tokens.gpu,
            self.tree_layout.depths,
            buffers.positions,
            buffers.kv_cache_positions,
            buffers.seq_lens,
        )

    def requires_exact_host_seq_lens(self) -> bool:
        return self.runner.speculator is not None and not self.runner._can_skip_spec_cpu_length_sync()

    def populate_batch(self, input_batch: "AscendInputBatch", batch_desc: "BatchExecutionDescriptor") -> None:
        input_batch.tree_target_graph_desc = batch_desc
        input_batch.tree_layout = self.tree_layout.gather(input_batch.idx_mapping)
        input_batch.kv_cache_positions = self.runner.input_buffers.kv_cache_positions[
            : input_batch.num_tokens_after_padding
        ]

    def prepare_attn(self, input_batch: "AscendInputBatch") -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Use unique KV positions for slot mapping and retain RoPE positions."""
        runner = self.runner
        kv_cache_positions = input_batch.kv_cache_positions
        assert kv_cache_positions is not None
        block_tables = runner.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
        )
        slot_mappings = runner.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            kv_cache_positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def begin_sampling(self, state: "ExecuteModelState | None") -> None:
        # Upstream clears execute_model_state before calling postprocess_sampled.
        self._sample_state = state

    def end_sampling(self) -> None:
        self._sample_state = None

    def commit_accepted(self, idx_mapping: torch.Tensor, num_rejected: torch.Tensor) -> None:
        if self._commit is None:
            return
        sampler = self.runner.rejection_sampler
        acceptance = sampler.acceptance
        if acceptance is None:
            return
        state = self._sample_state
        self._commit.commit(
            idx_mapping,
            acceptance,
            num_rejected=num_rejected,
            input_batch=state.input_batch if state is not None else None,
            hidden_states=state.hidden_states if state is not None else None,
            aux_hidden_states=state.aux_hidden_states if state is not None else None,
        )
        sampler.acceptance = None

    def publish_proposal(self, state: "ExecuteModelState | None") -> None:
        runner = self.runner
        if (
            isinstance(runner.speculator, AscendDFlash2TreeSpeculator)
            and state is not None
            and state.num_spec_tokens_to_schedule
            and runner.is_last_pp_rank
        ):
            # The runner's draft step already writes the shared draft token tensor.
            self.tree_layout.publish(state.input_batch.idx_mapping, runner.speculator.tree)
