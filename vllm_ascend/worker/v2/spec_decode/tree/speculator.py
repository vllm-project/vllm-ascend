# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 tree proposals, using the upstream drafter's context and query passes."""

from vllm.config import CUDAGraphMode

from vllm_ascend.tree_config import TreeSpecDecodeConfig
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

from .builder import TreeBuilder
from .draft_tokens import TreeDraftTokensHandler
from .metrics import TreeMetrics
from .node_pool import allocate_layout, publish, select_layout
from .scoring import IndependentScorer, MarkovScorer
from .shape import TreeShape
from .transport import compact_context


class _TreeDraft:
    markov = False

    def __init__(self, vllm_config, device):
        cfg = TreeSpecDecodeConfig.parse(vllm_config.additional_config["tree_spec_decode"])
        cfg.validate_backend(vllm_config.speculative_config)
        # DFlash allocates aux staging in its constructor, before tree_shape exists.
        self._target_width = cfg.budget + 1
        super().__init__(vllm_config, device)
        self.tree_shape = TreeShape(self.num_speculative_steps, cfg.budget, cfg.topk)
        scorer = MarkovScorer(None) if self.markov else IndependentScorer()
        self.tree_builder = TreeBuilder(
            cfg.budget, cfg.topk, scorer, depth_penalty=cfg.depth_penalty, keep_origin_chain=cfg.keep_origin_chain
        )
        self.proposals = allocate_layout(self.max_num_reqs, cfg.budget, device)
        self.draft_tokens = self.proposals.tokens
        self.metrics = TreeMetrics(device)

    def _num_graph_context_tokens(self, num_reqs):
        return min(num_reqs * self._target_width, self.max_num_tokens)

    def capture(self):
        if self.query_cudagraph_manager.needs_capture():
            self.tree_builder.prepare_for_capture(
                self.max_num_reqs, self.vllm_config.model_config.get_vocab_size(), self.tree_shape.depth, self.device
            )
        super().capture()

    def bind_runner(self, runner):
        if runner.use_pp or runner.pcp_manager is not None or runner.dcp_size != 1:
            raise ValueError("Tree verification requires PP1 and unsharded contexts")
        self.pool = allocate_layout(runner.req_states.max_num_reqs, self.tree_shape.budget, runner.device)
        runner.req_states.draft_tokens = self.pool.tokens
        runner.draft_tokens_handler = TreeDraftTokensHandler(runner.device, runner.req_states, self)

    def _generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ):
        hidden = self._run_model(
            num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
        )
        sample = hidden[self.sample_indices[: num_reqs * self.tree_shape.depth]]
        if self.markov:
            self.tree_builder.scorer.model = self.model
            logits = self.model.compute_draft_logits(sample)
        else:
            logits = self.compute_draft_logits(sample, 0)
        roots = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req : self.num_query_per_req]
        self.tree_builder.build(
            logits.reshape(num_reqs, self.tree_shape.depth, -1),
            select_layout(self.proposals, slice(num_reqs)),
            root_token_ids=roots,
        )

    def propose(
        self,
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
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        if not dummy_run:
            if hasattr(input_batch, "tree_acceptance"):
                self.metrics.record(input_batch, input_batch.tree_acceptance)
            compact_context(input_batch, last_hidden_states, aux_hidden_states)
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
            publish(self.pool, self.proposals, input_batch.idx_mapping[: input_batch.num_reqs])
        return tokens


class AscendTreeSpeculator(_TreeDraft, AscendDFlashSpeculator):
    """Independent DFlash depth scores."""


class AscendDSparkTreeSpeculator(_TreeDraft, AscendDSparkSpeculator):
    """V4.1 DSpark uses parent-conditioned Markov scores."""

    markov = True
