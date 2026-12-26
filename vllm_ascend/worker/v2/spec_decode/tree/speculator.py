# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 tree proposals, using the upstream drafter's context and query passes."""

from vllm.config import CUDAGraphMode

from vllm_ascend.tree_config import TreeSpecDecodeConfig
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

from .builder import TreeBuilder
from .draft_tokens import TreeDraftTokensHandler
from .metrics import TreeGraphStats, TreeMetrics
from .node_pool import allocate_layout, publish, select_layout
from .scoring import IndependentScorer, MarkovScorer
from .shape import TreeShape
from .verify_state import A5TreeVerifyState


class _TreeDraft:
    markov = False

    def __init__(self, vllm_config, device):
        cfg = TreeSpecDecodeConfig.parse(vllm_config.additional_config["tree_spec_decode"])
        cfg.validate_backend(vllm_config.speculative_config)
        # DFlash allocates aux staging in its constructor, before tree_shape exists.
        self._target_width = cfg.budget + 1
        self._best_first = cfg.tree_builder_mode == "best-first"
        super().__init__(vllm_config, device)
        self.tree_shape = TreeShape(self.num_speculative_steps, cfg.budget, cfg.topk)
        scorer = MarkovScorer(None) if self.markov else IndependentScorer()
        self.tree_builder = TreeBuilder(
            cfg.budget,
            cfg.topk,
            scorer,
            depth_penalty=cfg.depth_penalty,
            keep_origin_chain=cfg.keep_origin_chain,
            builder_mode=cfg.tree_builder_mode,
            max_depth=cfg.max_depth,
        )
        self.proposals = allocate_layout(self.max_num_reqs, cfg.budget, device)
        self.draft_tokens = self.proposals.tokens
        self.metrics = TreeMetrics(device)
        self.graph_stats = TreeGraphStats()

    def _num_graph_context_tokens(self, num_reqs):
        return min(num_reqs * self._target_width, self.max_num_tokens)

    def capture(self):
        self.verify_state.prepare_workspace()
        if self.query_cudagraph_manager.needs_capture():
            self.tree_builder.prepare_for_capture(
                self.max_num_reqs, self.vllm_config.model_config.get_vocab_size(), self.tree_shape.depth, self.device
            )
        super().capture()
        self.graph_stats.record_capture("draft", len(self.query_cudagraph_manager.graphs))

    def _prepare_graph_replay(self, *args, **kwargs):
        super()._prepare_graph_replay(*args, **kwargs)
        self._draft_execution = "replay"

    def bind_runner(self, runner):
        if runner.use_pp or runner.pcp_manager is not None or runner.dcp_size != 1:
            raise ValueError("Tree verification requires PP1 and unsharded contexts")
        runner.vllm_config._check_supports_watermarking(custom_sampler=True)
        self.pool = allocate_layout(runner.req_states.max_num_reqs, self.tree_shape.budget, runner.device)
        self.verify_state = A5TreeVerifyState(
            self.pool, self.tree_shape, runner.compilation_config.static_forward_context, self.graph_stats
        )
        runner.req_states.draft_tokens = self.pool.tokens
        runner.draft_tokens_handler = TreeDraftTokensHandler(runner.device, runner.req_states, self)

    def add_request(self, req_index, new_req_data):
        params = getattr(new_req_data, "sampling_params", None)
        if self._best_first and params is not None and params.temperature != 0:
            raise ValueError("Best-first tree verification requires greedy sampling (temperature=0)")
        super().add_request(req_index, new_req_data)
        self.verify_state.reset_request(req_index)

    def commit_spec_tree(self, input_batch, num_sampled):
        if getattr(input_batch, "tree_acceptance", None) is not None:
            self.verify_state.commit_step(input_batch, num_sampled)

    def _generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ):
        self._draft_execution = "eager"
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
        live = not (
            dummy_run
            or is_profile
            or getattr(input_batch, "is_dummy", False)
            or getattr(getattr(self, "model_state", None), "is_runtime_idle_dp_run", False)
        ) and input_batch.num_reqs > 0
        if live and getattr(input_batch, "tree_acceptance", None) is not None:
            self.metrics.record(input_batch, input_batch.tree_acceptance)
            self.verify_state.compact_step(input_batch, last_hidden_states, aux_hidden_states)
        # DSpark may force a query for collective participation or skip it
        # after DP negotiation. Only publish a query actually executed here.
        self._draft_execution = None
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
            if num_speculative_tokens == 0 or self._draft_execution is None:
                self.verify_state.reset_request(indices)
            else:
                publish(self.pool, self.proposals, indices)
            if self._draft_execution == "replay":
                self.graph_stats.record_lookup("draft", hit=True)
                self.graph_stats.record_replay("draft")
            elif self._draft_execution == "eager" and self.query_cudagraph_manager.graphs:
                self.graph_stats.record_lookup("draft", hit=False)
                self.graph_stats.record_fallback("draft")
        return tokens


class AscendTreeSpeculator(_TreeDraft, AscendDFlashSpeculator):
    """Independent DFlash depth scores."""


class AscendDSparkTreeSpeculator(_TreeDraft, AscendDSparkSpeculator):
    """V4.1 DSpark uses parent-conditioned Markov scores."""

    markov = True
