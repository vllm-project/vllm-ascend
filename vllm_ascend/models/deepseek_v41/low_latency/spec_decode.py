# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 specialized DSpark controller, MIX BF16 LMHead projection, verification, and staging."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.utils import embedding_tp_enable, lmhead_tp_enable

from . import ActiveDecodeStep, is_single_dspark_decode_batch, is_specialized_decode_enabled


def tp8_window(shard: torch.Tensor):
    if not is_specialized_decode_enabled() or shard.device.type != "npu":
        return None
    tp = get_tp_group()
    ctx = getattr(tp.device_communicator, "ubmem_ctx", None)
    return ctx if (tp.world_size == 8 and ctx is not None and ctx.config.enable_large_ag_2d is True and ctx.can_all_gather(shard, dim=1) is True) else None


def _lmhead_ok(processor: Any, lm_head: Any) -> bool:
    from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, VocabParallelMode

    return (
        type(processor) is AscendLogitsProcessor
        and processor.org_vocab_size == 129280
        and processor.scale == 1.0
        and processor.soft_cap is None
        and not processor.logits_as_input
        and processor.projection_hook is None
        and processor.head_dtype in (None, torch.bfloat16)
        and processor.use_all_gather is True
        and lm_head.tp_size == 8
        and lm_head.parallel_mode is VocabParallelMode.STANDARD
        and getattr(lm_head, "bias", None) is None
    )


def try_stage_target(buffers: Any, states: Any, mapping: torch.Tensor):
    from dsv41_kernels.spec_decode import run_opt41_target_staging

    return run_opt41_target_staging(
        mapping, states.num_computed_tokens.gpu, states.last_sampled_tokens, states.draft_tokens,
        states.prefill_len.gpu, buffers.positions, buffers.seq_lens, buffers.input_ids, buffers.is_padding,
    )


def _build_draft_stage(runner: Any, aux: list[torch.Tensor] | None):
    draft = runner.speculator
    if getattr(draft, "_speculator_name", None) != "DSpark" or draft.num_speculative_steps != 5 or draft._aux_staging is None or aux is None or len(aux) != 3 or len(draft.draft_kv_cache_group_ids) != 1 or runner.sampler.penalties_state.output_bin_counts is None:
        return None
    from dsv41_kernels.spec_decode import DraftStage

    states, gid, query = runner.req_states, draft.draft_kv_cache_group_ids[0], draft.input_buffers
    group, page = draft.attn_groups[gid][0], draft.block_tables.block_sizes[gid]
    return DraftStage(
        computed=states.num_computed_tokens.gpu, last=states.last_sampled_tokens, bins=runner.sampler.penalties_state.output_bin_counts,
        history=states.all_token_ids.gpu, total=states.total_len.gpu, next_prefill=states.next_prefill_tokens,
        temperature=runner.sampler.sampling_states.temperature.gpu, block_table=draft.block_tables.input_block_tables[gid],
        aux=(aux[0][:6], aux[1][:6], aux[2][:6]), query_ids=query.input_ids, query_pos=query.positions,
        query_start=query.query_start_loc, query_lens=query.seq_lens, query_slots=draft.block_tables.slot_mappings[gid],
        query_padding=query.is_padding, context_pos=draft.context_positions, context_slots=draft._context_slot_mappings[0],
        sample_idx=draft.sample_indices, sample_pos=draft.sample_pos, sample_req=draft.sample_idx_mapping,
        out_temp=draft.temperature, out_seeds=draft.seeds, staging=draft._aux_staging, mask_id=draft.parallel_drafting_token_id,
        page_size=page, block_stride=group.kernel_block_stride * group.kernel_block_size if group.kernel_block_stride else page,
        max_len=draft.max_model_len, max_reqs=draft.max_num_reqs, max_tokens=draft.max_num_tokens, pad_slot_id=PAD_SLOT_ID,
    )


def try_stage_draft(runner: Any, batch: Any, aux: list[torch.Tensor], sampled, num_sampled, num_rejected) -> bool:
    stage = _build_draft_stage(runner, aux)
    if stage is None:
        return False
    from dsv41_kernels.spec_decode import run_opt41_draft_staging

    try:
        run_opt41_draft_staging(batch.idx_mapping, sampled, num_sampled, num_rejected, runner.sampler.sampling_states.seeds.gpu, batch.positions, stage=stage)
    except (TypeError, ValueError):
        return False
    return True


def _draft_owner(model: Any) -> Any | None:
    from vllm_ascend.worker.v2.aclgraph_utils import ModelWithContext

    from ..dspark import DeepseekV41DSparkModel, DSparkDeepseekV41ForCausalLM

    owner = model.get_original_model() if type(model) is ModelWithContext and model.is_draft_model and not model.is_draft_model_prefill else model
    return owner if type(owner) is DSparkDeepseekV41ForCausalLM and type(owner.model) is DeepseekV41DSparkModel else None


class LowLatencyDSparkController:
    """Cohesive helper owned by ``AscendDSparkSpeculator`` for TP8 low-latency drafting."""

    def __init__(self, speculator: Any) -> None:
        self.speculator = speculator
        self.sharded_vocab_cache: Any | None = None
        self.sharded_cache_ctx: Any | None = None
        self._skip_graph_replay = False
        self._prepared_markov: tuple[torch.Tensor, torch.Tensor] | None = None
        self._markov_meta: torch.Tensor | None = None
        self._markov_noise: torch.Tensor | None = None

    def bind_draft_cache(self, runner: Any) -> None:
        spec = self.speculator
        cache = spec.draft_logits
        if runner.batch_sharder is None and getattr(spec, "_sharded_sequential_comm", None) is None and cache is not None and cache.row_mapping is None and cache.values.dtype == torch.bfloat16 and cache.values.shape[1:] == (5, 129280) and cache.values.is_contiguous():
            self.sharded_vocab_cache = cache

    def restore_draft_rows(self, batch: Any) -> None:
        spec = self.speculator
        if self.sharded_cache_ctx is not None and batch.num_draft_tokens and spec.draft_logits is self.sharded_vocab_cache:
            from dsv41_kernels.spec_decode import restore_draft_cache

            restore_draft_cache(spec.draft_logits.values, batch.idx_mapping, self.sharded_cache_ctx)

    def _is_single_anchor(self, num_reqs: int) -> bool:
        spec = self.speculator
        return (
            num_reqs == 1 and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and is_specialized_decode_enabled() and not lmhead_tp_enable() and not embedding_tp_enable()
            and spec.sample_from_anchor is True and spec.num_query_per_req == spec.num_speculative_steps == 5 and not spec.context_kv_only
        )

    def _plain_markov_ok(self, num_reqs: int) -> bool:
        s = self.speculator
        return self._is_single_anchor(num_reqs) and s._draft_topk is None and s._sharded_sequential_comm is None and s._d2t_scatter_index is None and s.draft_watermarker is None and s.acceptance_estimator is None and not s.use_fp64_gumbel

    def try_prepare_graph_forward(self, num_reqs: int, attn_metadata: Any) -> bool:
        spec = self.speculator
        owner = _draft_owner(spec.model) if (self._is_single_anchor(num_reqs) and spec._aux_staging is not None and spec._layer_group_idx is not None and len(spec._layer_group_idx) == 3 and spec._num_graph_context_tokens(num_reqs) == 6) else None
        if owner is None:
            return False
        from dsv41_kernels.spec_decode import try_project_draft_context, try_store_draft_context_kv

        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

        model = owner.model
        layers = [layer.self_attn for layer in model.layers.values()]
        if len(layers) != 3 or model.num_dspark_layers != 3:
            return False
        fc, aux = model.main_proj, spec._aux_staging[:6]
        fc_ctx = tp8_window(aux.view(-1)[: 6 * 640].view(6, 640)) if aux.numel() >= 6 * 640 else None
        kv = try_project_draft_context(
            aux, spec.hidden_states[:6], model.main_norm.weight, model.main_norm.variance_epsilon,
            model.context_wkv_proj.weight, model.context_wkv_proj.weight_scale,
            fc_tensors=(fc.weight, fc.weight_scale) if fc_ctx is not None else None, fc_ctx=fc_ctx, fc_owner=fc, fallback_proj=fc,
        )
        if kv is None:
            return False
        spec.prepare_context_anchor(num_reqs, spec.target_input_buffers.query_start_loc, spec._num_rejected)
        positions = spec.context_positions[:6]
        slots = tuple(spec._context_slot_mappings[idx][:6] for idx in spec._layer_group_idx)
        first = layers[0].rotary_emb
        if not try_store_draft_context_kv(
            kv, positions, slots, tuple(a.kv_norm.weight for a in layers), tuple(a.dsa_attn.swa_cache_layer.kv_cache for a in layers),
            first.full_rope_cos, first.full_rope_sin, vector_cores=get_vectorcore_num(),
        ):
            from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa

            rope = get_cos_and_sin_dsa(positions, layer_names=[a.rotary_emb.layername for a in layers])
            for a, rows, mapping in zip(layers, kv.unbind(1), slots, strict=True):
                model._store_standard_swa_kv(model._project_shared_kv(rows, positions, a, rope=rope), mapping, a)
        if attn_metadata is not None and spec.supports_decode_metadata_update:
            spec._update_draft_decode_metadata(attn_metadata, num_reqs)
        return True

    def _ensure_markov_buffers(self, device: torch.device):
        if self._markov_meta is not None and self._markov_meta.device == device and self._markov_noise is not None:
            return self._markov_meta, self._markov_noise
        if torch.npu.is_current_stream_capturing():
            return None
        self._markov_meta = torch.empty(8, dtype=torch.int32, device=device)
        self._markov_noise = torch.empty((5, 16160), dtype=torch.float32, device=device)
        return self._markov_meta, self._markov_noise

    def _can_fuse_markov_prep(self, num_reqs: int) -> bool:
        s, cache = self.speculator, self.speculator.draft_logits
        return self._plain_markov_ok(num_reqs) and cache is not None and cache.row_mapping is None and cache.values.dtype == torch.bfloat16 and cache.values.shape[1:] == (5, 129280) and s.temperature is not None and s.seeds is not None

    @contextmanager
    def markov_prep_scope(self, num_reqs: int, batch_desc: Any):
        self._prepared_markov = None
        spec, builders, prepared_out, armed = self.speculator, [], [], None
        is_full = getattr(batch_desc, "cg_mode", None) == CUDAGraphMode.FULL
        for gl in getattr(spec, "attn_groups", ()):
            for g in (gl if isinstance(gl, (list, tuple)) else (gl,)):
                b = g.get_metadata_builder(0) if hasattr(g, "get_metadata_builder") else None
                if b is not None:
                    b._draft_full_graph = is_full
                    builders.append(b)
        if getattr(batch_desc, "num_tokens", 0) == 5 and self._can_fuse_markov_prep(num_reqs):
            ctx = tp8_window(spec.hidden_states[:5])
            bufs = self._ensure_markov_buffers(spec.hidden_states.device) if ctx is not None else None
            if is_full and ctx is not None and bufs is not None:
                armed = (spec.sample_idx_mapping[:5], spec.sample_pos[:5], spec.input_buffers.input_ids[:1], spec.temperature, spec.seeds, ctx.rank, spec.draft_logits.values.shape[0], bufs[0], bufs[1])
                for b in builders:
                    b._pending_markov_prep, b._pending_markov_prepared_out = armed, prepared_out
        try:
            yield
        finally:
            for b in builders:
                b._draft_full_graph = False
                b._pending_markov_prep = b._pending_markov_prepared_out = None
            if prepared_out and self._markov_meta is not None and self._markov_noise is not None:
                self._prepared_markov = (self._markov_meta, self._markov_noise)
            elif armed is not None and not torch.npu.is_current_stream_capturing():
                from dsv41_kernels.spec_decode.markov import _prepare

                idx_m, s_pos, prev_tok, temps, seeds, rank, nrow, m_meta, m_noise = armed
                _prepare[(40,)](idx_m, s_pos, prev_tok, temps, seeds, idx_m, m_meta, m_noise, rank, min(nrow, temps.numel(), seeds.numel()), nrow, False, True, 2048, has_auto_blockify_blacklist_op=True)
                self._prepared_markov = (m_meta, m_noise)

    @contextmanager
    def run_model_scope(self, num_tokens: int, cg_mode: CUDAGraphMode):
        owner = None
        if num_tokens == 5 and cg_mode == CUDAGraphMode.FULL and self._is_single_anchor(1):
            cand = _draft_owner(self.speculator.model)
            if cand is not None and getattr(cand, "do_not_compile", None) is False and cand.model.tp8_draft_embedding:
                owner = cand
        defer = num_tokens == 5 and self._plain_markov_ok(1)
        defer_owner = owner if owner is not None else (_draft_owner(self.speculator.model) if defer else None)
        if owner is not None:
            owner.do_not_compile = True
        if defer_owner is not None:
            defer_owner.model._defer_tail_lmhead = defer
        try:
            yield
        finally:
            if defer_owner is not None:
                defer_owner.model._defer_tail_lmhead = False
            if owner is not None:
                owner.do_not_compile = False

    def try_sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        spec = self.speculator
        if not (self._plain_markov_ok(num_reqs) and head_hidden.shape == (5, 5120) and head_hidden.dtype == torch.bfloat16):
            return False
        from dsv41_kernels.spec_decode import (
            prepare_markov_weights_cached,
            run_tp8_dspark_markov_chain,
            try_tp8_lmhead_projection,
            try_tp8_mix_lmhead_projection,
        )

        owner = _draft_owner(spec.model)
        ctx = tp8_window(head_hidden) if owner is not None else None
        if owner is None or ctx is None or not _lmhead_ok(owner.logits_processor, owner.lm_head):
            return False
        head = owner.model.markov_head
        weights = prepare_markov_weights_cached(head.markov_w1.weight, head.markov_w2.weight, ctx.rank, head_hidden.device, cache_owner=head)
        if weights is None:
            return False

        deferred = getattr(owner.model, "_pending_tail_lmhead", None)
        owner.model._pending_tail_lmhead = None
        projected = None
        if deferred is not None:
            dx, dres, dpost, dcomb, dpre, _ = deferred
            mix_res = try_tp8_mix_lmhead_projection(dx, dres, dpost, dcomb, dpre, owner.model.norm.weight, float(owner.model.norm.variance_epsilon), owner.lm_head.weight, cache_owner=owner.lm_head)
            if mix_res is not None:
                projected = (mix_res[0], mix_res[1])
            else:
                from dsv41_kernels.spec_decode import post_collapse_hc
                from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

                head_hidden = post_collapse_hc(dx, dres, dpost, dcomb, dpre, vector_cores=get_vectorcore_num())
                if head_hidden is None:
                    return False
        if projected is None:
            projected = try_tp8_lmhead_projection(owner.model.norm(head_hidden), owner.lm_head.weight, gather=False, greedy=False, ubmem_ctx=None, cache_owner=owner.lm_head)
        if projected is None:
            return False

        cache = spec.draft_logits
        sharded = cache is not None and self.sharded_vocab_cache is cache
        prepared = self._prepared_markov
        if prepared is None and self._can_fuse_markov_prep(num_reqs) and torch.npu.is_current_stream_capturing():
            prepared = self._ensure_markov_buffers(head_hidden.device)
        embeds = run_tp8_dspark_markov_chain(
            projected[0], *weights, spec.sample_idx_mapping[:5], spec.sample_pos[:5], spec.input_buffers.input_ids[:1], spec.draft_tokens[0, :5], ctx,
            draft_logits=cache.values if cache is not None else None, temperature=spec.temperature if cache is not None else None,
            seeds=spec.seeds if cache is not None else None, sharded=sharded,
            prepared=prepared if (cache is not None and spec.temperature is not None and spec.seeds is not None) else None,
        )
        if sharded:
            self.sharded_cache_ctx = ctx
        if embeds is not None:
            confidence = spec._confidence(head_hidden, embeds, spec.draft_tokens[:1].shape)
            if confidence is not None:
                spec.draft_token_confidence_probs[:1] = confidence
        return True

    @contextmanager
    def propose_scope(self, input_batch: Any):
        active = self._skip_graph_replay and input_batch.num_reqs == 1 and input_batch.num_tokens == 6
        saved = self.speculator.draft_kv_cache_group_ids if active else None
        if active:
            self.speculator.draft_kv_cache_group_ids = ()
        else:
            self._skip_graph_replay = False
        self._prepared_markov = None
        try:
            yield
        finally:
            if saved is not None:
                self.speculator.draft_kv_cache_group_ids = saved
            self._skip_graph_replay = False
            self._prepared_markov = None

    def should_skip_replay_prep(self, num_graph_reqs: int, dummy_run: bool) -> bool:
        return self._skip_graph_replay and num_graph_reqs == 1 and self.speculator._num_rejected is None and not dummy_run


def try_tp8_sample(runner: Any, hidden_states: torch.Tensor, batch: Any, grammar_output: Any, *, step: ActiveDecodeStep | None = None):
    """Verify one 6-row target group via sharded MIX BF16 LMHead + UbMem."""
    if (
        step is None or step.batch is not batch or grammar_output is not None or not is_single_dspark_decode_batch(batch)
        or batch.num_draft_tokens != 5 or hidden_states.shape != (6, 5120) or hidden_states.dtype != torch.bfloat16
        or batch.logits_indices.shape != (6,) or step.slot != batch.idx_mapping_np[0]
    ):
        return None
    rej = runner.rejection_sampler
    if runner.masked_token_ids is not None or rej is None or rej.synthetic_conditional_rates is not None or rej.use_block_verification or rej.fly_window_size or rej.watermark_key is not None or rej.num_speculative_steps != 5 or torch.npu.is_current_stream_capturing():
        return None
    sampler = rej.sampler
    if sampler.compute_nans or sampler.return_sampling_mask or sampler.use_fp64_gumbel or sampler.trace_replay_state is not None or sampler.needs_logits_processing[step.slot] or sampler.get_logprobs_dims(batch.idx_mapping_np) is not None or get_ascend_config().rejection_sampler_config.enable_entropy_verify is not False:
        return None
    temperature = sampler.sampling_states.temperature.np[step.slot]
    if temperature not in (0.0, 1.0):
        return None
    greedy = bool(temperature == 0.0)
    cache = seeds = None
    if not greedy:
        draft = runner.speculator.draft_logits
        if draft is None or draft.row_mapping is not None or draft.values.dtype != torch.bfloat16 or draft.values.shape[1:] != (5, 129280) or step.slot >= draft.values.shape[0]:
            return None
        cache, seeds = draft.values, sampler.sampling_states.seeds.gpu

    from dsv41_kernels.spec_decode import run_tp8_verify_and_sample, try_tp8_lmhead_projection, try_tp8_mix_lmhead_projection
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    model = getattr(runner.model_state.model, "language_model", runner.model_state.model)
    ctx = tp8_window(hidden_states)
    if ctx is None or not _lmhead_ok(getattr(model, "logits_processor", None), model.lm_head):
        return None
    deferred = getattr(model.model, "_deferred_tail_lmhead_by_ptr", {}).get(hidden_states.data_ptr())
    if deferred is not None:
        dx, dres, dpost, dcomb, dpre, daux_in, daux_out = deferred
        mix_res = try_tp8_mix_lmhead_projection(dx, dres, dpost, dcomb, dpre, model.model.norm.weight, float(model.model.norm.variance_epsilon), model.lm_head.weight, aux_inputs=daux_in, aux_outputs=daux_out, greedy=greedy, cache_owner=model.lm_head)
        projected = (mix_res[0], mix_res[1]) if mix_res is not None else None
    else:
        projected = try_tp8_lmhead_projection(hidden_states, model.lm_head.weight, gather=False, greedy=greedy, ubmem_ctx=None, cache_owner=model.lm_head)
    if projected is None:
        return None
    shard, pairs = projected
    table, cu = runner.req_states.draft_tokens, batch.cu_num_logits
    stage = None
    if not greedy and step.aux_hidden_states is not None and table.dtype == torch.int64 and cu.dtype == torch.int32:
        stage = _build_draft_stage(runner, step.aux_hidden_states)
        if stage is not None:
            try:
                stage.fused_arguments(shard)
            except (ValueError, TypeError):
                stage = None

    res = run_tp8_verify_and_sample(
        shard, batch.idx_mapping, batch.input_ids, batch.positions, batch.logits_indices,
        batch.expanded_local_pos, sampler.req_states.prefill_len.gpu, batch.seq_lens,
        ubmem_ctx=ctx, greedy=greedy, cache=cache, seeds=seeds, table=table, cu=cu, pairs=pairs, stage=stage,
    )
    if res is None:
        return None
    if res.num_drafted is not None and res.num_verified is not None:
        step.counts = (res.num_drafted, res.num_verified)
    if res.staged is True:
        step.stage_done = True
        step.staged_buffers = (res.sampled_token_ids, res.num_sampled, res.num_rejected)
    return SamplerOutput(sampled_token_ids=res.sampled_token_ids, num_sampled=res.num_sampled, num_rejected=res.num_rejected, logprobs_tensors=None, num_nans=None)
