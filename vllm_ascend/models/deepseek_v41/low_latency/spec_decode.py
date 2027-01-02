# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, VocabParallelMode
from vllm_ascend.worker.v2.aclgraph_utils import ModelWithContext

from ..dspark import DeepseekV41DSparkModel, DSparkDeepseekV41ForCausalLM
from . import is_uniform_dspark_decode_batch, ops
from .shape import (
    AUX_LAYERS,
    DRAFT_LAYERS,
    HIDDEN,
    HIDDEN_SHARD,
    TP_SIZE,
    VOCAB,
    VOCAB_SHARD,
    DecodeShape,
    DeferredTail,
    DraftStepPlan,
)

_MAX_DRAFT_STAGE_TOKENS = 2048
_MARKOV_META_WORDS = 8


class _MarkovPrepInputs(NamedTuple):
    """Positional tuple matching the fused SWA-metadata Markov prep kernel contract."""

    idx_mapping: torch.Tensor
    sample_pos: torch.Tensor
    prev_token: torch.Tensor
    temperatures: torch.Tensor
    seeds: torch.Tensor
    rank: int
    vocab_rows: int
    meta_buf: torch.Tensor
    noise_buf: torch.Tensor


def tp8_window(shard: torch.Tensor):
    tp = get_tp_group()
    ctx = tp.device_communicator.ubmem_ctx
    return (
        ctx
        if (
            tp.world_size == TP_SIZE
            and ctx is not None
            and ctx.config.enable_large_ag_2d is True
            and ctx.can_all_gather(shard, dim=1) is True
        )
        else None
    )


def _lmhead_ok(processor: Any, lm_head: Any) -> bool:
    return (
        type(processor) is AscendLogitsProcessor
        and processor.org_vocab_size == VOCAB
        and processor.scale == 1.0
        and processor.soft_cap is None
        and not processor.logits_as_input
        and processor.projection_hook is None
        and processor.head_dtype in (None, torch.bfloat16)
        and processor.use_all_gather is True
        and lm_head.tp_size == TP_SIZE
        and lm_head.parallel_mode is VocabParallelMode.STANDARD
        and getattr(lm_head, "bias", None) is None
    )


def _draft_owner(model: Any) -> Any | None:
    owner = (
        model.get_original_model()
        if type(model) is ModelWithContext and model.is_draft_model and not model.is_draft_model_prefill
        else model
    )
    return (
        owner if type(owner) is DSparkDeepseekV41ForCausalLM and type(owner.model) is DeepseekV41DSparkModel else None
    )


def _supports_draft_logits(cache: Any | None, shape: DecodeShape) -> bool:
    return (
        cache is not None
        and cache.row_mapping is None
        and cache.values.dtype == torch.bfloat16
        and cache.values.shape[1:] == (shape.draft_rows, VOCAB)
    )


@dataclass(frozen=True)
class CachedDecodeIndices:
    idx_mapping: torch.Tensor
    cu_num_logits: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor
    query_start_loc: torch.Tensor


@dataclass
class ActiveDecodeStep:
    batch: Any
    slot: int
    num_spec_tokens: int
    aux_hidden_states: list[torch.Tensor] | None = None
    counts: tuple[torch.Tensor, torch.Tensor] | None = None


def prepare_indices(
    cache: dict[int, CachedDecodeIndices],
    slot: int,
    mapping_np,
    runner: Any,
    shape: DecodeShape,
    *,
    prefill_len=None,
):
    """One blocking host copy per request slot, bounded by runner capacity."""
    if slot not in cache:
        mapping = torch.from_numpy(mapping_np).to(runner.device, copy=True)
        query = torch.full_like(runner.input_buffers.query_start_loc, shape.target_rows)
        query[0].zero_()
        positions = torch.arange(shape.target_rows, device=runner.device, dtype=torch.int32)
        cache[slot] = CachedDecodeIndices(mapping, query[:2], mapping.repeat(shape.target_rows), positions, query)
    cached = cache[slot]
    logits = try_stage_target(runner.input_buffers, runner.req_states, cached.idx_mapping, prefill_len)
    if logits is None:
        return None
    runner.input_buffers.query_start_loc.copy_(cached.query_start_loc)
    return cached, logits


def try_stage_target(buffers: Any, states: Any, mapping: torch.Tensor, prefill_len=None):
    return ops.stage_target(
        mapping,
        states.num_computed_tokens.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        states.prefill_len.gpu if prefill_len is None else prefill_len,
        buffers.positions,
        buffers.seq_lens,
        buffers.input_ids,
        buffers.is_padding,
    )


def _build_draft_stage(policy: LowLatencyDSparkController, runner: Any, aux: list[torch.Tensor] | None):
    draft = runner.speculator
    if (
        draft.num_speculative_steps != policy.shape.num_spec
        or draft.max_num_reqs != policy.shape.max_reqs
        or not policy.shape.target_rows <= draft.max_num_tokens <= _MAX_DRAFT_STAGE_TOKENS
        or draft.temperature is None
        or draft.seeds is None
        or draft._aux_staging is None
        or aux is None
        or len(aux) != len(AUX_LAYERS)
        or len(draft.draft_kv_cache_group_ids) != 1
        or runner.sampler.penalties_state.output_bin_counts is None
    ):
        return None

    states, gid, query = runner.req_states, draft.draft_kv_cache_group_ids[0], draft.input_buffers
    group, page = draft.attn_groups[gid][0], draft.block_tables.block_sizes[gid]
    return ops.DraftStage(
        computed=states.num_computed_tokens.gpu,
        last=states.last_sampled_tokens,
        bins=runner.sampler.penalties_state.output_bin_counts,
        history=states.all_token_ids.gpu,
        total=states.total_len.gpu,
        next_prefill=states.next_prefill_tokens,
        temperature=runner.sampler.sampling_states.temperature.gpu,
        block_table=draft.block_tables.input_block_tables[gid],
        aux=tuple(tensor[: policy.shape.target_rows] for tensor in aux),
        query_ids=query.input_ids,
        query_pos=query.positions,
        query_start=query.query_start_loc,
        query_lens=query.seq_lens,
        query_slots=draft.block_tables.slot_mappings[gid],
        query_padding=query.is_padding,
        context_pos=draft.context_positions,
        context_slots=draft._context_slot_mappings[0],
        sample_idx=draft.sample_indices,
        sample_pos=draft.sample_pos,
        sample_req=draft.sample_idx_mapping,
        out_temp=draft.temperature,
        out_seeds=draft.seeds,
        staging=draft._aux_staging,
        mask_id=draft.parallel_drafting_token_id,
        page_size=page,
        block_stride=group.kernel_block_stride * group.kernel_block_size if group.kernel_block_stride else page,
        max_len=draft.max_model_len,
        max_reqs=draft.max_num_reqs,
        max_tokens=draft.max_num_tokens,
        pad_slot_id=PAD_SLOT_ID,
    )


class LowLatencyDSparkController:
    """Cohesive helper owned by ``AscendDSparkSpeculator`` for TP8 low-latency drafting."""

    def __init__(self, speculator, shape, *, vector_cores, entropy_verify):
        self.shape = shape
        self.vector_cores = vector_cores
        self.entropy_verify = entropy_verify
        self.speculator = speculator
        self.sharded_vocab_cache: Any | None = None
        self.sharded_cache_ctx: Any | None = None
        self._prepared_markov: tuple[torch.Tensor, torch.Tensor] | None = None
        self._markov_meta: torch.Tensor | None = None
        self._markov_noise: torch.Tensor | None = None

        self._staged_manager: Any = None

    def reset_replay(self):
        self._staged_manager = None
        self.sharded_cache_ctx = None
        self._prepared_markov = None

    def try_prepare_graph_forward(self, num_reqs, attn_metadata):
        """Capture live SWA and Markov updates before the draft graph consumes its buffers."""
        prepared = self._prepare_draft_kv(num_reqs, attn_metadata)
        spec = self.speculator
        self._staged_manager = None
        if (
            not prepared
            or attn_metadata is None
            or spec.max_num_reqs != self.shape.max_reqs
            or spec.supports_decode_metadata_update
            or spec._num_rejected is not None
        ):
            return prepared
        rows = self.shape.draft_rows
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, rows, num_reqs, rows)
        metadata = self.try_replay_metadata(desc, num_reqs, spec.arange_np[:2] * rows, spec._group_causal, capture=True)
        if metadata is not None:
            attn_metadata.update(metadata)
            if torch.npu.is_current_stream_capturing():
                self._staged_manager = spec.query_cudagraph_manager
        return prepared

    def try_staged_replay(self, batch):
        """Replay only when stage_draft has already published the query and context."""
        spec, manager = self.speculator, self._staged_manager
        if (
            manager is None
            or manager is not spec.query_cudagraph_manager
            or spec.dcp_size != 1
            or spec.pcp_manager is not None
            or spec._num_rejected is not None
            or not spec.model_state.draft_ready(batch)
            or (batch.num_reqs, batch.num_tokens) != (self.shape.max_reqs, self.shape.target_rows)
            or spec.eplb_state is not None
        ):
            return None
        rows = self.shape.draft_rows
        desc = manager.dispatch(batch.num_reqs, rows, rows, 0)
        if desc.cg_mode != CUDAGraphMode.FULL or desc.num_tokens != rows or manager.graphs[desc].tasks:
            return None
        manager.run_fullgraph(desc)
        return spec.draft_tokens[: batch.num_reqs]

    def try_replay_metadata(self, desc, num_reqs, query_start_loc, causal, *, capture=False):
        """Refresh the single SWA group's buffers without rebuilding unrelated cache groups."""
        spec = self.speculator
        if (
            not self._is_single_anchor(num_reqs)
            or (desc.num_reqs, desc.num_tokens) != (num_reqs, self.shape.draft_rows)
            or len(spec.draft_kv_cache_group_ids) != 1
            or spec.use_dcp
            or spec.pcp_manager is not None
        ):
            return None
        if not capture and ((graph := spec.query_cudagraph_manager.graphs.get(desc)) is None or graph.tasks):
            return None

        gid = spec.draft_kv_cache_group_ids[0]
        groups = spec.attn_groups[gid]
        if len(groups) != 1 or (causal if isinstance(causal, bool) else causal.get(gid, True)):
            return None

        group = groups[0]
        builder = group.get_metadata_builder(0)
        if builder._cache_kind != "swa" or not builder._uses_a5_packed_cache:
            return None

        inputs, rows = spec.input_buffers, self.shape.draft_rows
        common = AscendCommonAttentionMetadata(
            query_start_loc=inputs.query_start_loc[: num_reqs + 1],
            query_start_loc_cpu=torch.from_numpy(query_start_loc),
            seq_lens=inputs.seq_lens[:num_reqs],
            positions=inputs.positions[:rows],
            num_reqs=num_reqs,
            num_actual_tokens=rows,
            num_input_tokens=rows,
            max_query_len=rows,
            max_seq_len=spec.max_model_len,
            block_table_tensor=spec.block_tables.input_block_tables[gid][:num_reqs],
            slot_mapping=spec.block_tables.slot_mappings[gid, :rows],
            is_prefilling=spec.draft_is_prefilling[:num_reqs],
            causal=False,
            attn_state=AscendAttentionState.ChunkedPrefill,
        )
        with self.markov_prep_scope(num_reqs, desc):
            metadata = builder.build_for_drafting(common, draft_index=0)
        return dict.fromkeys(group.layer_names, metadata)

    def bind_draft_cache(self, runner: Any) -> None:
        spec = self.speculator
        cache = spec.draft_logits
        if (
            runner.batch_sharder is None
            and spec._sharded_sequential_comm is None
            and _supports_draft_logits(cache, self.shape)
            and cache.values.is_contiguous()
        ):
            self.sharded_vocab_cache = cache

    def restore_draft_rows(self, batch: Any) -> None:
        spec = self.speculator
        if (
            self.sharded_cache_ctx is not None
            and batch.num_draft_tokens
            and self.sharded_vocab_cache is not None
            and spec.draft_logits is self.sharded_vocab_cache
        ):
            ops.restore_draft_cache(spec.draft_logits.values, batch.idx_mapping, self.sharded_cache_ctx)

    def _is_single_anchor(self, num_reqs: int) -> bool:
        spec = self.speculator
        return (
            num_reqs == self.shape.max_reqs
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and spec.sample_from_anchor is True
            and spec.num_query_per_req == spec.num_speculative_steps == self.shape.draft_rows
            and not spec.context_kv_only
        )

    def _plain_markov_ok(self, num_reqs: int) -> bool:
        spec = self.speculator
        return (
            self._is_single_anchor(num_reqs)
            and spec._draft_topk is None
            and spec._sharded_sequential_comm is None
            and spec._d2t_scatter_index is None
            and spec.draft_watermarker is None
            and spec.acceptance_estimator is None
            and not spec.use_fp64_gumbel
        )

    def _prepare_draft_kv(self, num_reqs: int, attn_metadata: Any) -> bool:
        spec = self.speculator
        aux_staging = spec._aux_staging
        layer_group_idx = spec._layer_group_idx
        if (
            not self._is_single_anchor(num_reqs)
            or aux_staging is None
            or layer_group_idx is None
            or len(layer_group_idx) != DRAFT_LAYERS
            or spec._num_graph_context_tokens(num_reqs) != self.shape.target_rows
        ):
            return False
        owner = _draft_owner(spec.model)
        if owner is None:
            return False

        model = owner.model
        layers = [layer.self_attn for layer in model.layers.values()]
        if len(layers) != DRAFT_LAYERS or model.num_dspark_layers != DRAFT_LAYERS:
            return False
        fc = model.main_proj
        aux = aux_staging[: self.shape.target_rows]
        shard_elems = self.shape.target_rows * HIDDEN_SHARD
        fc_ctx = (
            tp8_window(aux.view(-1)[:shard_elems].view(self.shape.target_rows, HIDDEN_SHARD))
            if aux.numel() >= shard_elems
            else None
        )
        kv = ops.try_project_draft_context(
            aux,
            spec.hidden_states[: self.shape.target_rows],
            model.main_norm.weight,
            model.main_norm.variance_epsilon,
            model.context_wkv_proj.weight,
            model.context_wkv_proj.weight_scale,
            fc_tensors=(fc.weight, fc.weight_scale) if fc_ctx is not None else None,
            fc_ctx=fc_ctx,
            fc_owner=fc,
            fallback_proj=fc,
        )
        if kv is None:
            return False
        spec.prepare_context_anchor(num_reqs, spec.target_input_buffers.query_start_loc, spec._num_rejected)
        positions = spec.context_positions[: self.shape.target_rows]
        slots = tuple(spec._context_slot_mappings[idx][: self.shape.target_rows] for idx in layer_group_idx)
        first = layers[0].rotary_emb
        if not ops.try_store_draft_context_kv(
            kv,
            positions,
            slots,
            tuple(attn.kv_norm.weight for attn in layers),
            tuple(attn.dsa_attn.swa_cache_layer.kv_cache for attn in layers),
            first.full_rope_cos,
            first.full_rope_sin,
            vector_cores=self.vector_cores,
        ):
            rope = get_cos_and_sin_dsa(positions, layer_names=[attn.rotary_emb.layername for attn in layers])
            for attn, rows, mapping in zip(layers, kv.unbind(1), slots, strict=True):
                model._store_standard_swa_kv(model._project_shared_kv(rows, positions, attn, rope=rope), mapping, attn)
        if attn_metadata is not None and spec.supports_decode_metadata_update:
            spec._update_draft_decode_metadata(attn_metadata, num_reqs)
        return True

    def _ensure_markov_buffers(self, device: torch.device):
        if self._markov_meta is not None:
            return self._markov_meta, self._markov_noise
        if torch.npu.is_current_stream_capturing():
            return None
        self._markov_meta = torch.empty(_MARKOV_META_WORDS, dtype=torch.int32, device=device)
        self._markov_noise = torch.empty((self.shape.draft_rows, VOCAB_SHARD), dtype=torch.float32, device=device)
        return self._markov_meta, self._markov_noise

    def _can_fuse_markov_prep(self, num_reqs: int) -> bool:
        spec = self.speculator
        cache = spec.draft_logits
        return (
            self._plain_markov_ok(num_reqs)
            and _supports_draft_logits(cache, self.shape)
            and spec.temperature is not None
            and spec.seeds is not None
        )

    @contextmanager
    def markov_prep_scope(self, num_reqs: int, batch_desc: Any):
        self._prepared_markov = None
        is_full = batch_desc.cg_mode == CUDAGraphMode.FULL
        plan = DraftStepPlan(is_full)
        builders: list[Any] = []
        spec = self.speculator
        armed: _MarkovPrepInputs | None = None
        try:
            for group_list in spec.attn_groups:
                for group in group_list if isinstance(group_list, (list, tuple)) else (group_list,):
                    builder = group.get_metadata_builder(0)
                    builder.set_draft_step_plan(plan)
                    builders.append(builder)
            if batch_desc.num_tokens == self.shape.draft_rows and self._can_fuse_markov_prep(num_reqs):
                ctx = tp8_window(spec.hidden_states[: self.shape.draft_rows])
                bufs = self._ensure_markov_buffers(spec.hidden_states.device) if ctx is not None else None
                draft_logits = spec.draft_logits
                temperature = spec.temperature
                seeds = spec.seeds
                if (
                    is_full
                    and ctx is not None
                    and bufs is not None
                    and draft_logits is not None
                    and temperature is not None
                    and seeds is not None
                ):
                    armed = _MarkovPrepInputs(
                        idx_mapping=spec.sample_idx_mapping[: self.shape.draft_rows],
                        sample_pos=spec.sample_pos[: self.shape.draft_rows],
                        prev_token=spec.input_buffers.input_ids[:1],
                        temperatures=temperature,
                        seeds=seeds,
                        rank=ctx.rank,
                        vocab_rows=draft_logits.values.shape[0],
                        meta_buf=bufs[0],
                        noise_buf=bufs[1],
                    )
                    plan.markov = armed
            yield
        finally:
            for builder in builders:
                builder.set_draft_step_plan(None)
        if plan.prepared and self._markov_meta is not None and self._markov_noise is not None:
            self._prepared_markov = (self._markov_meta, self._markov_noise)
        elif armed is not None and not torch.npu.is_current_stream_capturing():
            ops.prepare_markov(
                armed.idx_mapping,
                armed.sample_pos,
                armed.prev_token,
                armed.temperatures,
                armed.seeds,
                None,
                armed.meta_buf,
                armed.noise_buf,
                armed.rank,
                min(armed.vocab_rows, armed.temperatures.numel(), armed.seeds.numel()),
                armed.vocab_rows,
            )
            self._prepared_markov = (armed.meta_buf, armed.noise_buf)

    @contextmanager
    def run_model_scope(self, num_tokens: int, cg_mode: Any):
        owner = None
        if (
            num_tokens == self.shape.draft_rows
            and cg_mode == CUDAGraphMode.FULL
            and self._is_single_anchor(self.shape.max_reqs)
        ):
            cand = _draft_owner(self.speculator.model)
            if cand is not None and getattr(cand, "do_not_compile", None) is False and cand.model.tp8_draft_embedding:
                owner = cand
        defer = num_tokens == self.shape.draft_rows and self._plain_markov_ok(self.shape.max_reqs)
        if owner is not None:
            defer_owner = owner
        elif defer:
            defer_owner = _draft_owner(self.speculator.model)
        else:
            defer_owner = None
        if owner is not None:
            owner.do_not_compile = True
        if defer_owner is not None:
            defer_owner.model._specialized_decoder.pending_tail = None
            defer_owner.model._specialized_decoder.defer_tail = defer
        try:
            yield
        except BaseException:
            if defer_owner is not None:
                defer_owner.model._specialized_decoder.pending_tail = None
            raise
        finally:
            if defer_owner is not None:
                defer_owner.model._specialized_decoder.defer_tail = False
            if owner is not None:
                owner.do_not_compile = False

    def try_sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        owner = _draft_owner(self.speculator.model)
        decoder = owner.model._specialized_decoder if owner is not None else None
        tail = decoder.pending_tail if decoder is not None else None
        if decoder is not None:
            decoder.pending_tail = None
        if self._try_sequential(num_reqs, head_hidden, owner, tail):
            return True
        if tail is not None:
            restored = ops.post_collapse_hc(*tail.operands, vector_cores=self.vector_cores)
            if restored is None:
                raise RuntimeError("Cannot materialize deferred draft tail")
            head_hidden.copy_(restored)
        return False

    def _try_sequential(
        self, num_reqs: int, head_hidden: torch.Tensor, owner: Any | None, deferred: DeferredTail | None
    ) -> bool:
        spec = self.speculator
        if not (
            self._plain_markov_ok(num_reqs)
            and head_hidden.shape == (self.shape.draft_rows, HIDDEN)
            and head_hidden.dtype == torch.bfloat16
        ):
            return False

        ctx = tp8_window(head_hidden) if owner is not None else None
        if owner is None or ctx is None or not _lmhead_ok(owner.logits_processor, owner.lm_head):
            return False
        head = owner.model.markov_head
        weights = ops.prepare_markov_weights_cached(
            head.markov_w1.weight, head.markov_w2.weight, ctx.rank, head_hidden.device, cache_owner=head
        )
        if weights is None:
            return False

        projected = None
        deferred_uncollapsed = False
        if deferred is not None:
            mix_res = ops.try_tp8_mix_lmhead_projection(
                *deferred.operands,
                owner.model.norm.weight,
                float(owner.model.norm.variance_epsilon),
                owner.lm_head.weight,
                cache_owner=owner.lm_head,
            )
            if mix_res is not None:
                projected = (mix_res[0], mix_res[1])
                deferred_uncollapsed = True
            else:
                collapsed = ops.post_collapse_hc(*deferred.operands, vector_cores=self.vector_cores)
                if collapsed is None:
                    return False
                head_hidden = collapsed
        if projected is None:
            projected = ops.try_tp8_lmhead_projection(
                owner.model.norm(head_hidden),
                owner.lm_head.weight,
                gather=False,
                greedy=False,
                ubmem_ctx=None,
                cache_owner=owner.lm_head,
            )
        if projected is None:
            return False

        cache = spec.draft_logits
        sharded = cache is not None and self.sharded_vocab_cache is cache
        prepared = self._prepared_markov
        self._prepared_markov = None
        if prepared is None and self._can_fuse_markov_prep(num_reqs) and torch.npu.is_current_stream_capturing():
            # Capture only pins static buffer addresses; replay populates them in the SWA metadata kernel.
            prepared = self._ensure_markov_buffers(head_hidden.device)
        has_cache = cache is not None
        draft_logits = cache.values if has_cache else None
        temperature = spec.temperature if has_cache else None
        seeds = spec.seeds if has_cache else None
        prepared_markov = prepared if (has_cache and temperature is not None and seeds is not None) else None
        embeds = ops.run_tp8_dspark_markov_chain(
            projected[0],
            *weights,
            spec.sample_idx_mapping[: self.shape.draft_rows],
            spec.sample_pos[: self.shape.draft_rows],
            spec.input_buffers.input_ids[:1],
            spec.draft_tokens[0, : self.shape.draft_rows],
            ctx,
            draft_logits=draft_logits,
            temperature=temperature,
            seeds=seeds,
            sharded=sharded,
            prepared=prepared_markov,
        )
        if sharded:
            self.sharded_cache_ctx = ctx
        if embeds is not None:
            if deferred_uncollapsed and deferred is not None:
                collapsed = ops.post_collapse_hc(*deferred.operands, vector_cores=self.vector_cores)
                if collapsed is None:
                    raise RuntimeError("Cannot materialize deferred draft tail for confidence head")
                head_hidden = collapsed
            confidence = spec._confidence(head_hidden, embeds, spec.draft_tokens[:1].shape)
            if confidence is not None:
                spec.draft_token_confidence_probs[:1] = confidence
        return True


def project_tail(model, tail, *, greedy):
    norm = model.model.norm
    return ops.try_tp8_mix_lmhead_projection(
        *tail.operands,
        norm.weight,
        float(norm.variance_epsilon),
        model.lm_head.weight,
        replay_cache=tail.replay_cache,
        greedy=greedy,
        cache_owner=model.lm_head,
    )


def eligible_sampler(policy, runner, batch, slot):
    """Apply the same default sampling constraints in eager and graph replay."""
    rej = runner.rejection_sampler
    if (
        runner.masked_token_ids is not None
        or rej is None
        or rej.synthetic_conditional_rates is not None
        or rej.use_block_verification
        or rej.fly_window_size
        or rej.watermark_key is not None
        or rej.num_speculative_steps != policy.shape.num_spec
        or torch.npu.is_current_stream_capturing()
    ):
        return None
    sampler = rej.sampler
    if (
        sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.use_fp64_gumbel
        or sampler.trace_replay_state is not None
        or sampler.needs_logits_processing[slot]
        or sampler.get_logprobs_dims(batch.idx_mapping_np) is not None
        or policy.entropy_verify is not False
    ):
        return None
    return sampler


def try_tp8_sample(
    policy: LowLatencyDSparkController,
    runner: Any,
    hidden_states: torch.Tensor,
    batch: Any,
    grammar_output: Any,
    *,
    step: ActiveDecodeStep | None = None,
    deferred: DeferredTail | None = None,
):
    """Verify one resident target group via sharded MIX BF16 LMHead + UbMem."""
    if (
        step is None
        or step.batch is not batch
        or grammar_output is not None
        or not is_uniform_dspark_decode_batch(batch, policy.shape)
        or batch.num_draft_tokens != policy.shape.num_spec
        or hidden_states.shape != (policy.shape.target_rows, HIDDEN)
        or hidden_states.dtype != torch.bfloat16
        or batch.logits_indices.shape != (policy.shape.target_rows,)
        or step.slot != batch.idx_mapping_np[0]
    ):
        return None
    sampler = eligible_sampler(policy, runner, batch, step.slot)
    if sampler is None:
        return None
    temperature = sampler.sampling_states.temperature.np[step.slot]
    if temperature not in (0.0, 1.0):
        return None
    greedy = bool(temperature == 0.0)
    cache = seeds = None
    if not greedy:
        draft = runner.speculator.draft_logits
        if not _supports_draft_logits(draft, policy.shape) or step.slot >= draft.values.shape[0]:
            return None
        cache, seeds = draft.values, sampler.sampling_states.seeds.gpu

    model = getattr(runner.model_state.model, "language_model", runner.model_state.model)
    ctx = tp8_window(hidden_states)
    if ctx is None or not _lmhead_ok(model.logits_processor, model.lm_head):
        return None
    if deferred is not None:
        mix_res = project_tail(model, deferred, greedy=greedy)
        projected = (mix_res[0], mix_res[1]) if mix_res is not None else None
    else:
        projected = ops.try_tp8_lmhead_projection(
            hidden_states, model.lm_head.weight, gather=False, greedy=greedy, ubmem_ctx=None, cache_owner=model.lm_head
        )
    if projected is None:
        return None
    shard, pairs = projected
    table, cu = runner.req_states.draft_tokens, batch.cu_num_logits
    res = ops.run_tp8_verify_and_sample(
        shard,
        batch.idx_mapping,
        batch.input_ids,
        batch.positions,
        batch.logits_indices,
        batch.expanded_local_pos,
        sampler.req_states.prefill_len.gpu,
        batch.seq_lens,
        ubmem_ctx=ctx,
        greedy=greedy,
        cache=cache,
        seeds=seeds,
        table=table,
        cu=cu,
        pairs=pairs,
        stage=None,
    )
    if res is None:
        return None
    if res.num_drafted is not None and res.num_verified is not None:
        step.counts = (res.num_drafted, res.num_verified)
    return SamplerOutput(
        sampled_token_ids=res.sampled_token_ids,
        num_sampled=res.num_sampled,
        num_rejected=res.num_rejected,
        logprobs_tensors=None,
        num_nans=None,
    )


def resolve_deferred_tail(tail: DeferredTail | None, hidden: torch.Tensor, norm: Any) -> None:
    """Materialize a Resident Verify identity-mixed deferred tail into ``hidden``.

    Assumes ``hc_post`` has already been applied by Resident Verify (zero ``x``/``post``,
    identity ``comb``); not for uncollapsed draft tails.
    """
    if tail is not None:
        collapsed = (tail.pre.unsqueeze(-1) * tail.res.float()).sum(1).to(tail.res.dtype)
        hidden.copy_(norm(collapsed))
