# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Worker-level TP8 specialized decode runtime, metadata replay, and ACLGraph policy."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, suppress
from copy import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.distributed.ubmem_comm import allow_standalone_collective
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata, build_attn_state

from . import is_uniform_dspark_decode_batch, ops
from .shape import AUX_LAYERS

_VERIFY_LAUNCH_AIV = 8


def _same_bindings(previous, current) -> bool:
    # Views can be recreated while the pinned base storage stays live.
    return previous[0] is current[0] and all(
        a.is_set_to(b) and a.dtype == b.dtype for a, b in zip(previous[1:], current[1:], strict=True)
    )


def _capture_graph(fn: Callable[[], Any]) -> tuple[torch.npu.NPUGraph, Any]:
    """Capture warm producers on a dedicated stream without device-wide sync."""
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(torch.npu.Stream()):
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            result = fn()
        except BaseException:
            with suppress(Exception):
                graph.capture_end()
            raise
        graph.capture_end()
        return graph, result


@dataclass(frozen=True, slots=True)
class _FixedBlocks:
    gpu: torch.Tensor


@dataclass(slots=True)
class _GreedyVerifyPlan:
    """Three-state greedy verification cache: unprimed (None), warmed (graph=None), or captured."""

    key: tuple[Any, ...]
    graph: torch.npu.NPUGraph | None
    out: Any
    bindings: tuple[Any, ...]


@dataclass(slots=True)
class CapturedDecodeOutputs:
    tensors: tuple[torch.Tensor, ...]
    tail: Any
    draft_stage: Any | None = None
    verify: _GreedyVerifyPlan | None = None


@dataclass(slots=True)
class _InputReplay:
    key: tuple[Any, ...]
    graph: torch.npu.NPUGraph
    staged: tuple[Any, ...]
    attention: tuple[Any, ...]
    engram: dict[str, torch.Tensor]
    prefill_len: torch.Tensor
    num_blocks: torch.Tensor

    def replay(self, runner: Any) -> None:
        # UVA uploads may reuse storage. Copy every step on the replay stream.
        self.prefill_len.copy_(runner.req_states.prefill_len.gpu, non_blocking=True)
        self.num_blocks.copy_(runner.block_tables.num_blocks.gpu, non_blocking=True)
        self.graph.replay()


class LowLatencyDecodeRuntime:
    """Stage one decode batch and discard its draft state when sampling finishes."""

    model: Any = None
    replay: CapturedDecodeOutputs | None = None
    _input_replay: _InputReplay | None = None
    active_step: Any = None
    _stage_owner: CapturedDecodeOutputs | None = None
    draft_batch: Any = None

    def __init__(self, runner: Any, shape) -> None:
        self.shape = shape
        self.runner = runner
        owner = runner.model_state.model
        self.model = getattr(owner, "language_model", owner).model
        self.decoder = self.model._specialized_decoder
        from vllm_ascend.ascend_config import get_decode_backend

        from . import spec_decode as sampling

        self.sampling = sampling
        self.metadata_replay = get_decode_backend().make_metadata_replay()
        self.generation = 0
        self.clear_batch()
        self.index_cache: dict[int, Any] = {}
        self.controller = runner.speculator.decode_controller
        self.controller.bind_draft_cache(runner)

    def prepare_metadata_replay(self, build_fn, inputs, previous):
        if build_fn is not build_attn_metadata:
            return None
        key = self.metadata_replay.key_for(inputs)
        if key is None:
            return None
        if previous is not None and previous.key == key:
            return previous
        plan = self.metadata_replay.new_plan(key)
        inputs["decode_replay"] = plan
        return plan

    def clear_batch(self) -> None:
        self.prepared_batch = None
        self.prepared_attention = None
        self.engram_inputs = {}

    def attention_for(self, batch):
        return self.prepared_attention if self.prepared_batch is batch else None

    def invalidate(self) -> None:
        self.generation += 1
        self.index_cache.clear()
        if getattr(self, "controller", None) is not None:
            self.controller.reset_replay()
        self._input_replay = None
        self.replay = None
        self._stage_owner = None
        self.active_step = None
        self.draft_batch = None
        self.clear_batch()

    def _assemble(self, staged, batch, scheduler):
        runner = self.runner
        runner._update_seq_lens_cpu(scheduler, batch)
        runner.eplb.set_batch_phase(batch.has_prefill)
        buf = runner.input_buffers
        indices, logits = staged
        scheduled, drafts = batch.num_scheduled_tokens, batch.num_draft_tokens_np
        query = np.array([0, batch.num_tokens], dtype=np.int32)
        attn_state = build_attn_state(
            runner.vllm_config,
            buf.seq_lens_np,
            self.shape.max_reqs,
            scheduled,
            (scheduled - drafts).astype(np.int32, copy=False),
            kv_cache_config=runner.kv_cache_config,
        )
        buf.seq_lens_np[1:] = 0
        return runner._assemble_input_batch(
            batch_req_state=batch,
            scheduler_output=scheduler,
            num_reqs_padded=self.shape.max_reqs,
            idx_mapping=indices.idx_mapping,
            expanded_idx_mapping=indices.expanded_idx_mapping,
            expanded_local_pos=indices.expanded_local_pos,
            num_scheduled_tokens_upper_bound=scheduled,
            num_tokens_after_padding=batch.num_tokens,
            total_num_draft_tokens=int(drafts.sum()),
            num_draft_tokens_per_req=drafts,
            num_admitted_draft_tokens=None,
            query_start_loc=buf.query_start_loc[:2],
            query_start_loc_np=query,
            seq_lens=buf.seq_lens[:1],
            dcp_local_seq_lens=None,
            logits_indices=logits,
            cu_num_logits=indices.cu_num_logits,
            cu_num_logits_np=query.copy(),
            attn_state=attn_state,
            staged=True,
        )

    def prepare(self, batch: Any, desc: Any, scheduler: Any):
        """Stage one uniform decode before the standard runner schedules its host copies."""
        self.clear_batch()
        runner = self.runner
        if (resident := self.decoder.resident) is not None:
            restart = (
                batch.has_prefill
                or desc.cg_mode != CUDAGraphMode.FULL
                or batch.num_tokens != self.shape.target_rows
                or bool(scheduler.scheduled_new_reqs or scheduler.preempted_req_ids)
            )
            resident.prepare(batch.req_ids[0] if len(batch.req_ids) == 1 else None, restart)
        if (
            runner.adaptive_verification is not None
            or len(batch.req_ids) != self.shape.max_reqs
            or desc.num_reqs != self.shape.max_reqs
            or desc.cg_mode != CUDAGraphMode.FULL
            or not (
                batch.num_tokens
                == desc.num_tokens
                == desc.uniform_token_count
                == runner.decode_query_len
                == self.shape.target_rows
            )
            or batch.has_prefill
            or scheduler.has_structured_output_requests
            or runner.batch_sharder is not None
            or batch.num_computed_prefill_tokens_np[0] < batch.prefill_len_np[0]
            or batch.num_draft_tokens_np is None
            or batch.num_draft_tokens_np[0] != self.shape.num_spec
            or runner.model_state.num_new_sampled_tokens_per_step != 1
        ):
            return None
        slot = int(batch.idx_mapping_np[0])
        if not 0 <= slot < runner.max_num_reqs:
            return None

        key = self._input_key(slot)
        prepared = self._input_replay
        # Warm each slot once before graph capture. KV initialization invalidates all slots.
        if prepared is None or prepared.key != key:
            staged = self.sampling.prepare_indices(self.index_cache, slot, batch.idx_mapping_np, runner, self.shape)
            if staged is None:
                return None
            result = self._assemble(staged, batch, scheduler)
            self._input_replay = None
            if key is None:
                return result
            prepared = self._capture_inputs(key, slot, result)
            prepared.replay(runner)
            self._input_replay = prepared
            result.logits_indices = prepared.staged[1]
        else:
            try:
                prepared.replay(runner)
            except BaseException:
                self.invalidate()
                raise
            result = self._assemble(prepared.staged, batch, scheduler)
        self.prepared_batch = result
        self.prepared_attention = prepared.attention
        self.engram_inputs = prepared.engram
        return result

    def _input_key(self, slot: int) -> tuple[Any, ...] | None:
        runner = self.runner
        state, vllm_config = runner.model_state, runner.vllm_config
        engram = getattr(state, "_tp8_engram", None)
        # Intentionally defer capture until the slot has warmed `index_cache` on its
        # first eager decode step, pinning static device index buffers before recording.
        if (
            runner.max_num_reqs != self.shape.max_reqs
            or slot not in self.index_cache
            or runner.pcp_manager is not None
            or engram is None
            or state._cg_mode != CUDAGraphMode.FULL
            or state.kvpp_is_dummy_run
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.kv_transfer_config is not None
        ):
            return None
        return self.generation, slot, self.shape, runner.device

    def _capture_inputs(self, key, slot, inputs) -> _InputReplay:
        runner = self.runner
        prefill = torch.empty_like(runner.req_states.prefill_len.gpu)
        blocks = torch.empty_like(runner.block_tables.num_blocks.gpu)
        # BlockTables.gather_block_tables reads self.num_blocks.gpu. Bind a private
        # capture view while retaining the original table tensors and slot buffers.
        tables = copy(runner.block_tables)
        tables.num_blocks = _FixedBlocks(blocks)

        def capture_body():
            staged = self.sampling.prepare_indices(
                self.index_cache, slot, inputs.idx_mapping_np, runner, self.shape, prefill_len=prefill
            )
            if staged is None:
                raise RuntimeError("Previously staged target lost its input layout")
            gathered = tables.gather_block_tables(
                inputs.idx_mapping,
                num_reqs_padded=inputs.num_reqs_after_padding,
                num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
            )
            slots = tables.compute_slot_mappings(
                inputs.idx_mapping,
                inputs.query_start_loc,
                inputs.positions,
                num_tokens_padded=inputs.num_tokens_after_padding,
            )
            update_cos_sin(inputs.positions)
            return staged, (gathered, slots), runner.model_state.prepare_engram_inputs(inputs, runner.req_states)

        graph, (staged, attention, engram) = _capture_graph(capture_body)
        return _InputReplay(key, graph, staged, attention, engram, prefill, blocks)

    def _can_stage_step(self, batch: Any, slot: int, num_spec_tokens: int) -> bool:
        runner = self.runner
        return (
            0 <= slot < runner.req_states.draft_tokens.shape[0]
            and num_spec_tokens == runner.num_speculative_steps == self.shape.num_spec
            and runner.model_state.num_new_sampled_tokens_per_step == 1
            and is_uniform_dspark_decode_batch(batch, self.shape)
        )

    @contextmanager
    def sample_tokens_scope(self, state: Any, grammar_output: Any):
        batch = state.input_batch if state is not None else None
        slot = int(batch.idx_mapping_np[0]) if batch is not None and batch.num_reqs == self.shape.max_reqs else -1
        cached = self.index_cache.get(slot)
        if batch is None or cached is None or batch.idx_mapping is not cached.idx_mapping:
            yield
            return
        count = state.num_spec_tokens_to_schedule
        stage = grammar_output is None and self._can_stage_step(batch, slot, count)
        self._stage_owner = None
        self.active_step = self.sampling.ActiveDecodeStep(
            batch, slot, count, state.aux_hidden_states if stage else None
        )
        try:
            yield
        finally:
            self._stage_owner = None
            self.draft_batch = None
            self.active_step = None
            self.clear_batch()

    def try_sample(self, *args):
        with allow_standalone_collective():
            return self._sample(*args)

    def _sample(self, hidden_states: torch.Tensor, batch: Any, grammar_output: Any):
        record = self.replay
        self.replay = None
        if record is not None and record.tail is not None and hidden_states is not record.tensors[0]:
            raise RuntimeError("Deferred Resident Verify hidden_states buffer identity changed before sampling")
        tail = record.tail if record is not None and hidden_states is record.tensors[0] else None
        if record is not None and tail is not None and self.active_step is not None and grammar_output is None:
            result = self._try_greedy_graph(record, batch, self.active_step)
            if result is not None:
                self._stage_owner = record
                return result
        sampled = self.sampling.try_tp8_sample(
            self.controller,
            self.runner,
            hidden_states,
            batch,
            grammar_output,
            step=self.active_step,
            deferred=tail,
        )
        if sampled is None:
            self.sampling.resolve_deferred_tail(tail, hidden_states, self.model.norm)
            self.controller.restore_draft_rows(batch)
        elif tail is not None and self.active_step is not None:
            self._stage_owner = record
        return sampled

    def _greedy_graph_ready(self, batch: Any, step: Any) -> _InputReplay | None:
        prepared = self._input_replay
        if (
            prepared is None
            or self.attention_for(batch) is not prepared.attention
            or batch.logits_indices is not prepared.staged[1]
            or step.batch is not batch
            or step.aux_hidden_states is None
            or self.runner.max_num_reqs != self.shape.max_reqs
            or not is_uniform_dspark_decode_batch(batch, self.shape)
            or (batch.num_draft_tokens, step.slot) != (self.shape.num_spec, batch.idx_mapping_np[0])
            or (batch.logits_indices.shape, batch.logits_indices.dtype) != ((self.shape.target_rows,), torch.int64)
        ):
            return None
        sampler = self.sampling.eligible_sampler(self.controller, self.runner, batch, step.slot)
        if (
            sampler is None
            or sampler.req_states is not self.runner.req_states
            or sampler.sampling_states.temperature.np[step.slot] != 0
        ):
            return None
        return prepared

    def _try_greedy_graph(self, record: CapturedDecodeOutputs, batch: Any, step: Any):
        """Replay the fixed greedy collective only for the standard TP8 greedy policy."""
        prepared = self._greedy_graph_ready(batch, step)
        if prepared is None:
            return None
        runner = self.runner
        model = getattr(runner.model_state.model, "language_model", runner.model_state.model)
        ctx = self.sampling.tp8_window(record.tensors[0])
        if ctx is None or not self.sampling._lmhead_ok(model.logits_processor, model.lm_head):
            return None
        mix = self.sampling.project_tail(model, record.tail, greedy=True)
        if mix is None or mix[1] is None:
            return None
        shard, pairs, _ = mix
        inputs = (
            shard,
            batch.idx_mapping,
            batch.input_ids,
            batch.positions,
            batch.logits_indices,
            batch.expanded_local_pos,
            prepared.prefill_len,
            batch.seq_lens,
        )
        draft_tokens = runner.req_states.draft_tokens
        cu_num_logits = batch.cu_num_logits
        options = dict(ubmem_ctx=ctx, greedy=True, table=draft_tokens, cu=cu_num_logits, pairs=pairs)
        key = (self.generation, self.shape, step.slot)
        bindings = (ctx, *inputs, pairs, draft_tokens, cu_num_logits)
        plan = record.verify
        # Pin the actual operands. A changed storage binding must warm up again.
        if plan is not None and (plan.key != key or not _same_bindings(plan.bindings, bindings)):
            plan = None
            record.verify = None
        eager = plan is None
        if plan is None:
            out = self.sampling.ops.run_tp8_verify_and_sample(*inputs, **options)
            if out is None:
                return None
            record.verify = _GreedyVerifyPlan(key=key, graph=None, out=None, bindings=bindings)
        else:
            graph = plan.graph
            out = plan.out
            # Consume the live producer fence on the caller stream before graph replay.
            ctx.prepare_launch(pairs, aiv=_VERIFY_LAUNCH_AIV)
            if graph is None:
                record.verify = None
                graph, out = _capture_graph(lambda: self.sampling.ops.run_tp8_verify_and_sample(*inputs, **options))
                if out is None or not all(
                    isinstance(getattr(out, name, None), torch.Tensor)
                    for name in ("num_drafted", "num_verified", "sampled_token_ids", "num_sampled", "num_rejected")
                ):
                    raise RuntimeError("Invalid captured verification output")
            try:
                graph.replay()
            except BaseException:
                record.verify = None
                raise
            record.verify = _GreedyVerifyPlan(key=key, graph=graph, out=out, bindings=bindings)

        # AsyncOutput copies on another stream; clone replay outputs before it records the event.
        fields = (out.num_drafted, out.num_verified, out.sampled_token_ids, out.num_sampled, out.num_rejected)
        drafted, verified, sampled, num_sampled, num_rejected = fields if eager else tuple(t.clone() for t in fields)
        step.counts = (drafted, verified)
        return self.sampling.SamplerOutput(
            sampled_token_ids=sampled,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            logprobs_tensors=None,
            num_nans=None,
        )

    def try_get_drafted_and_verified(self, batch: Any):
        step = self.active_step
        if step is None or step.batch is not batch:
            return None
        if step.counts is not None:
            counts = step.counts
            step.counts = None
            return counts

        return ops.draft_counts(self.runner.req_states.draft_tokens, batch.idx_mapping, batch.cu_num_logits)

    def try_postprocess_sampled(self, sampled_tokens, num_sampled, num_rejected) -> bool:
        step = self.active_step
        if (
            step is None
            or step.aux_hidden_states is None
            or not self._can_stage_step(step.batch, step.slot, step.num_spec_tokens)
        ):
            return False

        if not self._stage_draft(step, sampled_tokens, num_sampled, num_rejected):
            return False
        from vllm_ascend.worker.v2.model_runner import early_num_computed_tokens_copy

        runner = self.runner
        with early_num_computed_tokens_copy(runner):
            runner.model_state.postprocess_state(
                step.batch.idx_mapping, num_sampled, runner.req_states.num_computed_tokens.gpu
            )
        self.draft_batch = step.batch
        return True

    def _stage_draft(self, step, sampled_tokens, num_sampled, num_rejected) -> bool:
        # A FULL capture pins persistent draft buffers; each replay supplies fresh outputs and UVA views.
        owner = self._stage_owner
        cached = (
            owner is not None
            and len(step.aux_hidden_states) == len(AUX_LAYERS)
            and all(a is b for a, b in zip(step.aux_hidden_states, owner.tensors[1:], strict=True))
        )
        stage = owner.draft_stage if cached else None
        if stage is None:
            stage = self.sampling._build_draft_stage(self.controller, self.runner, step.aux_hidden_states)
            if stage is None:
                return False
            if cached:
                owner.draft_stage = stage
        sampling = self.runner.sampler.sampling_states
        if cached:
            stage.bind_temperature(sampling.temperature.gpu)
        self.sampling.ops.stage_draft(
            step.batch.idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            sampling.seeds.gpu,
            step.batch.positions,
            stage=stage,
        )
        return True
