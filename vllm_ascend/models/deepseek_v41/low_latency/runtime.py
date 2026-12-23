# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Worker-level TP8 specialized decode runtime, metadata replay, and ACLGraph policy."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.utils import lmhead_tp_enable, vllm_version_is

from . import ActiveDecodeStep, CachedDecodeIndices, is_single_dspark_decode_batch, is_specialized_decode_enabled
from .attention import collect_rope_pairs


class DecodeMetadataReplay:
    """Caches one worker's compatible single-request T=6 metadata layout for device replay."""

    _REQUIRED = (("full_graph_mode", True), ("num_reqs", 1), ("num_actual_reqs", 1), ("num_tokens", 6), ("num_actual_tokens", 6), ("num_input_tokens", 6), ("max_query_len", 6))
    _FORBIDDEN = ("for_cudagraph_capture", "offload_dummy", "copy_sfa_restore_tails", "draft_layer_names", "pcp_context", "dcp_local_seq_lens", "model_specific_attn_metadata", "common_metadata_callback", "pre_step_metadata_callback", "req_ids_tensor", "token_to_req", "req_topk_buffer_slots", "req_topk_buffer_active", "req_topk_buffer_stable_prefixes", "copy_sfa_draft_index")

    def __init__(self, key: Any) -> None:
        self.key, self.metadata, self._args, self._options = key, None, (), {}

    @classmethod
    def key_for(cls, inputs: dict[str, Any]):
        if inputs.get("causal", True) is not True or inputs.get("draft_index", 0) != 0 or any(inputs.get(k) != v for k, v in cls._REQUIRED) or any(inputs.get(k) for k in cls._FORBIDDEN):
            return None
        from dsv41_kernels.attention import validate_opt41_replay_key_tensors

        pos, query, seq = inputs.get("positions"), inputs["query_start_loc_gpu"], inputs["seq_lens"]
        if not validate_opt41_replay_key_tensors(inputs.get("is_prefilling"), inputs["query_start_loc_cpu"], pos, query, seq):
            return None
        rows = inputs.get("slot_mapping_rows")
        slots = rows if rows is not None else (inputs["slot_mappings"],)
        tensors = (pos, query, seq, *inputs["block_tables"], *slots)
        return (id(inputs["kv_cache_config"]), inputs.get("attn_state"), inputs["max_seq_len"], tuple(tuple(id(g) for g in group) for group in inputs["attn_groups"]), tuple((t.data_ptr(), t.dtype, t.shape, t.stride()) for t in tensors))

    def bind(self, metadata, groups, shared, tables, jobs, positions, query, seq) -> None:
        from dsv41_kernels.attention import build_opt41_replay_plan

        from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
        from vllm_ascend.ops.triton.packed_cache_slot_mapping import _outputs_may_overlap

        if "batch" not in shared or not jobs or _outputs_may_overlap(jobs):
            return
        window, ring_candidates = None, []
        for gid, group in enumerate(groups):
            for entry in group:
                b = entry.get_metadata_builder(0)
                if not isinstance(b, AscendDSAV41MetadataBuilder) or not b._uses_a5_packed_cache:
                    return
                if b._cache_kind == "swa":
                    views = shared.get(f"a5-causal-swa:w{b._window_size}")
                    if views is None or (window is not None and b._window_size != window[0]):
                        return
                    window = (b._window_size, views[0], views[1])
                if b._cache_kind == "compressor_state" and entry.layer_names:
                    meta = metadata.get(entry.layer_names[0])
                    if meta is not None and meta.c2_ring_metadata is not None:
                        if b._c2_full_source_rope is None:
                            return
                        ring_candidates.append((tables[gid], meta.block_table, *b._c2_full_source_rope, meta.c2_ring_metadata, meta.c2_complete_mask, meta.c2_source_positions, meta.c2_source_cos, meta.c2_source_sin))
        rope_res = collect_rope_pairs(6) if "rope" in shared else (None, None, None)
        if rope_res is None:
            return
        built = build_opt41_replay_plan(seq, shared["batch"]["seq_lens"], shared.get("lengths:c2"), window, ring_candidates, rope_res[1], rope_res[2], jobs, positions, query)
        if built is not None:
            self._args, self._options, self.metadata = built[0], built[1], metadata

    def replay(self) -> dict[str, Any]:
        from dsv41_kernels.attention import run_opt41_attn_meta

        assert self.metadata is not None
        run_opt41_attn_meta(*self._args, **self._options)
        return self.metadata


class MetadataReplayCache:
    """Policy object plugged into ``TargetDeviceMetadata`` to serve device metadata replays."""

    def __init__(self) -> None:
        self._plan: DecodeMetadataReplay | None = None

    def reset(self) -> None:
        self._plan = None

    def try_replay_or_prepare(self, build_fn: Any, kwargs: dict[str, Any]):
        if not is_specialized_decode_enabled():
            self._plan = None
            return None, None
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

        key = DecodeMetadataReplay.key_for(kwargs) if build_fn is build_attn_metadata else None
        if key is None:
            self._plan = None
            return None, None
        if self._plan is not None and self._plan.key == key:
            try:
                return self._plan.replay(), None
            except BaseException:
                self._plan = None
                raise
        self._plan = None
        plan = DecodeMetadataReplay(key)
        kwargs["decode_replay"] = plan
        return None, plan

    def commit(self, plan: DecodeMetadataReplay | None) -> None:
        if plan is not None and plan.metadata is not None:
            self._plan = plan


class LowLatencyGraphPolicy:
    """Encapsulates TP8 short-graph capture/dispatch, output pinning, and compile bypass."""

    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self._pinned_outputs: dict[int, tuple[torch.Tensor, ...]] = {}
        self._short_graphs: dict[Any, Any] = {}
        self.capturing_short = False

    def is_eligible_for_target_capture(self, *, use_aux_hidden_state_outputs: bool, pcp_manager: Any) -> bool:
        return use_aux_hidden_state_outputs and is_specialized_decode_enabled() and pcp_manager is None and self.manager.ubatch_runner is None and vllm_version_is("0.35.0")

    def select_graph_for_replay(self, desc: Any, primary: Any):
        short = self._short_graphs.get(desc)
        upper = getattr(self.manager.model_runner.model_state, "dsv41_short_replay_upper_bound", None) if short is not None else None
        return (short, True) if (type(upper) is int and 6 <= upper <= 512) else (primary, False)

    def retain_capture_outputs(self, graph: Any, output: Any) -> Any:
        if graph is None or graph.tasks or id(graph) in self._pinned_outputs:
            return output
        from dsv41_kernels.spec_decode import validate_decode_graph_outputs

        validated = validate_decode_graph_outputs(output, self.manager.hidden_states, self.manager.aux_hidden_states)
        if validated is None:
            return output
        self._pinned_outputs[id(graph)] = validated[0]
        return validated[1][0][:6], [x[:6] for x in validated[1][1:]]

    def resolve_replay_outputs(self, graph: Any, result: Any) -> Any:
        out = self._pinned_outputs.get(id(graph))
        return (out[0][:6], [x[:6] for x in out[1:]]) if (out is not None and len(out) == 4) else result

    def should_capture_short_graph(self) -> Any | None:
        m = self.manager
        if not is_specialized_decode_enabled() or getattr(m.vllm_config.model_config.hf_text_config, "candidate_source_layer_id", None) != 20 or getattr(m, "_capture_mem_samples", None) is not None:
            return None
        eligible = [d for d in m.graphs if d.cg_mode == CUDAGraphMode.FULL and d.num_tokens == 6 and d.num_reqs == d.num_ubatches == 1 and not d.num_active_loras]
        return eligible[0] if len(eligible) == 1 else None

    def register_short_graph(self, desc: Any, graph: Any) -> None:
        self._short_graphs[desc] = graph

    @staticmethod
    def should_skip_compiled(*, has_target_policy: bool, is_draft_model: bool, is_draft_prefill: bool, num_tokens: int) -> bool:
        return (has_target_policy and num_tokens == 6) or (is_draft_model and not is_draft_prefill and num_tokens == 5 and is_specialized_decode_enabled())


class _DirectDraftRowProxy:
    def __init__(self, rows: torch.Tensor, mapping: torch.Tensor, slot: int) -> None:
        self.rows, self.mapping, self.slot, self.direct = rows, mapping, slot, None

    def __setitem__(self, index: Any, tokens: torch.Tensor) -> None:
        if index is self.mapping and tokens.shape == (1, 5) and tokens.dtype == self.rows.dtype:
            self.rows[self.slot : self.slot + 1].copy_(tokens)
            self.direct = tokens
        else:
            self.direct = None
            self.rows[index] = tokens

    def __getitem__(self, index: Any) -> torch.Tensor:
        return self.direct if (index is self.mapping and self.direct is not None) else self.rows[index]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.rows, name)


class LowLatencyDecodeRuntime:
    """Single per-worker coordinator owned by ``NPUModelRunner``."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.index_cache: dict[int, CachedDecodeIndices] = {}
        self._batch_slots: dict[int, int] = {}
        self.active_step: ActiveDecodeStep | None = None
        self._original_draft_tokens: torch.Tensor | None = None

    @classmethod
    def maybe_create(cls, runner: Any) -> LowLatencyDecodeRuntime | None:
        if not is_specialized_decode_enabled() or lmhead_tp_enable():
            return None
        rt = cls(runner)
        ctrl = getattr(getattr(runner, "speculator", None), "_low_latency_spec", None)
        if ctrl is not None:
            ctrl.bind_draft_cache(runner)
        return rt

    def try_write_padding_mask(self, mask: torch.Tensor, num_tokens: int) -> bool:
        if num_tokens not in (5, 6) or torch.compiler.is_compiling():
            return False
        from dsv41_kernels.spec_decode import write_padding

        return bool(write_padding(mask, num_tokens))

    def resolve_decode_slot(self, req_ids, num_tokens: int, num_tokens_after_padding: int, graph_num_reqs: int, batch_desc: Any, batch_req_state: Any, scheduler_output: Any) -> int | None:
        r, idx_np = self.runner, batch_req_state.idx_mapping_np
        if (
            len(req_ids) == 1 and num_tokens == num_tokens_after_padding == r.decode_query_len == 6 and graph_num_reqs == 1
            and batch_desc.uniform_token_count == 6 and batch_desc.cg_mode == CUDAGraphMode.FULL
            and not batch_req_state.has_prefill and not scheduler_output.has_structured_output_requests and r.batch_sharder is None
            and batch_req_state.num_computed_prefill_tokens_np[0] >= batch_req_state.prefill_len_np[0]
            and batch_req_state.num_draft_tokens_np is not None and batch_req_state.num_draft_tokens_np[0] == 5
            and r.model_state.num_new_sampled_tokens_per_step == 1 and 0 <= idx_np[0] < r.max_num_reqs
        ):
            return int(idx_np[0])
        return None

    def get_cached_indices(self, slot: int | None) -> CachedDecodeIndices | None:
        return self.index_cache.get(slot) if slot is not None else None

    def cache_indices(self, slot: int | None, idx_mapping, cu_num_logits, expanded_idx_mapping, expanded_local_pos, query_start_loc) -> None:
        if slot is not None:
            self.index_cache[slot] = CachedDecodeIndices(idx_mapping, cu_num_logits, expanded_idx_mapping, expanded_local_pos, query_start_loc.clone())

    def try_stage_target_inputs(self, slot: int | None, num_reqs_padded: int, idx_mapping: torch.Tensor):
        if slot is None or num_reqs_padded != 1:
            return None
        from .spec_decode import try_stage_target

        return try_stage_target(self.runner.input_buffers, self.runner.req_states, idx_mapping)

    def mark_staged_batch(self, batch: Any, slot: int) -> None:
        self._batch_slots.clear()
        self._batch_slots[id(batch)] = slot

    def _can_stage_step(self, batch: Any, slot: int, num_spec_tokens: int) -> bool:
        r = self.runner
        return 0 <= slot < r.req_states.draft_tokens.shape[0] and num_spec_tokens == r.num_speculative_steps == 5 and r.speculator is not None and r.model_state.num_new_sampled_tokens_per_step == 1 and is_single_dspark_decode_batch(batch)

    @contextmanager
    def sample_tokens_scope(self, state: Any, grammar_output: Any):
        batch = state.input_batch if state is not None else None
        slot = self._batch_slots.get(id(batch)) if batch is not None else None
        if slot is None:
            yield
            return
        can_stage = grammar_output is None and self._can_stage_step(batch, slot, state.num_spec_tokens_to_schedule)
        self.active_step = ActiveDecodeStep(batch, slot, state.num_spec_tokens_to_schedule, state.aux_hidden_states if can_stage else None)
        self._original_draft_tokens = None
        spec_ctrl = getattr(getattr(self.runner, "speculator", None), "_low_latency_spec", None)
        try:
            yield
        finally:
            if self._original_draft_tokens is not None:
                self.runner.req_states.draft_tokens, self._original_draft_tokens = self._original_draft_tokens, None
            if spec_ctrl is not None:
                spec_ctrl._skip_graph_replay = False
            self.active_step = None
            self._batch_slots.pop(id(batch), None)

    def activate_direct_draft_rows(self) -> None:
        step = self.active_step
        if step is not None and step.aux_hidden_states is not None and self._original_draft_tokens is None and isinstance(self.runner.req_states.draft_tokens, torch.Tensor):
            self._original_draft_tokens = self.runner.req_states.draft_tokens
            self.runner.req_states.draft_tokens = _DirectDraftRowProxy(self._original_draft_tokens, step.batch.idx_mapping, step.slot)

    def try_sample(self, hidden_states: torch.Tensor, batch: Any, grammar_output: Any):
        from .spec_decode import try_tp8_sample

        sampled = try_tp8_sample(self.runner, hidden_states, batch, grammar_output, step=self.active_step)
        if sampled is None:
            model = getattr(self.runner.model_state.model, "language_model", self.runner.model_state.model)
            deferred = getattr(getattr(model, "model", None), "_deferred_tail_lmhead_by_ptr", {}).get(hidden_states.data_ptr())
            if deferred is not None:
                from dsv41_kernels.spec_decode import collapse_with_aux
                from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

                dx, dres, dpost, dcomb, dpre, daux_in, daux_out = deferred
                res = collapse_with_aux(dx, dres, dpost, dcomb, dpre, daux_in, vector_cores=get_vectorcore_num())
                if res is not None:
                    for dst, src in zip(daux_out, res[1], strict=True):
                        dst.copy_(src)
                    hidden_states.copy_(model.model.norm(res[0]))
            spec_ctrl = getattr(getattr(self.runner, "speculator", None), "_low_latency_spec", None)
            if spec_ctrl is not None:
                spec_ctrl.restore_draft_rows(batch)
        return sampled

    def try_get_drafted_and_verified(self, batch: Any):
        step = self.active_step
        if step is None or step.batch is not batch:
            return None
        if step.counts is not None:
            counts, step.counts = step.counts, None
            return counts
        from dsv41_kernels.spec_decode import draft_counts

        return draft_counts(self.runner.req_states.draft_tokens, batch.idx_mapping, batch.cu_num_logits)

    def try_postprocess_sampled(self, sampled_tokens, num_sampled, num_rejected) -> bool:
        step = self.active_step
        if step is None or step.aux_hidden_states is None or not self._can_stage_step(step.batch, step.slot, step.num_spec_tokens):
            return False
        from vllm_ascend.worker.v2.model_runner import early_num_computed_tokens_copy

        from .spec_decode import try_stage_draft

        if step.stage_done:
            if step.staged_buffers != (sampled_tokens, num_sampled, num_rejected):
                raise RuntimeError("DSpark postprocess received a different verification result")
        elif not try_stage_draft(self.runner, step.batch, step.aux_hidden_states, sampled_tokens, num_sampled, num_rejected):
            return False
        with early_num_computed_tokens_copy(self.runner):
            self.runner.model_state.postprocess_state(step.batch.idx_mapping, num_sampled, self.runner.req_states.num_computed_tokens.gpu)
        spec_ctrl = getattr(getattr(self.runner, "speculator", None), "_low_latency_spec", None)
        if spec_ctrl is not None:
            spec_ctrl._skip_graph_replay = True
        return True
