# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 device-side Engram runtime strategy for L1/L14 specialized decode."""

from __future__ import annotations

from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.distributed import ubmem_comm

from . import TargetEmbedBootSlot, is_specialized_decode_enabled


def _tp8_engram_tables(model: Any) -> tuple[Any, ...] | None:
    from ..engram.embedding import AscendParallelEngramEmbedding, get_engram_dp_group

    if (
        model is None
        or getattr(model, "has_engram", False) is not True
        or model.use_sequence_parallel
        or model._engram_edp_buffer is not None
        or model._engram_use_packed_wkv
        or getattr(model, "_engram_remote_reader", None) is not None
        or tuple(model.local_engram_layer_ids) != (1, 14)
        or (not model.engram_dp_shared_memory and get_engram_dp_group() is not None)
    ):
        return None
    tables = tuple(model.layers[i].engram.embed_tokens for i in (1, 14))
    for t in tables:
        if type(t) is not AscendParallelEngramEmbedding or (t.tp_size, t.dp_size, t.n_hash_cols, t.part_n_hash_cols, t.dim) != (8, 1, 24, 3, 256) or t.head_start != tables[0].head_start or t._offload_pool is not None or t._codes_uva is not None:
            return None
    return tables


def _pair_storage(tables: tuple[Any, ...], device: torch.device):
    from dsv41_kernels.engram import validate_engram_pair_storage

    return validate_engram_pair_storage(tuple((t.weight, t.weight_scale_inv, t.vocab_end_idx - t.vocab_start_idx) for t in tables), device)


def _engram_wkv_weights(engram: Any, rows: torch.Tensor):
    from dsv41_kernels.engram import validate_engram_wkv_weights

    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    if not getattr(engram, "_tp8_wkv", False) or hasattr(engram, "hbm_gate_weight"):
        return None
    init_device_properties_triton()
    return validate_engram_wkv_weights(rows, engram.wkv.weight, engram.wkv.weight_scale)


def try_fused_engram_layer_forward(engram: Any, hidden_states: torch.Tensor, rows: torch.Tensor, token_mask: torch.Tensor, rotation: torch.Tensor | None) -> torch.Tensor | None:
    if rotation is not None or hidden_states.shape != (6, 4, 5120) or hidden_states.dtype != torch.bfloat16 or not ubmem_comm.is_decode_or_capture():
        return None
    weights = _engram_wkv_weights(engram, rows)
    ctx = getattr(get_tp_group().device_communicator, "ubmem_ctx", None)
    if weights is None or ctx is None or ctx.config.enable_engram_ag_2d is not True:
        return None
    from dsv41_kernels.engram import run_engram_layer_fused

    return run_engram_layer_fused(rows, hidden_states, *weights, engram.q_weight, engram.k_weight, token_mask, ctx, eps=engram.eps, packed=False)


class TP8DeviceEngramRuntime:
    """Strategy object owned by ``EngramModelState`` for TP8 6-row FULL-graph Engram."""

    def __init__(self, max_num_reqs: int, device: torch.device, *, graph_inputs: dict[str, torch.Tensor] | None):
        self.max_num_reqs = max_num_reqs
        self.device = device
        self.graph_inputs = graph_inputs
        self.projection_stream: torch.npu.Stream | None = None
        self.embed_slot: TargetEmbedBootSlot | None = None

    @classmethod
    def maybe_create(cls, vllm_config: Any, model: Any, max_num_reqs: int, device: torch.device, *, check_device: torch.device | None = None) -> TP8DeviceEngramRuntime | None:
        del vllm_config
        if not is_specialized_decode_enabled():
            return None
        from ..engram.hash_state import AscendNgramHashState

        graph_inputs = None
        inner = getattr(getattr(model, "language_model", model), "model", None)
        if not getattr(model, "supports_engram_graph_producer", False) and 1 <= max_num_reqs <= 16 and model.token_lookback_depth == 3 and inner is not None:
            tables = _tp8_engram_tables(inner)
            if tables is not None and _pair_storage(tables, check_device or device) is not None and type(inner.engram_hash) is AscendNgramHashState and not inner.engram_hash.use_slot_cache:
                graph_inputs = {
                    "engram_query_start_loc": torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device),
                    "engram_valid_token_count": torch.zeros(1, dtype=torch.int32, device=device),
                }
        return cls(max_num_reqs, device, graph_inputs=graph_inputs)

    def graph_inputs_for(self, padded_tokens: int, fallback: dict[str, torch.Tensor] | None):
        return self.graph_inputs if (self.graph_inputs is not None and padded_tokens == 6) else fallback

    def finish_execution(self, *, failed: bool) -> None:
        if failed and self.projection_stream is not None:
            torch.npu.current_stream().wait_stream(self.projection_stream)

    def pad_replayed_slots(self, slots, groups, batch, start, window: int) -> None:
        from dsv41_kernels.engram import run_engram_state_update

        run_engram_state_update(slots, groups, batch.query_start_loc, batch.positions, start, num_reqs=batch.num_reqs, replay_window=window, pad_slot_id=PAD_SLOT_ID)

    def gather_lookback(self, window, batch, req_states, graph_inputs: dict[str, torch.Tensor] | None) -> None:
        from dsv41_kernels.engram import gather_lookback

        gather_lookback(
            window, batch.idx_mapping, req_states.num_computed_tokens.gpu, req_states.all_token_ids.gpu, num_reqs=batch.num_reqs,
            query=batch.query_start_loc if graph_inputs is not None else None,
            graph_query=graph_inputs["engram_query_start_loc"] if graph_inputs is not None else None,
            valid_count=graph_inputs["engram_valid_token_count"] if graph_inputs is not None else None,
            num_tokens=batch.num_tokens,
        )

    def prepare_before_forward(self, model: Any, cg_mode: CUDAGraphMode | None, args: tuple, kwargs: dict) -> None:
        graph = self.graph_inputs
        if graph is None or kwargs.get("engram_query_start_loc") is not graph["engram_query_start_loc"]:
            return
        inner = getattr(model, "language_model", model).model
        if cg_mode != CUDAGraphMode.FULL:
            kwargs.pop("engram_query_start_loc")
            kwargs.pop("engram_valid_token_count")
            kwargs.update(model.prepare_engram_graph_inputs(6))
            # Eager graph warmup must exercise the same projection/gate without mutating static buffers.
            buffers = kwargs["engram_lookups"]
            if all(isinstance(buffers.get(i), torch.Tensor) for i in (1, 14)):
                lookups = {i: rows[:6] for i, rows in buffers.items()}
                kwargs.update(engram_lookups=lookups, engram_pending=self._project_pair(inner, lookups))
            return
        lookups, mask = self._lookup_pair(
            inner,
            args[0] if args else kwargs.get("input_ids"),
            args[1] if len(args) > 1 else kwargs.get("positions"),
            kwargs.pop("engram_query_start_loc"),
            kwargs.pop("engram_valid_token_count", None),
            kwargs.get("lookback_token_ids"),
        )
        kwargs.update(engram_lookups=lookups, engram_mask=mask, engram_pending=self._project_pair(inner, lookups))

    @staticmethod
    def _lookup_pair(model: Any, ids, positions, query, valid, history):
        from dsv41_kernels.engram import lookup_pair, run_engram_hash, run_engram_hash_and_lookup, validate_six_token_hash_tensors

        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

        tables, state = _tp8_engram_tables(model), model.engram_hash
        if tables is None or ids is None or not state.ensure_cache():
            raise RuntimeError("TP8 Engram lookup became ineligible during FULL capture.")
        image = model.config.image_token_id
        image_pad = getattr(model.config, "image_pad_token_id", image + 1)
        mask = ids.new_empty((6,), dtype=torch.bool)
        storage = _pair_storage(tables, ids.device)
        if storage is None or not validate_six_token_hash_tensors(ids, positions, query, history, valid, mask, state.token_map, state.multipliers, state.primes, state.offsets):
            raise RuntimeError("TP8 Engram lookup became ineligible during FULL capture.")
        init_device_properties_triton()
        first, second = tables
        shard = dict(start0=first.vocab_start_idx, start1=second.vocab_start_idx, head=first.head_start)
        if query.numel() == 5 and torch.npu.is_current_stream_capturing():
            ctx = getattr(get_tp_group().device_communicator, "ubmem_ctx", None)
            pair = run_engram_hash_and_lookup(ids, positions, query, valid, history, state.token_map, state.multipliers, state.primes, state.offsets, mask, *storage, **shard, pad_id=state.pad_id, image_id=image, image_pad_id=image_pad, ubmem_ctx=ctx)
            if ctx is not None:
                return {1: pair[0].view(6, 6144), 14: pair[1].view(6, 6144)}, mask
            local = torch.cat(pair)
        else:
            hashes = run_engram_hash(ids, positions, query, valid, history, state.token_map, state.multipliers, state.primes, state.offsets, mask, pad_id=state.pad_id, image_id=image, image_pad_id=image_pad, blocked_mask=None)
            local = lookup_pair(hashes, *storage, **shard)
        rows = tensor_model_parallel_all_gather(local, dim=1).view(12, 6144)
        return {1: rows[:6], 14: rows[6:]}, mask

    def _project_pair(self, model: Any, lookups: dict[int, torch.Tensor]) -> dict[int, torch.npu.Event] | None:
        if model.engram_rotated or model.start_layer != 0 or model.end_layer <= 14:
            return None
        weights = {i: _engram_wkv_weights(model.layers[i].engram, lookups[i]) for i in (1, 14)}
        if any(v is None for v in weights.values()):
            return None
        from dsv41_kernels.engram import project_wkv, quantize_rows

        main = torch.npu.current_stream()
        if self.projection_stream is None:
            self.projection_stream = torch.npu.Stream(device=lookups[1].device)
        stream = self.projection_stream
        stream.wait_stream(main)
        events, projected = {}, {}
        try:
            with torch.npu.stream(stream):
                for idx, (w, sf) in weights.items():
                    rows = lookups[idx]
                    rows.record_stream(stream)
                    q, s = quantize_rows(rows)
                    shard = project_wkv(q, s, w, sf, packed=False)
                    shard.record_stream(main)
                    projected[idx] = shard
                    events[idx] = torch.npu.Event()
                    events[idx].record(stream)
        except Exception:
            main.wait_stream(stream)
            raise
        lookups.update(projected)
        return events

    def on_dummy_inputs_embeds(self, state: Any, supplied: torch.Tensor, num_tokens: int, input_ids) -> None:
        slot = self.embed_slot
        if slot is not None and slot.active:
            slot.use_table_flag.zero_()
            slot.active = False
        if num_tokens == 6 and slot is not None:
            slot.captured_input_ids_ptr = None
        if num_tokens == 6 and input_ids is None and state.supports_mm_inputs and state.prompt_embeds_state is None and not state.encoder_runner.is_realtime and state.max_num_reqs > 1 and not state.vllm_config.cache_config.enable_prefix_caching:
            inner = getattr(getattr(state.model, "language_model", state.model), "model", None)
            if inner is not None and getattr(inner, "tp8_target_embedding", False) and slot is None:
                self.embed_slot = inner._tp8_embed_slot = TargetEmbedBootSlot(supplied.new_zeros((1,), dtype=torch.int32), supplied.data_ptr())

    def try_prepare_inputs_embeds(self, state: Any, scheduled_encoder_inputs, input_batch) -> torch.Tensor | None:
        slot = self.embed_slot
        if slot is None:
            return None
        use_table = bool(
            state._cg_mode == CUDAGraphMode.FULL and not input_batch.is_dummy and not input_batch.has_prefill
            and not scheduled_encoder_inputs and not state.vllm_config.cache_config.enable_prefix_caching
            and (input_batch.num_reqs, input_batch.num_tokens, input_batch.num_draft_tokens) == (1, 6, 5)
            and input_batch.num_computed_tokens_np[0] >= input_batch.prefill_len_np[0]
            and slot.captured_input_ids_ptr == input_batch.input_ids.data_ptr()
            and slot.dummy_embeds_ptr == state.encoder_runner.inputs_embeds.data_ptr()
        )
        if use_table != slot.active:
            slot.use_table_flag.fill_(int(use_table))
            slot.active = use_table
        if not use_table:
            return None
        publish = getattr(state.model, "set_embedding_num_tokens_padded", None)
        if publish is not None:
            publish(6)
        return state.encoder_runner.inputs_embeds[:6]
