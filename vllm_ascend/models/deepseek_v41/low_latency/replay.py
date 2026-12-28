# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import Any

from vllm.config.compilation import CUDAGraphMode

from . import ops
from .shape import DecodeShape


def try_replay_prepared_attention(
    state: Any,
    previous: tuple[Any, ...] | None,
    input_batch: Any,
    cudagraph_mode: Any,
    block_tables: Any,
    slot_mappings: Any,
    attn_groups: Any,
    kv_cache_config: Any,
    for_capture: bool,
    ubatch_idx: int,
    model_specific_attn_metadata: Any,
) -> tuple[tuple[Any, ...] | None, dict[str, Any] | None]:
    """Replayed input graphs pin unpadded attention views; validate the first batch normally."""
    if not (
        cudagraph_mode == CUDAGraphMode.FULL
        and not (for_capture or ubatch_idx or state.is_runtime_idle_dp_run or input_batch.is_prefilling_np[0])
        and model_specific_attn_metadata is None
        and input_batch.dcp_local_seq_lens is None
        and (state.kvpp_runtime is None or state.kvpp_runtime.scheduler is None)
        and state.device_metadata is not None
    ):
        return None, None
    layout = (
        input_batch.attn_state,
        state.max_model_len,
        tuple(map(len, attn_groups)),
    )
    replay = state.decoder_replay_state
    if (
        previous == layout
        and state.block_tables is block_tables
        and state.slot_mappings is slot_mappings
        and state.kv_cache_config is kv_cache_config
        and (replay is None or replay.slots is not None)
        and (metadata := state.device_metadata.try_replay_prepared(state.attn_metadata)) is not None
    ):
        if replay is not None:
            replay.reset_batch()
        return layout, metadata
    return layout, None


class DecodeMetadataReplay:
    """Caches one worker's compatible single-request T=6 or T=8 metadata layout for device replay.

    Acts as a template matcher; ``new_plan(key)`` clones a per-key plan whose ``bind()``
    populates ``metadata`` on success (or leaves ``metadata is None`` on unsupported layouts).
    """

    def __init__(self, shape: DecodeShape, overlap: Callable, rope: Callable) -> None:
        self.overlap = overlap
        self.rope = rope
        self.shape = shape
        self.required = (
            ("full_graph_mode", True),
            ("num_reqs", shape.max_reqs),
            ("num_actual_reqs", shape.max_reqs),
            ("num_tokens", shape.target_rows),
            ("num_actual_tokens", shape.target_rows),
            ("num_input_tokens", shape.target_rows),
            ("max_query_len", shape.target_rows),
        )

    key: Any
    metadata: dict[str, Any] | None = None
    _args: tuple[Any, ...]
    _options: dict[str, Any]
    _FORBIDDEN = ("for_cudagraph_capture", "offload_dummy", "copy_sfa_restore_tails", "draft_layer_names")
    _ABSENT = (
        "pcp_context",
        "dcp_local_seq_lens",
        "model_specific_attn_metadata",
        "common_metadata_callback",
        "pre_step_metadata_callback",
        "req_ids_tensor",
        "token_to_req",
        "req_topk_buffer_slots",
        "req_topk_buffer_active",
        "req_topk_buffer_stable_prefixes",
        "copy_sfa_draft_index",
    )

    def new_plan(self, key: Any) -> DecodeMetadataReplay:
        plan = copy(self)
        plan.key = key
        plan.metadata = None
        return plan

    def key_for(self, inputs: dict[str, Any]) -> tuple[Any, ...] | None:
        if (
            inputs.get("causal", True) is not True
            or inputs.get("draft_index", 0) != 0
            or any(inputs.get(k) != v for k, v in self.required)
            or any(inputs.get(k) for k in self._FORBIDDEN)
            or any(inputs.get(k) is not None for k in self._ABSENT)
        ):
            return None

        positions = inputs.get("positions")
        query = inputs["query_start_loc_gpu"]
        seq = inputs["seq_lens"]
        if positions is None or not ops.attention.validate_opt41_replay_key_tensors(
            inputs.get("is_prefilling"), inputs["query_start_loc_cpu"], positions, query, seq
        ):
            return None
        rows = inputs.get("slot_mapping_rows")
        slots = rows if rows is not None else (inputs["slot_mappings"],)
        tensors = (positions, query, seq, *inputs["block_tables"], *slots)
        return (
            inputs.get("attn_state"),
            inputs["max_seq_len"],
            tuple(map(len, inputs["attn_groups"])),
            tuple((tensor.data_ptr(), tensor.dtype, tensor.shape, tensor.stride()) for tensor in tensors),
        )

    def bind(self, metadata, groups, shared, tables, jobs, positions, query, seq) -> None:
        if "batch" not in shared or not jobs or self.overlap(jobs):
            return
        window = None
        ring_candidates = []
        for gid, group in enumerate(groups):
            for entry in group:
                builder = entry.get_metadata_builder(0)
                if not hasattr(builder, "replay_descriptor"):
                    return
                info = builder.replay_descriptor()
                if info is None:
                    return
                kind, size, source_rope = info
                if kind == "swa":
                    views = shared.get(f"a5-causal-swa:w{size}")
                    if views is None or (window is not None and size != window[0]):
                        return
                    window = (size, views[0], views[1])
                if kind == "compressor_state" and entry.layer_names:
                    meta = metadata.get(entry.layer_names[0])
                    if meta is not None and meta.c2_ring_metadata is not None:
                        if source_rope is None:
                            return
                        ring_candidates.append(
                            (
                                tables[gid],
                                meta.block_table,
                                *source_rope,
                                meta.c2_ring_metadata,
                                meta.c2_complete_mask,
                                meta.c2_source_positions,
                                meta.c2_source_cos,
                                meta.c2_source_sin,
                            )
                        )
        rope_res = self.rope(self.shape.target_rows) if "rope" in shared else (None, None, None)
        if rope_res is None:
            return
        built = ops.attention.build_opt41_replay_plan(
            seq,
            shared["batch"]["seq_lens"],
            shared.get("lengths:c2"),
            window,
            ring_candidates,
            rope_res[1],
            rope_res[2],
            jobs,
            positions,
            query,
        )
        if built is not None:
            self._args = built[0]
            self._options = built[1]
            self.metadata = metadata

    def replay(self) -> dict[str, Any]:
        if self.metadata is None:
            raise RuntimeError("DecodeMetadataReplay.replay() called before bind() succeeded")
        ops.attention.run_opt41_attn_meta(*self._args, **self._options)
        return self.metadata
