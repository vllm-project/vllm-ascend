# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 device-side Engram runtime strategy for L1/L14 specialized decode."""

from __future__ import annotations

from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode

from ..engram.embedding import AscendParallelEngramEmbedding, get_engram_dp_group
from ..engram.hash_state import AscendNgramHashState
from . import ops
from .shape import (
    ENGRAM_HASH_COLS,
    ENGRAM_HEAD_DIM,
    ENGRAM_LAYERS,
    ENGRAM_LOCAL_HASH_COLS,
    ENGRAM_SHARD,
    TP_SIZE,
)

_ENGRAM_LOOKBACK_DEPTH = 3


def _tp8_engram_tables(model: Any) -> tuple[Any, ...] | None:
    if (
        model is None
        or model.has_engram is not True
        or model.use_sequence_parallel
        or model._engram_edp_buffer is not None
        or model._engram_use_packed_wkv
        or model._engram_remote_reader is not None
        or tuple(model.local_engram_layer_ids) != ENGRAM_LAYERS
        or (not model.engram_dp_shared_memory and get_engram_dp_group() is not None)
    ):
        return None
    tables = tuple(model.layers[idx].engram.embed_tokens for idx in ENGRAM_LAYERS)
    expected_shape = (TP_SIZE, 1, ENGRAM_HASH_COLS, ENGRAM_LOCAL_HASH_COLS, ENGRAM_HEAD_DIM)
    for table in tables:
        if (
            type(table) is not AscendParallelEngramEmbedding
            or (table.tp_size, table.dp_size, table.n_hash_cols, table.part_n_hash_cols, table.dim) != expected_shape
            or table.head_start != tables[0].head_start
            or table._offload_pool is not None
            or table._codes_uva is not None
        ):
            return None
    return tables


def pair_storage(tables: tuple[Any, ...], device: torch.device):
    return ops.validate_engram_pair_storage(
        tuple((table.weight, table.weight_scale_inv, table.vocab_end_idx - table.vocab_start_idx) for table in tables),
        device,
    )


class TP8DeviceEngramRuntime:
    """Prepare sharded Engram inputs for the resident target."""

    @classmethod
    def maybe_create(cls, model: Any, shape: Any, max_num_reqs: int, device: torch.device):
        inner = getattr(model, "language_model", model).model
        if (
            getattr(model, "supports_engram_graph_producer", False)
            or max_num_reqs != shape.max_reqs
            or model.token_lookback_depth != _ENGRAM_LOOKBACK_DEPTH
            or inner is None
        ):
            return None
        tables = _tp8_engram_tables(inner)
        if (
            tables is None
            or pair_storage(tables, device) is None
            or type(inner.engram_hash) is not AscendNgramHashState
            or inner.engram_hash.use_slot_cache
        ):
            return None
        return cls(shape, tables, max_num_reqs, device)

    def __init__(self, shape: Any, tables: tuple[Any, ...], max_num_reqs: int, device: torch.device) -> None:
        self.shape = shape
        self.tables = tables
        self.graph_inputs = {
            "engram_query_start_loc": torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device),
            "engram_valid_token_count": torch.zeros(1, dtype=torch.int32, device=device),
        }

    def prepare(self, window, tokens: int, batch=None, states=None, *, dummy: bool):
        graph = self.graph_inputs
        if tokens != self.shape.target_rows:
            return None
        if dummy:
            window.fill_(-1)
            for buffer in graph.values():
                buffer.zero_()
        else:
            ops.gather_lookback(
                window,
                batch.idx_mapping,
                states.num_computed_tokens.gpu,
                states.all_token_ids.gpu,
                num_reqs=batch.num_reqs,
                num_tokens=batch.num_tokens,
                query=batch.query_start_loc,
                graph_query=graph["engram_query_start_loc"],
                valid_count=graph["engram_valid_token_count"],
            )
        return dict(graph, lookback_token_ids=window)

    def before_forward(self, model: Any, cg_mode: Any | None, args: tuple, kwargs: dict) -> None:
        graph = self.graph_inputs
        if kwargs.get("engram_query_start_loc") is not graph["engram_query_start_loc"]:
            return
        inner = getattr(model, "language_model", model).model
        if cg_mode != CUDAGraphMode.FULL:
            kwargs.pop("engram_query_start_loc")
            kwargs.pop("engram_valid_token_count")
            kwargs.update(model.prepare_engram_graph_inputs(self.shape.target_rows))
            return
        lookups, mask = self._lookup_pair(
            inner,
            args[0] if args else kwargs.get("input_ids"),
            args[1] if len(args) > 1 else kwargs.get("positions"),
            kwargs.pop("engram_query_start_loc"),
            kwargs.pop("engram_valid_token_count", None),
            kwargs.get("lookback_token_ids"),
        )
        kwargs.update(engram_lookups=lookups, engram_mask=mask)

    def _lookup_pair(self, model: Any, ids, positions, query, valid, history):
        tables, state = self.tables, model.engram_hash
        if tables is None or ids is None or state is None or not state.ensure_cache():
            raise RuntimeError("TP8 Engram tables or hash cache are not initialized for FULL capture.")
        image = model.config.image_token_id
        image_pad = getattr(model.config, "image_pad_token_id", image + 1)
        target_rows = self.shape.target_rows
        mask = ids.new_empty((target_rows,), dtype=torch.bool)
        storage = pair_storage(tables, ids.device)
        # Note: kernel ABI retains the historical `six_token` name but validates both M=6 and M=8 rows.
        if storage is None or not ops.validate_six_token_hash_tensors(
            ids, positions, query, history, valid, mask, state.token_map, state.multipliers, state.primes, state.offsets
        ):
            raise RuntimeError("TP8 Engram tensor layout or storage validation failed during FULL capture.")

        first, second = tables
        # Resident Verify gathers quantized heads directly from the rank-local shards.
        hashes = ops.run_engram_hash(
            ids,
            positions,
            query,
            valid,
            history,
            state.token_map,
            state.multipliers,
            state.primes,
            state.offsets,
            mask,
            pad_id=state.pad_id,
            image_id=image,
            image_pad_id=image_pad,
            blocked_mask=False,
        )
        local = ops.lookup_pair(
            hashes,
            *storage,
            start0=first.vocab_start_idx,
            start1=second.vocab_start_idx,
            head=first.head_start,
        )
        rows = local.view(2 * target_rows, ENGRAM_SHARD)
        first_layer, second_layer = ENGRAM_LAYERS
        return {first_layer: rows[:target_rows], second_layer: rows[target_rows:]}, mask
