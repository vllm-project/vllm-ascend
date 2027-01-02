# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm.logger import logger

from . import active_shape
from .attention import decode_metadata
from .fused_layer import (
    FusedDecodeLayerStrategy,
    LayerState,
    try_forward_draft_group,
    try_hc_boot_layer,
)
from .shape import AUX_LAYERS, ENGRAM_LAYERS, ENGRAM_SHARD, ENGRAM_WIDTH, LAYERS, DeferredTail

_MTP_TAIL_KEYS = ("mtp.0.hc_attn_fn", "mtp.0.hc_attn_scale", "mtp.0.hc_attn_base")


def _valid_engram_lookups(lookups: dict[int, torch.Tensor] | None, rows: int) -> bool:
    if lookups is None:
        return False
    first_layer, second_layer = ENGRAM_LAYERS
    first = lookups.get(first_layer)
    second = lookups.get(second_layer)
    return (
        isinstance(first, torch.Tensor)
        and isinstance(second, torch.Tensor)
        and first.shape == second.shape
        and first.shape in ((rows, ENGRAM_WIDTH), (rows, ENGRAM_SHARD))
    )


def _run_single_layer(
    strategy: FusedDecodeLayerStrategy,
    layer: Any,
    next_layer: Any | None,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    pre_mix: torch.Tensor,
    input_ids: torch.Tensor,
    mhc_state: LayerState,
):
    packed_qkv = None
    if mhc_state.attention_inputs is None:
        prepared = strategy.prepare_input(layer, hidden_states, pre_mix)
        if prepared is None:
            return layer(
                positions, hidden_states, pre_mix, None, input_ids=input_ids, next_layer=next_layer, mhc_state=mhc_state
            )
        x, attn_mixes = prepared
    else:
        x, attn_mixes = mhc_state.attention_inputs
        mhc_state.attention_inputs = None
        packed_qkv = mhc_state.attention_qkv
        mhc_state.attention_qkv = None
    fused = strategy.try_forward(layer, next_layer, x, hidden_states, attn_mixes, packed_qkv, mhc_state)
    if fused is not None:
        return fused
    # Ordinary DSA consumes normalized BF16, not the fused decode QKV pack.
    mhc_state.attention_inputs = (x, attn_mixes)
    mhc_state.attention_qkv = None
    return layer(
        positions, hidden_states, pre_mix, None, input_ids=input_ids, next_layer=next_layer, mhc_state=mhc_state
    )


class TargetSpecializedDecoder:
    """Explicit TP8 BS=1 decode executor for ``DeepseekV41Model``."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.pending_tail: DeferredTail | None = None
        self.defer_tail = False
        self.submit_metadata: Callable[[], None] | None = None
        self.shape = active_shape()
        self.resident: Any = None
        self._tail: dict[str, torch.Tensor] | None = None

    def resident_weights(self, weights):
        """Keep only the three MTP boundary tensors skipped by the target loader."""
        model = self.model
        if (
            model.start_layer != 0
            or model.end_layer != LAYERS
            or not getattr(model.layers[0].mlp.experts.routed_experts, "resident_verify", False)
        ):
            yield from weights
            return
        self._tail = {}
        for name, tensor in weights:
            key = name.removeprefix("model.")
            if key in _MTP_TAIL_KEYS:
                self._tail[key] = tensor.to(model.norm.weight.device, copy=True)
            yield name, tensor

    def install_resident(self, tp: Any) -> None:
        """Bind the post-load planes before memory profiling and capture."""
        if self._tail is None:
            return
        missing = [key for key in _MTP_TAIL_KEYS if key not in self._tail]
        if missing:
            raise RuntimeError(f"Missing Resident Verify MTP boundary weights: {', '.join(missing)}")
        from .resident import ResidentVerify

        rows = self.shape.target_rows
        tail = [self._tail[key] for key in _MTP_TAIL_KEYS]
        self.resident = ResidentVerify(
            self.model, tp.device_communicator.ubmem_ctx, tp.device_group, tp.cpu_group, tail, num_tokens=rows
        )
        self._tail = None
        logger.info(
            "Loaded Resident Verify TP8 %s M%d on rank %d",
            "W4A8" if self.resident.w4a8 else "W4A4",
            rows,
            self.resident.rank,
        )

    def try_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors,
        *,
        inputs_embeds=None,
        engram_lookups=None,
        engram_pending=None,
        lookback_token_ids=None,
        use_sequence_parallel: bool = False,
    ):
        """Defer ordinary metadata until we know whether Resident Verify can run."""
        model = self.model
        resident = self.resident
        rows = self.shape.target_rows
        self.pending_tail = None
        replay = model.decoder_replay_layers
        if (
            resident is not None
            and positions.shape[0] == rows
            and not use_sequence_parallel
            and intermediate_tensors is None
            and model._mtp_hidden_buffer is None
            and not model.engram_rotated
            and model.aux_hidden_state_layers == AUX_LAYERS
            and engram_pending is None
            and (replay is None or (replay.rows is None and replay.context_factory is None and not replay.skip_decoder))
            and (runtime := decode_metadata(model.layers[0])) is not None
            and runtime[1].swa.num_actual_tokens == rows
        ):
            if engram_lookups is None:
                engram_lookups, _ = model.prepare_engram(input_ids, positions, lookback_token_ids=lookback_token_ids)
            # Validate Engram lookup shapes before invoking the HC boot kernel so an
            # ineligible call falls back cleanly without recording stray boot work.
            if _valid_engram_lookups(engram_lookups, rows):
                hidden = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
                model.shared_attention_state.reset()
                initial = try_hc_boot_layer(
                    self.shape, model, model.layers[0], input_ids, rows=rows, hidden_states=hidden
                )
                if initial is not None:
                    return resident.run(model, initial, positions, engram_lookups, self)
        if self.submit_metadata is not None:
            self.submit_metadata()
        return None


class DraftSpecializedDecoder:
    """Explicit TP8 BS=1 draft executor for ``DeepseekV41DSparkModel``."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.pending_tail: DeferredTail | None = None
        self.defer_tail = False
        self.shape = active_shape()
        self._strategy = FusedDecodeLayerStrategy(self.shape)

    def try_forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor | None:
        rows = self._strategy.shape.draft_rows
        model = self.model
        if model.use_sequence_parallel_moe or positions.shape[0] != rows:
            return None
        layers = tuple(model.layers.values())
        if not layers:
            return None
        prepared = try_hc_boot_layer(self._strategy.shape, model, layers[0], input_ids, rows=rows)
        if prepared is None:
            return None

        (hidden_states, pre_mix, image_mask), boot_inputs, boot_qkv = prepared
        mhc_state = LayerState(image_token_mask=image_mask)
        mhc_state.defer_tail_lmhead = bool(self.defer_tail)
        self.pending_tail = None
        if boot_inputs is not None:
            mhc_state.attention_inputs = boot_inputs
            mhc_state.attention_qkv = boot_qkv

        grouped = try_forward_draft_group(self._strategy, model, layers, hidden_states, mhc_state)
        if grouped is not None:
            hidden_states, pre_mix = grouped
        else:
            for idx, layer in enumerate(layers):
                next_layer = layers[idx + 1] if idx + 1 < len(layers) else None
                mhc_state.fuse_tail_post_collapse = next_layer is None
                hidden_states, pre_mix = _run_single_layer(
                    self._strategy, layer, next_layer, positions, hidden_states, pre_mix, input_ids, mhc_state
                )

        if mhc_state.deferred_tail_lmhead is not None:
            self.pending_tail = mhc_state.deferred_tail_lmhead
        elif not mhc_state.tail_post_collapsed:
            hidden_states = layers[-1].hc_collapse(hidden_states, pre_mix)
        return hidden_states
