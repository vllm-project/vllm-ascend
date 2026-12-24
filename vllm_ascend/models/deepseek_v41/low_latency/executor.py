# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Specialized whole-decode executors for DeepSeek-V4.1 on Ascend 950DT (RFC #60904)."""

from __future__ import annotations

from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available

from . import TailAuxCollector, is_specialized_decode_enabled
from .fused_layer import (
    FusedDecodeLayerStrategy,
    _decode_metadata,
    try_forward_draft_group,
    try_forward_target_group,
    try_hc_boot_layer,
)


def _run_single_layer(strategy: FusedDecodeLayerStrategy, layer: Any, next_layer: Any | None, positions, hidden_states, pre_mix, input_ids, mhc_state):
    packed_qkv = None
    if mhc_state.attention_inputs is None:
        prepared = strategy.prepare_input(layer, hidden_states, pre_mix)
        if prepared is None:
            return layer(positions, hidden_states, pre_mix, None, input_ids=input_ids, next_layer=next_layer, mhc_state=mhc_state)
        x, attn_mixes = prepared
    else:
        x, attn_mixes = mhc_state.attention_inputs
        mhc_state.attention_inputs = None
        packed_qkv, mhc_state.attention_qkv = mhc_state.attention_qkv, None
    fused = strategy.try_forward(layer, next_layer, x, hidden_states, attn_mixes, packed_qkv, mhc_state)
    if fused is not None:
        return fused
    # Ordinary DSA consumes normalized BF16, not the fused decode QKV pack.
    mhc_state.attention_inputs, mhc_state.attention_qkv = (x, attn_mixes), None
    return layer(positions, hidden_states, pre_mix, None, input_ids=input_ids, next_layer=next_layer, mhc_state=mhc_state)


class TargetSpecializedDecoder:
    """Explicit TP8 BS=1 (T=6) decode executor for ``DeepseekV41Model``."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._strategy = FusedDecodeLayerStrategy(draft=False)

    def try_forward(
        self, input_ids, positions, intermediate_tensors, *, inputs_embeds=None, engram_lookups=None, engram_mask=None,
        engram_pending=None, engram_graph_events: bool = False, lookback_token_ids=None, engram_mask_ready_event=None, use_sequence_parallel: bool = False,
    ):
        model = self.model
        if not is_specialized_decode_enabled() or positions.shape[0] != 6 or use_sequence_parallel or intermediate_tensors is not None or model._mtp_hidden_buffer is not None or model.start_layer != 0 or model.end_layer <= 0:
            return None
        replay = model.decoder_replay_layers
        if replay is not None and (replay.rows is not None or replay.context_factory is not None or replay.skip_decoder):
            return None
        # Exclude 6-row chunked prefill tails that share the T=6 token shape.
        runtime = _decode_metadata(model.layers[0])
        if runtime is None or runtime[1].swa.num_actual_tokens != 6:
            return None

        from ..engram.embedding import AscendParallelEngramEmbedding
        from ..model import DecoderMHCState, prepare_mega_gate_image_mask

        hidden_states = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
        lookups, token_mask = model.prepare_engram(input_ids, positions, lookback_token_ids=lookback_token_ids) if engram_lookups is None else (engram_lookups, engram_mask)
        model.shared_attention_state.reset()
        if engram_graph_events and not (is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL):
            engram_pending = engram_mask_ready_event = None
            engram_graph_events = False
        token_mask = token_mask[:6]

        initial = try_hc_boot_layer(model, model.layers[0], input_ids, rows=6, hidden_states=hidden_states, inputs_embeds=inputs_embeds)
        if initial is None:
            hidden_states = hidden_states.unsqueeze(1).repeat(1, model.hc_mult, 1)
            pre_mix = hidden_states.new_zeros(6, model.hc_mult, dtype=torch.float32)
            pre_mix[:, 0] = 1.0
            image_mask = prepare_mega_gate_image_mask(input_ids, model.config) if input_ids is not None else None
        else:
            hidden_states, pre_mix, image_mask = initial[0]

        mhc_state = DecoderMHCState(image_token_mask=image_mask)
        if initial is not None:
            mhc_state.attention_inputs, mhc_state.attention_qkv = initial[1], initial[2]

        aux_hidden_states: list[torch.Tensor] = []
        if model.end_layer == 40 and model.aux_hidden_state_layers == (37, 38, 39) and hidden_states.shape == (6, 4, 5120):
            mhc_state.tail_aux = TailAuxCollector(residuals=[], outputs=aux_hidden_states)
        mhc_state.defer_tail_lmhead = len(model.aux_hidden_state_layers) == 3 and torch.npu.is_current_stream_capturing() and hidden_states.shape == (6, 4, 5120)

        fusion_end, cur, last_layer = model.end_layer, 0, None
        while cur < fusion_end:
            layer = model.layers[cur]
            last_layer = layer
            if layer.layer_idx in model.aux_hidden_state_layers:
                (mhc_state.tail_aux.residuals.append(hidden_states) if mhc_state.tail_aux is not None else aux_hidden_states.append(hidden_states.mean(dim=1)))

            if layer.engram is not None and token_mask.numel():
                if engram_mask_ready_event is not None:
                    AscendParallelEngramEmbedding.wait_lookup(engram_mask_ready_event, external=engram_graph_events)
                    engram_mask_ready_event = None
                if engram_pending is not None and layer.layer_idx in engram_pending:
                    AscendParallelEngramEmbedding.wait_lookup(engram_pending[layer.layer_idx], external=engram_graph_events)
                lookup, active_mask = lookups[layer.layer_idx], token_mask[: hidden_states.shape[0]]
                gate_hc = None if model.engram_rotated else self._strategy.try_engram_boundary(layer, hidden_states, pre_mix, lookup, active_mask, mhc_state)
                if gate_hc is not None:
                    hidden_states = gate_hc
                else:
                    if mhc_state.engram_post is not None:
                        p = mhc_state.engram_post
                        hidden_states, mhc_state.engram_post = layer.hc_post(p.output, hidden_states, p.post, p.comb), None
                    n = hidden_states.shape[0]
                    if isinstance(lookup, tuple):
                        hidden_states = layer.engram(hidden_states, (lookup[0][:n], lookup[1][:n]), active_mask, None)
                    else:
                        hidden_states[:n] = layer.engram(hidden_states[:n], lookup[:n], active_mask, model.engram_rotation if model.engram_rotated else None)

            grouped = try_forward_target_group(self._strategy, model, cur, fusion_end, hidden_states, pre_mix, mhc_state, aux_hidden_states)
            if grouped is not None:
                consumed, hidden_states, pre_mix = grouped
                last_layer = model.layers[cur + consumed - 1]
                cur += consumed
                continue

            next_idx = layer.layer_idx + 1
            next_layer = model.layers[next_idx] if next_idx < fusion_end else None
            mhc_state.fuse_next_engram_post = (
                next_layer is not None and next_layer.engram is not None and next_idx not in model.aux_hidden_state_layers
                and isinstance(lookups.get(next_idx), torch.Tensor) and lookups[next_idx].shape == (6, 3200) and bool(token_mask.numel()) and not model.engram_rotated
            )
            mhc_state.fuse_tail_post_collapse = next_idx == fusion_end
            hidden_states, pre_mix = _run_single_layer(self._strategy, layer, next_layer, positions, hidden_states, pre_mix, input_ids, mhc_state)
            cur += 1

        if mhc_state.tail_aux is not None:
            aux_hidden_states.extend(t.mean(dim=1) for t in mhc_state.tail_aux.residuals)
            mhc_state.tail_aux = None
        model.shared_attention_state.reset()
        assert last_layer is not None

        if mhc_state.deferred_tail_lmhead is not None:
            aux_placeholders = [hidden_states.new_empty((6, 5120)) for _ in range(3)]
            registry = getattr(model, "_deferred_tail_lmhead_by_ptr", None)
            if registry is None:
                registry = model._deferred_tail_lmhead_by_ptr = {}
            registry[hidden_states.data_ptr()] = (*mhc_state.deferred_tail_lmhead, aux_placeholders)
            aux_hidden_states = aux_placeholders
        else:
            if not mhc_state.tail_post_collapsed:
                hidden_states = last_layer.hc_collapse(hidden_states, pre_mix)
            hidden_states = model.norm(hidden_states)
        return (hidden_states, aux_hidden_states) if aux_hidden_states else hidden_states


class DraftSpecializedDecoder:
    """Explicit TP8 BS=1 (T=5) draft executor for ``DeepseekV41DSparkModel``."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._strategy = FusedDecodeLayerStrategy(draft=True)

    def try_forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor | None:
        model = self.model
        if not is_specialized_decode_enabled() or model.use_sequence_parallel_moe or positions.shape[0] != 5:
            return None
        layers = tuple(model.layers.values())
        if not layers:
            return None
        prepared = try_hc_boot_layer(model, layers[0], input_ids, rows=5)
        if prepared is None:
            return None

        from ..model import DecoderMHCState

        (hidden_states, pre_mix, image_mask), boot_inputs, boot_qkv = prepared
        mhc_state = DecoderMHCState(image_token_mask=image_mask)
        mhc_state.defer_tail_lmhead = bool(getattr(model, "_defer_tail_lmhead", False))
        model._pending_tail_lmhead = None
        if boot_inputs is not None:
            mhc_state.attention_inputs, mhc_state.attention_qkv = boot_inputs, boot_qkv

        grouped = try_forward_draft_group(self._strategy, model, layers, hidden_states, pre_mix, mhc_state) if len(layers) >= 2 and boot_inputs is not None else None
        if grouped is not None:
            hidden_states, pre_mix = grouped
        else:
            for idx, layer in enumerate(layers):
                nxt = layers[idx + 1] if idx + 1 < len(layers) else None
                mhc_state.fuse_tail_post_collapse = nxt is None
                hidden_states, pre_mix = _run_single_layer(self._strategy, layer, nxt, positions, hidden_states, pre_mix, input_ids, mhc_state)

        if mhc_state.deferred_tail_lmhead is not None:
            model._pending_tail_lmhead = mhc_state.deferred_tail_lmhead
        elif not mhc_state.tail_post_collapsed:
            hidden_states = layers[-1].hc_collapse(hidden_states, pre_mix)
        return hidden_states
