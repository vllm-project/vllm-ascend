# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing V3 VL uses signed spatial coordinates for MLA."""

from dataclasses import dataclass

import torch
from vllm.config import get_layers_from_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from vllm.models.bailing_v3 import BailingMoeV3VLForConditionalGeneration
from vllm.v1.worker.gpu.mm.rope import RopeState

from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLAMetadata
from vllm_ascend.ops.rotary_embedding import get_mla_rotary_buffers
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


def _update_rotary(rope: BailingMRotaryEmbedding, positions: torch.Tensor) -> None:
    """Fill the MLA views for the entire target batch or one draft decode step."""
    cos, sin = get_mla_rotary_buffers()
    num_tokens = positions.shape[-1]
    c, s = rope.select_cos_sin(positions)
    torch.cat((c, c), dim=-1, out=cos[:num_tokens, 0, 0, :])
    torch.cat((s, s), dim=-1, out=sin[:num_tokens, 0, 0, :])


@dataclass
class _BailingTargetRotary:
    rope: BailingMRotaryEmbedding
    rope_state: RopeState

    def update(self, attn_metadata: AscendMLAMetadata) -> None:
        # The runner refreshes this mask on every replay, including the padded tail.
        is_padding = get_forward_context().is_padding
        n = is_padding.numel() if is_padding is not None else attn_metadata.num_input_tokens
        positions = self.rope_state.get_positions(n)
        if is_padding is not None:
            # Padded columns can retain old coordinates. Position zero gives cos=1 and sin=0.
            positions = positions.masked_fill(is_padding, 0)
        _update_rotary(self.rope, positions)


@dataclass
class _BailingDraftRotary:
    rope: BailingMRotaryEmbedding
    idx_mapping: torch.Tensor
    delta: torch.Tensor

    def update(self, attn_metadata: AscendMLAMetadata) -> None:
        decode = attn_metadata.decode
        # The first draft pass reuses the target coefficients.
        if decode is None or decode.draft_index == 0:
            return
        n = decode.cos.shape[0]
        slots = self.idx_mapping[:n]
        # Keep KV positions unchanged. Padded requests can have stale positions.
        positions = torch.where(slots >= 0, decode.input_positions[:n] + self.delta[slots.clamp_min(0)], 0)
        _update_rotary(self.rope, positions)


class AscendBailingMoeV3ModelState(AscendMambaHybridModelState):
    draft_idx_mapping: torch.Tensor

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        layers = get_layers_from_vllm_config(vllm_config, AscendMLAAttention)
        # Bailing target and MTP layers share the text RoPE returned by get_rope.
        # The first MTP pass keeps the target row order despite shifted token IDs.
        self.rope: BailingMRotaryEmbedding | None = None
        self.draft_impls = []
        target_bound = False
        for layer in layers.values():
            rope = layer.impl.rotary_emb
            if not isinstance(rope, BailingMRotaryEmbedding):
                continue
            if self.rope is None:
                self.rope = rope
            elif rope is not self.rope:
                raise ValueError("Bailing MLA layers must share the same rotary embedding")
            layer.impl.model_writes_cos_sin = True
            if layer.is_draft_layer:
                self.draft_impls.append(layer.impl)
            elif not target_bound:
                # Bailing registers target layers in execution order. All share the first layer's coefficients.
                assert self.rope_state is not None
                layer.impl.rotary_updater = _BailingTargetRotary(rope, self.rope_state)
                target_bound = True

        # The upstream request buffers can rotate between batches. Graph
        # replay needs stable addresses for the current per-request values.
        self.mtp_delta = None
        if self.draft_impls:
            self.mtp_delta = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        # The runner binds the drafter's mapping after model load, before graph capture.
        if self.draft_impls:
            assert self.rope is not None and self.mtp_delta is not None
            # Each step of a merged draft graph must capture its own refresh.
            updater = _BailingDraftRotary(self.rope, self.draft_idx_mapping, self.mtp_delta)
            for impl in self.draft_impls:
                impl.rotary_updater = updater

    def apply_staged_writes(self) -> None:
        super().apply_staged_writes()
        if self.mtp_delta is not None:
            assert self.rope_state is not None
            self.mtp_delta.copy_(self.rope_state.prefill_delta.gpu)


class AscendBailingMoeV3VLForConditionalGeneration(BailingMoeV3VLForConditionalGeneration):
    @staticmethod
    def get_model_state_cls():
        return AscendBailingMoeV3ModelState
