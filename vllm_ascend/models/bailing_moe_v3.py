# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing V3 VL uses signed spatial coordinates for MLA."""

from typing import Any

import torch
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from vllm.models.bailing_v3 import BailingMoeV3VLForConditionalGeneration

from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.ops.rotary_embedding import get_mla_rotary_buffers
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


class AscendBailingMoeV3ModelState(AscendMambaHybridModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        layers = get_layers_from_vllm_config(vllm_config, AscendMLAAttention)
        # Bailing target and MTP layers share the text RoPE returned by get_rope.
        # The first MTP pass keeps the target row order despite shifted token IDs.
        self.rope: BailingMRotaryEmbedding | None = None
        has_draft = False
        for layer in layers.values():
            rope = layer.impl.rotary_emb
            if not isinstance(rope, BailingMRotaryEmbedding):
                continue
            if self.rope is None:
                self.rope = rope
            elif rope is not self.rope:
                raise ValueError("Bailing MLA layers must share the same rotary embedding")
            layer.impl.model_writes_cos_sin = True
            has_draft |= layer.is_draft_layer

        # The upstream request buffers can rotate between batches. Graph
        # replay needs stable addresses for the current per-request values.
        self.mtp_delta = None
        if has_draft:
            self.mtp_delta = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)

    def _update_rotary(self, positions: torch.Tensor, padded_tokens: int) -> None:
        if self.rope is None:
            return
        cos, sin = get_mla_rotary_buffers()
        num_tokens = positions.shape[-1]
        if num_tokens:
            # Padding can contain stale positions. Ascend kernels consume two
            # copies of the row of coefficients selected for the active tokens.
            c, s = self.rope.select_cos_sin(positions)
            cos[:num_tokens].copy_(c.repeat(1, 2)[:, None, None, :])
            sin[:num_tokens].copy_(s.repeat(1, 2)[:, None, None, :])
        if num_tokens < padded_tokens:
            cos[num_tokens:padded_tokens].fill_(1)
            sin[num_tokens:padded_tokens].zero_()

    def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        self._update_rotary(inputs["positions"][..., : input_batch.num_tokens], input_batch.num_tokens_after_padding)
        if self.mtp_delta is not None:
            assert self.rope_state is not None
            self.mtp_delta.copy_(self.rope_state.prefill_delta.gpu)
        return inputs

    def prepare_mtp_rotary(self, positions: torch.Tensor, idx_mapping: torch.Tensor, num_tokens_padded: int) -> None:
        """Refresh independent MTP rows without changing positions used for KV slots."""
        if self.mtp_delta is None:
            return
        # Padded requests have slot -1 and may contain stale token indices.
        valid = idx_mapping >= 0
        slots = idx_mapping.clamp_min(0)
        # Only generated text keeps these drafts. Unfinished prefill chunks
        # discard them and overwrite their temporary KV rows on continuation.
        rotary_positions = torch.where(valid, positions + self.mtp_delta[slots], 0)
        self._update_rotary(rotary_positions, num_tokens_padded)


class AscendBailingMoeV3VLForConditionalGeneration(BailingMoeV3VLForConditionalGeneration):
    @staticmethod
    def get_model_state_cls():
        return AscendBailingMoeV3ModelState
