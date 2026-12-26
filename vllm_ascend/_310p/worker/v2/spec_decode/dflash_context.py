# SPDX-License-Identifier: Apache-2.0
"""Keep the upstream DFlash writer and use the draft's own NPU norm and RoPE."""

from types import MethodType

import torch


def _normalize_context_states(self, states):
    return self.hidden_norm(states)


def _normalize_context_k(self, keys):
    return torch.stack([layer.self_attn.k_norm(keys[i]) for i, layer in enumerate(self.layers)])


def _apply_context_rope(self, keys, positions):
    # All layers use the same RoPE. Fold layers into heads to index positions once.
    layers, tokens, heads, dim = keys.shape
    if tokens == 0:
        return
    rope = self.layers[0].self_attn.rotary_emb
    flat = keys.transpose(0, 1).reshape(tokens, layers * heads * dim)
    rotated, _ = rope(positions, flat, None)
    keys.copy_(rotated.view(tokens, layers, heads, dim).transpose(0, 1))


def adapt_context_kv(model):
    model._normalize_context_states = MethodType(_normalize_context_states, model)
    model._normalize_context_k = MethodType(_normalize_context_k, model)
    model._apply_context_rope = MethodType(_apply_context_rope, model)
    model._fused_context_kv_writer = None
    for layer in model.layers:
        layer.self_attn.fuse_qknorm_rope_kv_insert = False
