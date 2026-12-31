# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""A5 context and query KV writers for MiniMax M3.1 Flash DSpark."""

import weakref

import torch
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionImpl
from vllm_ascend.attention.utils import notify_kv_cache_written
from vllm_ascend.ops.triton.spec_decode.dspark_qkv import dspark_qkv, supports_dspark_qkv


class DSparkDraftAttention(DFlashQwen3Attention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        impl = self.attn.impl
        self.fuse_kv = (
            type(impl) is AscendFlashAttentionImpl
            and not impl.use_bnsd_kv_cache
            and impl.kv_sharing_target_layer_name is None
            and (self.num_heads, self.num_kv_heads, self.head_dim) == (64, 4, 128)
            and self.rotary_emb.is_neox_style
            and self.rotary_emb.rotary_dim == 64
            and kwargs["rms_norm_eps"] == 1e-6
            and self.v_scale is None
        )
        # Resolve the current model from the forward context without a module cycle.
        self.attn._dspark_owner = weakref.ref(self)

    def _can_write(self, x, positions, slots):
        cache = self.attn.kv_cache
        return (
            slots is not None
            and len(cache) == 2
            and self.q_norm.weight.dtype == self.k_norm.weight.dtype == torch.bfloat16
            and supports_dspark_qkv(x, self.rotary_emb.cos_sin_cache, positions, slots, cache[0], cache[1])
        )

    def _write_kv(self, x, positions, slots, with_q=False):
        cache = self.attn.kv_cache
        qg = 1.0 + self.q_norm.weight if with_q else None
        return dspark_qkv(
            x, 1.0 + self.k_norm.weight, self.rotary_emb.cos_sin_cache, positions, slots, cache[0], cache[1], qg
        )

    def store_context_kv(self, x, positions, slots):
        if not self.fuse_kv or torch.compiler.is_compiling() or not self._can_write(x, positions, slots):
            return False
        self._write_kv(x, positions, slots)
        return True

    def forward(self, positions, hidden_states):
        if not self.fuse_kv:
            return super().forward(positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        output = torch.ops.vllm.m31_dspark_query(qkv, positions, _encode_layer_name(self.attn.layer_name))
        return self.o_proj(output)[0]


def _query(x: torch.Tensor, positions: torch.Tensor, name: LayerNameType) -> torch.Tensor:
    # Read slots at execution time. Tracing sees no draft slots yet.
    metadata, inner, _, _ = get_attention_context(_resolve_layer_name(name))
    layer = inner._dspark_owner()
    if (
        metadata is not None
        and metadata.flash_attn_plan is not None
        and metadata.num_actual_tokens == x.shape[0]
        and layer._can_write(x, positions, metadata.slot_mapping)
    ):
        q = layer._write_kv(x, positions, metadata.slot_mapping, with_q=True)
        notify_kv_cache_written()
        return inner(q, None, None)

    # Dummy and padded batches still need the original attention and cache semantics.
    q, k, v = x.split([layer.q_size, layer.kv_size, layer.kv_size], dim=-1)
    q = layer.q_norm(q.unflatten(-1, (-1, layer.head_dim))).view(q.shape)
    k = layer.k_norm(k.unflatten(-1, (-1, layer.head_dim))).view(k.shape)
    q, k = layer.rotary_emb(positions, q, k)
    return inner(q, k, v)


def _fake(x, positions, name):
    return x.new_empty((x.shape[0], 8192))


direct_register_custom_op("m31_dspark_query", _query, fake_impl=_fake)
