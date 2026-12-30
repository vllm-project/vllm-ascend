# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""A5 context and query KV writers for MiniMax M3.1 Flash DSpark."""

import weakref

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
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


def _eligible(attn):
    return (
        type(attn.attn.impl) is AscendFlashAttentionImpl
        and not attn.attn.impl.is_kv_producer
        and not attn.attn.impl.use_bnsd_kv_cache
        and getattr(attn.attn.impl, "kv_sharing_target_layer_name", None) is None
        and attn.q_size == 8192
        and attn.kv_size == 512
        and attn.head_dim == 128
        and attn.num_kv_heads == 4
        and attn.rotary_emb.is_neox_style
        and attn.rotary_emb.rotary_dim == 64
        and attn.q_norm.variance_epsilon == attn.k_norm.variance_epsilon == 1e-6
        and attn.v_scale is None
    )


def _buffers(inner):
    cache = inner.kv_cache
    if isinstance(cache, torch.Tensor):
        if cache.ndim == 5 and cache.size(0) == 2:
            return cache[0], cache[1]
    elif isinstance(cache, (tuple, list)) and len(cache) == 2:
        return cache[0], cache[1]
    return None, None


def try_context(attn, x, positions, mapping, layer):
    if torch.compiler.is_compiling():
        return False
    slots = mapping[layer] if isinstance(mapping, (list, tuple)) else mapping
    if slots is None or not _eligible(attn):
        return False
    k, v = _buffers(attn.attn)
    table = attn.rotary_emb.cos_sin_cache
    kw = attn.k_norm.weight
    if not supports_dspark_qkv(x, kw, table, positions, slots, k, v):
        return False
    dspark_qkv(x, 1.0 + kw, table, positions, slots, k, v)
    return True


def try_query(attn, x, positions):
    if not _eligible(attn) or not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        metadata = metadata.get(attn.attn.layer_name)
    if (
        metadata is None
        or getattr(metadata, "flash_attn_plan", None) is None
        or getattr(metadata, "pcp_partitioned", False)
        or getattr(metadata, "num_actual_tokens", None) != x.shape[0]
    ):
        return None
    # The original Ascend reshape_and_cache uses this slot vector, not the
    # context writer's. Keep the original connector notification exactly once.
    slots = metadata.slot_mapping
    k, v = _buffers(attn.attn)
    table = attn.rotary_emb.cos_sin_cache
    qw, kw = attn.q_norm.weight, attn.k_norm.weight
    if not supports_dspark_qkv(x, kw, table, positions, slots, k, v, qw):
        return None
    qg = 1.0 + qw
    kg = 1.0 + kw
    q = dspark_qkv(x, kg, table, positions, slots, k, v, qg)
    notify_kv_cache_written()
    return q


def _attention(layer, x, positions):
    q = try_query(layer, x, positions)
    if q is not None:
        return layer.attn(q, None, None)

    # Preserve the installed Qwen3 DFlash path for ineligible layouts, dummy
    # execution without KV, and optional V scaling. Do not project twice.
    q, k, v = x.split([layer.q_size, layer.kv_size, layer.kv_size], dim=-1)
    q = layer.q_norm(q.unflatten(-1, (-1, layer.head_dim))).view(q.shape)
    k = layer.k_norm(k.unflatten(-1, (-1, layer.head_dim))).view(k.shape)
    q, k = layer.rotary_emb(positions, q, k)
    if layer.v_scale is not None:
        v = v * layer.v_scale
    return layer.attn(q, k, v)


def _query(x: torch.Tensor, positions: torch.Tensor, name: LayerNameType, q_size: int) -> torch.Tensor:
    # Get the actual model belonging to this forward. Never cache the
    # request, slot vector, KV addresses or attention plan globally.
    inner = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    owner = inner._m31_draft_owner()
    if owner is None or owner.attn is not inner or owner.q_size != q_size:
        raise RuntimeError("M31 draft attention owner mismatch")
    return _attention(owner, x, positions)


def _fake(x, positions, name, q_size):
    return x.new_empty((x.shape[0], q_size))


# As for unified_attention_with_output, the persistent KV state is obtained
# from the layer context. Its write and subsequent attention stay together.
direct_register_custom_op("m31_dspark_query", _query, fake_impl=_fake)


def _query_output(layer, x, positions):
    if torch.compiler.is_compiling():
        return torch.ops.vllm.m31_dspark_query(x, positions, _encode_layer_name(layer.attn.layer_name), layer.q_size)
    return _attention(layer, x, positions)


class DSparkDraftAttention(DFlashQwen3Attention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep the owner reachable from no_compile_layers without creating a module cycle.
        self.attn._m31_draft_owner = weakref.ref(self)

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        return self.o_proj(_query_output(self, qkv, positions))[0]
