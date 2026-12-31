# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the upstream HYV4 projections, iHC boundaries and TP reduction order."""

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.models.hy_v4.nvidia.attention import Indexer
from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer, HYV4ForCausalLM, HYV4Model

from vllm_ascend.models.hy_v4.attention import (
    HYV4Backend,
    HYV4IndexerBackend,
    indexer_topk,
    quantize_e4m3,
    use_hyv4_backend,
    write_rows,
)


class AscendHYV4Indexer(Indexer):
    # Reuse the registered weights and cache without creating a second
    # upstream indexer op. The checkpoint names must remain unchanged.
    def __init__(self, source):
        nn.Module.__init__(self)
        for name in (
            "wq_b",
            "wk",
            "weights_proj",
            "wk_weights_proj",
            "k_norm",
            "k_cache",
            "n_head",
            "head_dim",
            "rope_dim",
            "softmax_scale",
            "topk_tokens",
            "topk_indices_buffer",
        ):
            setattr(self, name, getattr(source, name))
        self.k_cache._ascend_indexer_backend = HYV4IndexerBackend
        if self.head_dim != 128:
            raise NotImplementedError("HYV4 FP8 indexer requires 128-dimensional heads.")

    def forward(self, hidden_states, qr, positions, rotary_emb):
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return
        m = metadata[self.k_cache.prefix]
        count = m.num_actual_tokens
        q = self.wq_b(qr)[0].view(-1, self.n_head, self.head_dim)
        kw = self.wk_weights_proj(hidden_states)[0]
        k = self.k_norm(kw[:, : self.head_dim])
        weights = kw[:count, self.head_dim :].float() * (self.softmax_scale * self.n_head**-0.5)
        q_pe, k_pe = rotary_emb(positions, q[..., -self.rope_dim :], k[:, None, -self.rope_dim :])
        q = torch.cat((q[..., : -self.rope_dim], q_pe.reshape(*q.shape[:-1], -1)), -1)[:count]
        k = torch.cat((k[..., : -self.rope_dim], k_pe.reshape(len(k), -1)), -1)[:count]
        codes, scales = quantize_e4m3(k, indexer=True)
        cache = self.k_cache.kv_cache
        write_rows(cache, m.slot_mapping, torch.cat((codes, scales.contiguous().view(torch.uint8)), -1))
        out = self.topk_indices_buffer[:count]
        indexer_topk(q, weights, cache, m, out)
        if m.shardq is not None:
            start = m.shardq.num_decode_tokens
            local = out.index_select(0, m.shardq.local_token_ids + start)
            out[start : start + len(local)].copy_(local)


class AscendHYV4DecoderLayer(HYV4DecoderLayer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        attn = self.self_attn
        if attn.mla_attn.get_attn_backend() is HYV4Backend and attn.indexer is not None:
            attn.indexer = AscendHYV4Indexer(attn.indexer)
            attn.mla_attn.indexer = attn.indexer


class AscendHYV4Model(HYV4Model):
    decoder_layer_cls = AscendHYV4DecoderLayer


class AscendHYV4ForCausalLM(HYV4ForCausalLM):
    model_cls = AscendHYV4Model

    def __init__(self, *, vllm_config, prefix: str = ""):
        with use_hyv4_backend(vllm_config.attention_config):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
