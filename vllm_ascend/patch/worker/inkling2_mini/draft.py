# SPDX-License-Identifier: Apache-2.0
"""Ascend eager implementations of the upstream DSpark draft operators."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

from vllm_ascend.ops.triton.inkling2_paged import write_kv
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

from .eager import MetadataBuilder, linear, rms


class AscendInkling2DSparkSpeculator(AscendDSparkSpeculator, Inkling2DSparkSpeculator):
    """Use Ascend's runner integration and the upstream recurrent sampler."""


class DraftCacheImpl(FlashAttentionImpl):
    """The upstream draft owns its attention computation and uses this for metadata."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        *args,
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.supports_quant_query_input = False


class DraftCacheBackend(FlashAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return MetadataBuilder

    @staticmethod
    def get_impl_cls():
        return DraftCacheImpl


def draft_norm(self, x, residual=None):
    if residual is None:
        return rms(x, self.weight, self.eps)
    combined = residual.float() + x.float()
    residual.copy_(combined)
    return x.copy_(rms(combined, self.weight, self.eps, x.dtype))


def rope(x, positions, cache):
    cos, sin = cache.index_select(0, positions.long()).float().chunk(2, -1)
    left, right = x.float().chunk(2, -1)
    x.copy_(torch.cat((left * cos[:, None] - right * sin[:, None], right * cos[:, None] + left * sin[:, None]), dim=-1))


def qk_norm_rope(qkv, positions, q_weight, k_weight, cache, q_heads, k_heads, eps):
    dim = cache.shape[-1]
    q, k, _ = qkv.split((q_heads * dim, k_heads * dim, k_heads * dim), -1)
    for projection, weight in ((q, q_weight), (k, k_weight)):
        heads = projection.unflatten(-1, (-1, dim))
        heads.copy_(rms(heads, weight, eps))
        rope(heads, positions, cache)


def markov_gate(raw, state):
    gate, candidate, output = raw.bfloat16().chunk(3, dim=-1)
    gate = gate.sigmoid()
    return gate * state + (1 - gate) * candidate.tanh(), output.tanh()


@torch.no_grad()
def markov_fold(self, lm_head_weight):
    projection = self.hidden_out.weight.cpu().double()
    bias = self.hidden_out.bias.cpu().double()
    rows = lm_head_weight.shape[0]
    if self.fold_weight is None or self.fold_bias is None:
        self.fold_weight = lm_head_weight.new_empty((rows, self.markov_rank))
        self.fold_bias = lm_head_weight.new_empty(rows)
    for start in range(0, rows, 4096):
        indices = slice(start, start + 4096)
        head = lm_head_weight[indices].cpu().double()
        self.fold_weight[indices].copy_((head @ projection).bfloat16())
        self.fold_bias[indices].copy_((head @ bias).bfloat16())


def markov_context(self, hidden, features):
    requests, width = features.shape
    hidden = hidden.reshape(requests, -1, width).transpose(0, 1)
    inputs = torch.cat((hidden, features.expand_as(hidden)), dim=-1)
    weight = self.rnn_proj.weight[:, 2 * self.markov_rank :]
    return F.linear(inputs.float(), weight.float(), self.rnn_bias)


def markov_step(self, state, prev, context):
    inputs = torch.cat((state, self.markov_w1(prev)), dim=-1)
    weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]
    state, latent = markov_gate(F.linear(inputs.float(), weight.float()) + context, state)
    return state, F.linear(latent, self.fold_weight, self.fold_bias)


def write_draft_cache(self, key, value, slots):
    kc, vc = self.attn.kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
    write_kv(key, value, kc, vc, slots)


def draft_attention(self, positions, x, rotary_cache):
    qkv = linear(x, self.qkv_proj.weight)
    qk_norm_rope(
        qkv,
        positions,
        self.q_norm.weight,
        self.k_norm.weight,
        rotary_cache,
        self.num_heads,
        self.num_kv_heads,
        self.eps,
    )
    q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
    out = torch.zeros_like(q).contiguous()
    md = self._metadata()
    if md is None:
        return linear(out, self.o_proj.weight)
    self._write_kv(k.unflatten(-1, (-1, self.head_dim)), v.unflatten(-1, (-1, self.head_dim)), md.slots[: q.shape[0]])
    kc, vc = self.attn.kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
    block = kc.shape[1]
    repeats = self.num_heads // self.num_kv_heads
    for req, length in enumerate(md.lengths[: q.shape[0] // self.block]):
        if length <= 0:
            continue
        start = req * self.block
        end = start + self.block
        first = max(0, length - self.window) if self.window else 0
        first_page = first // block
        pages = md.blocks[req, first_page : (length + block - 1) // block].long()
        first_offset = first % block
        end_offset = first_offset + length - first
        keys, values = (
            cache.index_select(0, pages)
            .flatten(0, 1)[first_offset:end_offset]
            .repeat_interleave(repeats, dim=1)
            .transpose(0, 1)
            .float()
            for cache in (kc, vc)
        )
        query = q[start:end].unflatten(-1, (-1, self.head_dim)).transpose(0, 1).float()
        scores = torch.bmm(query, keys.transpose(1, 2)) * self.head_dim**-0.5
        out[start:end].copy_(torch.bmm(scores.softmax(-1), values).transpose(0, 1).flatten(1))
    return linear(out, self.o_proj.weight)


def install():
    from vllm.models.inkling2.nvidia import dspark

    dspark._RMSNorm.forward = draft_norm
    dspark.linear = linear
    dspark.rope_ = rope
    dspark.qk_norm_rope_ = qk_norm_rope
    dspark.mix_rmsnorm = lambda targets, alpha, weight, eps: rms(
        (targets.float() * alpha[None, :, None]).sum(1), weight, eps, targets.dtype
    )
    dspark.silu_and_mul = lambda x: (F.silu(x.float().chunk(2, -1)[0]) * x.float().chunk(2, -1)[1]).to(x.dtype)
    dspark.add_softcap = lambda a, b, limit: (
        limit * (((a.float() + b.float()).to(a.dtype).float()) / limit).tanh()
    ).to(a.dtype)
    dspark.greedy_argmax = lambda x: torch.nan_to_num(x, nan=-torch.inf).argmax(dim=-1)
    dspark.Inkling2DraftSelfAttention._write_kv = write_draft_cache
    dspark.Inkling2DraftSelfAttention.forward = draft_attention
    dspark.Inkling2MarkovHead.fold = markov_fold
    dspark.Inkling2MarkovHead.context = markov_context
    dspark.Inkling2MarkovHead.step = markov_step


def cache_backend_load_scope():
    """Select Ascend draft metadata while the upstream draft is constructed."""
    from vllm.models.inkling2.nvidia import dspark

    return patch.object(dspark, "FlashAttentionBackend", DraftCacheBackend)
