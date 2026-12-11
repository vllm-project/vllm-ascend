# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor implementations of HY4 Flash's model-specific operations."""

import torch


def gather_cache(cache, block_table, length):
    """Read scheduler-owned full-history pages in logical token order."""
    positions = torch.arange(length, device=cache.device)
    blocks = block_table[positions // cache.shape[2]].long()
    return cache[blocks, 0, positions % cache.shape[2]]


def sparse_mla(query, rows, selected, sink, scale, value_weight, latent_dim):
    """FP32 attention reductions with a zero-valued learned sink."""
    kv = rows[selected.long().clamp_min(0)]
    logits = torch.einsum("qhd,qkd->qhk", query.float(), kv[..., : query.shape[-1]].float()) * scale
    logits = logits.masked_fill(selected[:, None] < 0, -torch.inf)
    logits = torch.cat((logits, sink.float()[None, :, None].expand(query.shape[0], -1, -1)), -1)
    probabilities = logits.softmax(-1)[..., :-1]
    context = torch.einsum("qhk,qkl->qhl", probabilities, kv[..., :latent_dim].float()).to(query.dtype)
    return torch.einsum("qhl,hlv->qhv", context, value_weight).flatten(1)
