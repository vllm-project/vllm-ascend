# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor implementations of HY4 Flash's model-specific operations."""

import torch
import torch.nn.functional as F


def hash_ngrams(ids, lookback, state):
    """Hash one request, retaining upstream signed-int64 overflow and padding."""
    depth = state.lookback_depth
    tokens = torch.cat((lookback[:depth].flip(0), ids)).long()
    token_map = state.token_map
    invalid = (tokens < 0) | (tokens >= token_map.numel())
    mapped = token_map[tokens.clamp(0, token_map.numel() - 1)].long()
    count = ids.numel()
    rolling = torch.zeros((state.multipliers.shape[0], count), dtype=torch.int64, device=ids.device)
    blocked = torch.zeros(count, dtype=torch.bool, device=ids.device)
    primes = state.primes.view(state.multipliers.shape[0], depth, -1)
    offsets = state.offsets.view_as(primes)
    results = []
    for shift in range(depth + 1):
        span = slice(depth - shift, depth - shift + count)
        blocked = blocked | invalid[span]
        values = torch.where(blocked, state.pad_id, mapped[span])
        rolling = torch.bitwise_xor(rolling, values * state.multipliers[:, shift, None])
        if shift:
            results.append(rolling[..., None] % primes[:, None, shift - 1] + offsets[:, None, shift - 1])
    dead = (ids < 0) | (ids >= token_map.numel()) | (ids == state.layout.pad_token_id)
    return torch.cat(results, dim=-1).masked_fill(dead[None, :, None], -1).int()


def lookup_norm(table, scales, hashes, start, end, gamma, dtype):
    """Gather TP-local Engram rows, masking other shards before normalization."""
    hash_device = hashes.device
    hashes = hashes.to(table.device)
    live = (hashes >= start) & (hashes < end)
    indices = (hashes.long() - start).clamp(0, end - start - 1)
    # FP8 index_select is not available on every NPU; gather its byte storage.
    if table.dtype == torch.float8_e4m3fn:
        rows = table.view(torch.uint8)[indices].contiguous().view(table.dtype).float()
        rows = rows * scales[indices].float()[..., None]
    else:
        rows = table[indices].float()
    rows = rows.masked_fill(~live[..., None], 0).to(hash_device)
    normalized = F.rms_norm(rows, (rows.shape[-1],), None, torch.finfo(torch.float32).eps)
    return (normalized * gamma.float()).to(dtype).flatten(1)


def gated_engram_update(hidden, projections, hashes, layer):
    """Preserve the BF16 tensor boundaries of the upstream Engram update."""
    dtype = hidden.dtype
    eps = torch.finfo(torch.float32).eps
    keys, value = projections.view(-1, layer.hc_mult + 1, layer.hidden_size).split((layer.hc_mult, 1), 1)
    keys = (F.rms_norm(keys.float(), (layer.hidden_size,), None, eps) * layer.key_norm_weight.float()).to(dtype)
    query = (F.rms_norm(hidden.float(), (layer.hidden_size,), None, eps) * layer.query_norm_weight.float()).to(dtype)
    dot = (keys * query).sum(-1) * layer.hidden_size**-0.5
    gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
    signal = F.rms_norm(value.float(), (layer.hidden_size,), layer.unified_pre_gamma.float(), eps)
    update = ((gate.float()[..., None] + layer.hc_scale_weight.float()) * signal).to(dtype)
    return torch.where((hashes >= 0).any(-1)[:, None, None], hidden + update, hidden)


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
