# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager IndexPool stages for the Ascend BF16 paged cache.

The vLLM fused kernels store FP8 rows and separate scales for their paged
scorer. Ascend dequantizes to BF16 for cache storage and scores in FP32.
"""

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope

INDEX_DIM = 128
FP8_MAX = 448.0


def fwht_quantize(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if vectors.ndim != 2 or vectors.shape[1] != INDEX_DIM:
        raise ValueError("IndexPool quantization requires [rows, 128] vectors")
    x = vectors.float()
    stride = 1
    while stride < INDEX_DIM:
        pairs = x.reshape(-1, 2, stride)
        left, right = pairs[:, 0], pairs[:, 1]
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    x = x * INDEX_DIM**-0.5
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / FP8_MAX)))
    quant = (x / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return quant, scale


def _rotate_indexer(x, positions, rope_dim, parameters):
    if rope_dim == 0:
        return x
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = parameters.get("rope_theta", 10000.0)
    inverse = theta ** (-torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim)
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse
    else:
        section = parameters.get("mrope_section")
        if positions.shape[0] != 3 or section is None or sum(section) * 2 != rope_dim:
            raise ValueError("IndexPool requires valid three-axis MRoPE sections")
        planes = positions.float()[:, :, None] * inverse
        if parameters.get("mrope_interleaved", True):
            frequency = apply_interleaved_rope(planes, section)
        else:
            parts, offset = [], 0
            for axis, width in enumerate(section):
                parts.append(planes[axis, :, offset : offset + width])
                offset += width
            frequency = torch.cat(parts, -1)
    nope, pe = x.split((x.shape[-1] - rope_dim, rope_dim), dim=-1)
    pe = pe.reshape(*pe.shape[:-1], rope_dim // 2, 2).transpose(-2, -1).reshape(pe.shape)
    frequency = torch.cat((frequency, frequency), -1)
    if pe.ndim == 3:
        frequency = frequency[:, None]
    left, right = pe.float().chunk(2, dim=-1)
    rotated = pe.float() * frequency.cos() + torch.cat((-right, left), -1) * frequency.sin()
    return torch.cat((nope, rotated.to(x.dtype)), dim=-1)


def _expand_groups(group_ids, positions, ratio):
    offsets = torch.arange(ratio, device=group_ids.device)
    upper = positions // ratio
    live = positions >= 0
    history = group_ids[..., None] * ratio + offsets
    valid = (group_ids >= 0) & (group_ids < upper[:, None]) & live[:, None]
    history = torch.where(valid[..., None], history, -1)
    tail = upper[:, None] * ratio + offsets
    tail = torch.where(live[:, None] & (tail <= positions[:, None]), tail, -1)
    candidates = torch.cat((history.flatten(1), tail), -1).int()
    valid = candidates >= 0
    destinations = torch.where(
        valid,
        valid.long().cumsum(-1) - 1,
        valid.sum(-1, keepdim=True) + (~valid).long().cumsum(-1) - 1,
    )
    return torch.empty_like(candidates).scatter(-1, destinations, candidates)


def _select_groups(logits, upper, budget):
    columns = torch.arange(logits.shape[1], device=logits.device)
    scores = logits.masked_fill(columns[None] >= upper[:, None], -torch.inf)
    count = min(budget, logits.shape[1])
    values, indices = scores.topk(count, dim=-1)
    sentinel = torch.iinfo(torch.int32).max
    indices = torch.where(values != -torch.inf, indices, sentinel).int()
    indices = indices.sort(dim=-1).values
    indices.masked_fill_(indices == sentinel, -1)
    return F.pad(indices, (0, budget - count), value=-1)


def prepare_indexpool_vectors(vectors, positions, rope_dim, parameters):
    rotated = _rotate_indexer(vectors, positions, rope_dim, parameters)
    quant, scales = fwht_quantize(rotated.reshape(-1, INDEX_DIM).bfloat16())
    return (quant.float() * scales[:, None]).to(torch.bfloat16).view_as(vectors)


def pool_index_keys(projection, ape, norm_weight, eps, positions, rope_dim, parameters):
    values, gates = projection.split(INDEX_DIM, dim=-1)
    probabilities = (gates.float() + ape.float()).softmax(1)
    pooled = (values.float() * probabilities).sum(1)
    pooled = F.rms_norm(pooled, (INDEX_DIM,), norm_weight.float(), eps)
    return prepare_indexpool_vectors(pooled.bfloat16(), positions, rope_dim, parameters)


def select_expand_groups(logits, positions, ratio, budget):
    if logits is None:
        # Every complete group fits in the selection budget.
        groups = torch.arange(budget, device=positions.device, dtype=torch.int32)
        groups = groups.expand(positions.numel(), -1)
    else:
        groups = _select_groups(logits, positions // ratio, budget)
    return _expand_groups(groups, positions, ratio)
