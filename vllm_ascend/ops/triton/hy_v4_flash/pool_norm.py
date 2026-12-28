# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pool norm."""

import torch
import torch.nn.functional as F
from vllm.models.hy_v4_flash.amd.indexpool_ops import gated_pool
from vllm.triton_utils import tl, triton


def pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps):
    values = F.linear(raw.float(), value_weight)
    gates = F.linear(raw.float(), gate_weight)
    return gated_pool(values, gates, ape, norm_weight, eps).to(raw.dtype)


def pooled_projection(raw, projection, ape, gamma, epsilon):
    # Keep the single FP32 value/gate projection used by decode.
    values, gates = F.linear(raw.float(), projection).chunk(2, dim=-1)
    return gated_pool(values, gates, ape, gamma, epsilon).to(raw.dtype)


def pool_norm(raw, projection, ape, gamma, epsilon):
    from vllm_ascend.models.hy_v4_flash.hy4_keypool import pool_complete_groups, supports_decode_keypool

    if supports_decode_keypool(raw, projection, ape, gamma):
        wk, gate = projection.chunk(2, dim=0)
        return pool_complete_groups(raw, wk, gate, ape, gamma=gamma, eps=epsilon)
    return pooled_projection(raw, projection, ape, gamma, epsilon)


@triton.jit(do_not_specialize=["rows", "epsilon"])
def _index_pool_mean_square(keys, stats, rows, epsilon, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    valid = row < rows
    key = tl.load(keys + row[:, None] * 128 + channel[None, :], valid[:, None], other=0).to(tl.float32)
    mean = tl.sum(key * key, axis=1) * (1.0 / 128.0)
    tl.store(stats + row, mean + epsilon, valid)


def token_key_norm_inverse(keys, epsilon):
    rows = keys.shape[0]
    stats = torch.empty(rows, dtype=torch.float32, device=keys.device)
    tile = 16
    _index_pool_mean_square[(triton.cdiv(rows, tile),)](keys, stats, rows, epsilon, tile, enable_fp_fusion=False)
    return stats.rsqrt()


def pool_with_inverse_norm(values, probabilities, epsilon):
    # Match the four-lane CANN reduction before computing the inverse RMS.
    p0, p1, p2, p3 = (values * probabilities).unbind(1)
    pooled = (p0 + p2) + (p1 + p3)
    return pooled, token_key_norm_inverse(pooled, epsilon)
