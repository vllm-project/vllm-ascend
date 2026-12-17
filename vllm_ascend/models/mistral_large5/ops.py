# SPDX-License-Identifier: Apache-2.0
"""Tensor operations for the Nano BF16 reference path."""

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequantize_mxfp4_e8m0
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.ops.triton.kda.conv_state import copy_conv_state


def routed_clamped_relu2(x, limit):
    # Match vLLM's CLAMPED_RELU2_NO_MUL rounding point for routed experts.
    clamped = (limit * torch.tanh(x.float() / limit)).to(x.dtype)
    return F.relu(clamped).square()


def causal_conv(x, history, weight):
    """Filter real tokens before expanding the Householder steps."""
    inputs = torch.cat((history.T, x))
    width = weight.size(1)
    windows = inputs.unfold(0, width, 1)
    output = (windows.float() * weight.float()).sum(-1)
    return F.silu(output).to(x.dtype), inputs[1 - width :].T


def batch_causal_conv(x, history, weight, num_decodes, prefill_offsets):
    """Update raw token history. Prefill offsets are relative to the prefill suffix."""
    output = torch.empty_like(x)
    if num_decodes:
        inputs = torch.cat((history[:num_decodes], x[:num_decodes, :, None]), dim=-1)
        values = (inputs.float() * weight.float()).sum(-1)
        output[:num_decodes] = F.silu(values)
        history[:num_decodes].copy_(inputs[..., 1:])
    for row, (start, end) in enumerate(zip(prefill_offsets, prefill_offsets[1:]), start=num_decodes):
        span = slice(num_decodes + start, num_decodes + end)
        values, tail = causal_conv(x[span], history[row], weight)
        output[span] = values
        history[row].copy_(tail)
    return output


def gdp_decode(q, k, v, log_decay, beta, state):
    """One token per request. State is [requests, heads, value_dim, key_dim]."""

    def normalize(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    state = state * log_decay.exp()[..., None, None]
    for step in range(k.size(2)):
        key = normalize(k[:, :, step])
        prediction = (state * key.unsqueeze(-2)).sum(-1)
        error = (v[:, :, step].float() - prediction) * beta[:, :, step, None]
        state = state + error.unsqueeze(-1) * key.unsqueeze(-2)
    output = (state * normalize(q).unsqueeze(-2)).sum(-1) * (q.size(-1) ** -0.5)
    return output.to(q.dtype), state


def write_decode_states(conv_cache, state_cache, history, state, slots, offsets):
    """Skip zero-length graph rows and the null blocks used during capture."""
    destinations = slots.masked_fill(slots == NULL_BLOCK_ID, PAD_SLOT_ID)
    # The kernel copies [request, row, channel] tiles into strided cache pages.
    # Writeback only reads the request rows and ignores packed_indices.
    copy_conv_state(
        conv_cache.transpose(1, 2), history.transpose(1, 2).contiguous(), destinations, offsets, slots, write_back=True
    )
    copy_conv_state(
        state_cache.view(*state_cache.shape[:2], -1), state.flatten(2), destinations, offsets, slots, write_back=True
    )


def copy_expert_shard(tensor, projection, rank, tp_size):
    """Keep only this rank's packed rows (W1) or MX groups (W2)."""
    if projection not in ("w1", "w2"):
        raise ValueError(f"Unexpected Nano expert projection {projection}")
    if tensor.ndim != 2 or tensor.dtype != torch.uint8:
        raise ValueError("Expected a packed MXFP4 weight or E8M0 scale matrix")
    dim = 0 if projection == "w1" else 1
    if tensor.size(dim) % tp_size:
        raise ValueError("TP split crosses an MXFP4 scale group")
    # The checkpoint iterator may reuse its buffer before the matching tensor arrives.
    return tensor.chunk(tp_size, dim)[rank].to("cpu", copy=True, memory_format=torch.contiguous_format)


def dequantize_expert_shard(weight, scale):
    """Each E8M0 scale covers 16 packed bytes. GMM consumes [K, N]."""
    if weight.shape != (scale.size(0), scale.size(1) * 16):
        raise ValueError("Invalid MXFP4 weight/scale geometry")
    return dequantize_mxfp4_e8m0(weight, scale, torch.bfloat16).T


def route_tokens(x, ids, num_experts):
    """Sort token/expert pairs into contiguous groups for both grouped matmuls."""
    top_k = ids.size(1)
    # Upstream marks padding with -1 and zero routing weights. Give those
    # rows a valid group so that the scatter and inverse permutation stay total.
    ids = ids.flatten().long().clamp_min(0)
    order = ids.argsort()
    counts = torch.zeros(num_experts, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    return x.index_select(0, order // top_k), order, counts.cumsum(0, dtype=torch.int64)


def combine_tokens(output, order, scores):
    restored = torch.empty_like(output).index_copy_(0, order, output)
    weighted = restored.view(*scores.shape, -1).float() * scores.unsqueeze(-1)
    return weighted.sum(1).to(output.dtype)
