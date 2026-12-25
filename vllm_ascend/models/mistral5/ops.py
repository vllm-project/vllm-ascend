# SPDX-License-Identifier: Apache-2.0
"""Tensor operations for the Nano BF16 reference path."""

import torch
import torch.nn.functional as F
import torch_npu
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequantize_mxfp4_e8m0
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.kda.conv_state import copy_conv_state
from vllm_ascend.ops.triton.kda.fused_recurrent_kda import fused_recurrent_gated_delta_rule_fwd_kernel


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


def _normalize(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def gdp_decode(q, k, v, log_decay, beta, state):
    """One token per request. State is [requests, heads, value_dim, key_dim]."""
    state = state * log_decay.exp()[..., None, None]
    for step in range(k.size(2)):
        key = _normalize(k[:, :, step])
        prediction = (state * key.unsqueeze(-2)).sum(-1)
        error = (v[:, :, step].float() - prediction) * beta[:, :, step, None]
        state = state + error.unsqueeze(-1) * key.unsqueeze(-2)
    output = (state * _normalize(q).unsqueeze(-2)).sum(-1) * (q.size(-1) ** -0.5)
    return output.to(q.dtype), state


def verify_gdp_window(q, k, v, decay, beta, state, width):
    """Advance all Householder steps, saving only complete token states."""
    rows, heads, value_dim, key_dim = state.shape
    n = rows * width
    steps = k.size(1) // n
    # Each private window starts in its first snapshot. Slot zero skips
    # intermediate stores, so only full token states can be committed.
    ids = torch.arange(1, n + 1, dtype=torch.int32, device=q.device)
    slots = F.pad(ids[:, None], (steps - 1, 0)).view(rows, -1)
    snapshots = state.new_empty((n + 1, *state.shape[1:]))
    snapshots[1::width].copy_(state)
    offsets = torch.arange(rows + 1, dtype=torch.int32, device=q.device) * (width * steps)
    output = torch.empty(v.shape, dtype=torch.float32, device=q.device)
    tile = 16
    fused_recurrent_gated_delta_rule_fwd_kernel[(1, (value_dim + tile - 1) // tile, rows * heads)](
        q=_normalize(q),
        k=_normalize(k.contiguous()),
        v=v.contiguous(),
        g=decay,
        beta=beta.contiguous(),
        o=output,
        h0=snapshots,
        ht=snapshots,
        cu_seqlens=offsets,
        ssm_state_indices=slots,
        num_accepted_tokens=torch.full_like(offsets[:-1], steps),
        scale=1.0,
        N=rows,
        T=n * steps,
        B=1,
        H=heads,
        HV=heads,
        K=key_dim,
        V=value_dim,
        BK=key_dim,
        BV=tile,
        stride_init_state_token=snapshots.stride(0),
        stride_final_state_token=snapshots.stride(0),
        stride_indices_seq=slots.stride(0),
        stride_indices_tok=1,
        IS_BETA_HEADWISE=False,
        USE_QK_L2NORM_IN_KERNEL=False,
        INPLACE_FINAL_STATE=True,
        IS_KDA=False,
        num_warps=1,
        num_stages=1,
    )
    # Nano scales the last readout after the FP32 reduction.
    return (output[0, steps - 1 :: steps] * (key_dim**-0.5)).to(q.dtype), snapshots[1:]


def read_gdp_states(conv_cache, state_cache, slots, offsets):
    """Gather active GDP pages with convolution history in time-major order."""
    n = slots.numel()
    indices = torch.empty_like(slots, dtype=torch.int32)

    def gather(cache):
        # copy_conv_state reserves the last packed index for padding.
        packed = cache.new_empty((n + 1, *cache.shape[1:]))
        copy_conv_state(cache, packed, slots, offsets, indices, write_back=False)
        return packed[:n]

    history = gather(conv_cache.transpose(1, 2))
    state = gather(state_cache.view(*state_cache.shape[:2], -1))
    return history, state.view(n, *state_cache.shape[1:])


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
    if (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] >= 64
        and ids.dtype == torch.int32
        and ids.shape == (x.shape[0], 10)
        and num_experts == 512
        and is_950()
    ):
        # row_idx_type=1 maps each grouped row to its flattened token/expert pair.
        # Keep padded pairs in expert zero, as their routing weights are zero.
        grouped, order, ends, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            ids.clamp_min(0),
            active_num=ids.numel(),
            expert_num=num_experts,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
            row_idx_type=1,
        )
        return grouped, order.long(), ends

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
