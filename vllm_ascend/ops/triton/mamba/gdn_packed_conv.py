# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["x_token_stride"])
def _causal_conv1d_update_qkv_kernel(
    x_ptr,
    state_ptr,
    weight_ptr,
    bias_ptr,
    slots_ptr,
    accepted_ptr,
    starts_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    num_slots,
    STATE_SLOT_STRIDE: tl.constexpr,
    STATE_TOKEN_STRIDE: tl.constexpr,
    STATE_TOKENS: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    MAX_QUERY_LEN: tl.constexpr,
    IS_SPEC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK: tl.constexpr,
    x_token_stride,
):
    request = tl.program_id(0)
    tile = tl.program_id(1)
    slot = tl.load(slots_ptr + request)
    start = tl.load(starts_ptr + request)
    end = tl.load(starts_ptr + request + 1)
    if slot <= 0 or slot >= num_slots or start >= end:
        return

    dim: tl.constexpr = 2 * KEY_DIM + VALUE_DIM
    key_tiles: tl.constexpr = KEY_DIM // BLOCK
    channels = tile * BLOCK + tl.arange(0, BLOCK)
    state = state_ptr + slot.to(tl.int64) * STATE_SLOT_STRIDE + channels

    cursor = 0
    if IS_SPEC:
        accepted = tl.load(accepted_ptr + request)
        cursor = tl.minimum(tl.maximum(accepted - 1, 0), STATE_TOKENS - 3)
    h0 = tl.load(state + cursor * STATE_TOKEN_STRIDE).to(tl.float32)
    h1 = tl.load(state + (cursor + 1) * STATE_TOKEN_STRIDE).to(tl.float32)
    h2 = tl.load(state + (cursor + 2) * STATE_TOKEN_STRIDE).to(tl.float32)
    w0 = tl.load(weight_ptr + channels).to(tl.float32)
    w1 = tl.load(weight_ptr + dim + channels).to(tl.float32)
    w2 = tl.load(weight_ptr + 2 * dim + channels).to(tl.float32)
    w3 = tl.load(weight_ptr + 3 * dim + channels).to(tl.float32)
    bias = tl.full((BLOCK,), 0, tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + channels).to(tl.float32)

    # Preserve the last two inputs so the next call can select history by
    # the number of accepted drafts, and append this call's raw proposals.
    if IS_SPEC:
        tl.debug_barrier()
        tl.store(state, h1)
        tl.store(state + STATE_TOKEN_STRIDE, h2)

    for step in tl.static_range(MAX_QUERY_LEN):
        token = start + step
        if token < end:
            x = tl.load(x_ptr + token.to(tl.int64) * x_token_stride + channels).to(tl.float32)
            conv = bias + h0 * w0 + h1 * w1 + h2 * w2 + x * w3
            if SILU:
                conv = conv * tl.sigmoid(conv)
            if tile < key_tiles:
                tl.store(q_ptr + token.to(tl.int64) * KEY_DIM + channels, conv)
            elif tile < 2 * key_tiles:
                tl.store(k_ptr + token.to(tl.int64) * KEY_DIM + channels - KEY_DIM, conv)
            else:
                tl.store(v_ptr + token.to(tl.int64) * VALUE_DIM + channels - 2 * KEY_DIM, conv)
            if IS_SPEC:
                tl.store(state + (step + 2) * STATE_TOKEN_STRIDE, x)
            h0, h1, h2 = h1, h2, x

    if not IS_SPEC:
        tl.store(state, h0)
        tl.store(state + STATE_TOKEN_STRIDE, h1)
        tl.store(state + 2 * STATE_TOKEN_STRIDE, h2)


def causal_conv1d_update_qkv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    activation: str | None,
    conv_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Write contiguous Q/K/V from a four-tap decode convolution in one launch.

    Input token rows may have padding with contiguous channels and no overlap.
    Return None for unsupported layouts so the caller can use native UPDATE.
    Null cache blocks and tokens beyond the live query ranges are left alone.
    """
    block = 256
    dim = 2 * key_dim + value_dim
    speculative = num_accepted_tokens is not None
    batch = conv_state_indices.numel()
    if not (
        x.ndim == 2
        and x.shape[1] == dim
        and x.shape[0] > 1
        and x.stride(1) == 1
        and x.stride(0) >= dim
        and x.dtype == torch.bfloat16
        and weight.shape == (4, dim)
        and weight.dtype == x.dtype
        and weight.is_contiguous()
        and conv_state.ndim == 3
        and conv_state.shape[2] == dim
        and conv_state.stride(2) == 1
        and conv_state.stride(1) >= dim
        and conv_state.stride(0) >= conv_state.shape[1] * conv_state.stride(1)
        and conv_state.dtype == x.dtype
        and key_dim > 0
        and value_dim > 0
        and head_k_dim > 0
        and head_v_dim > 0
        and key_dim % block == value_dim % block == 0
        and key_dim % head_k_dim == value_dim % head_v_dim == 0
        and 1 <= max_query_len <= (4 if speculative else 1)
        and conv_state.shape[1] >= max_query_len + 2
        and batch > 0
        and conv_state_indices.is_contiguous()
        and query_start_loc.numel() == batch + 1
        and query_start_loc.is_contiguous()
        and (not speculative or (num_accepted_tokens.numel() == batch and num_accepted_tokens.is_contiguous()))
        and (bias is None or (bias.shape == (dim,) and bias.is_contiguous()))
        and activation in (None, "silu", "swish")
    ):
        return None

    tokens = x.shape[0]
    q = x.new_empty((1, tokens, key_dim // head_k_dim, head_k_dim))
    k = torch.empty_like(q)
    v = x.new_empty((1, tokens, value_dim // head_v_dim, head_v_dim))
    _causal_conv1d_update_qkv_kernel[(batch, dim // block)](
        x,
        conv_state,
        weight,
        bias,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        q,
        k,
        v,
        conv_state.shape[0],
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.shape[1],
        key_dim,
        value_dim,
        max_query_len,
        speculative,
        bias is not None,
        activation is not None,
        block,
        x_token_stride=x.stride(0),
    )
    return q, k, v
