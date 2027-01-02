# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import _causal_conv1d_update_kernel
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID  # type: ignore

__all__ = ["PAD_SLOT_ID", "causal_conv1d_update_npu", "extract_last_width"]


def _conv_state_layout(conv_state: torch.Tensor, dim: int) -> tuple[int, int, int, int, int, bool]:
    """Return (num_cache_lines, state_capacity, stride_seq, stride_dim, stride_token, dim_last)."""
    if conv_state.ndim != 3:
        raise ValueError("convolution state must be 3D")
    if conv_state.shape[-1] == dim:
        # dim-last GDN layout: [blocks, history, dim]
        return (
            conv_state.shape[0],
            conv_state.shape[1],
            conv_state.stride(0),
            conv_state.stride(2),
            conv_state.stride(1),
            True,
        )
    if conv_state.shape[1] == dim:
        # upstream layout: [blocks, dim, history]
        return (
            conv_state.shape[0],
            conv_state.shape[2],
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            False,
        )
    raise ValueError(f"convolution state dim mismatch: {tuple(conv_state.shape)} vs {dim}")


def _conv_weight_layout(weight: torch.Tensor, dim: int, dim_last: bool) -> tuple[int, int, int]:
    """Return (width, stride_w_dim, stride_w_width) for dim-first or dim-last weights."""
    if weight.ndim != 2:
        raise ValueError("convolution weight must be 2D")
    if weight.shape[0] == dim and weight.shape[1] == dim:
        # Ambiguous shape; follow the state layout.
        if dim_last:
            return weight.shape[0], weight.stride(1), weight.stride(0)
        return weight.shape[1], weight.stride(0), weight.stride(1)
    if weight.shape[1] == dim:
        # dim-last GDN layout: [width, dim]
        return weight.shape[0], weight.stride(1), weight.stride(0)
    if weight.shape[0] == dim:
        # upstream layout: [dim, width]
        return weight.shape[1], weight.stride(0), weight.stride(1)
    raise ValueError(f"convolution weight dim mismatch: {tuple(weight.shape)} vs {dim}")


def causal_conv1d_update_varlen(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    num_accepted_tokens: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    null_block_id: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update convolution state using device query boundaries.

    Supports both GDN's dim-last layouts ([blocks, history, dim], [width, dim])
    and upstream Mamba2 dim-first layouts ([blocks, dim, history], [dim, width]),
    with or without speculative-decoding accepted-token counts. The input may
    contain graph-padding tokens beyond the final live boundary; the upstream
    strided Triton kernel is launched with CUDA-only PDL disabled and all
    shape/stride metadata stays on device.
    """
    if x.ndim != 2:
        raise ValueError("varlen convolution requires a 2D token-major input")
    dim = x.shape[1]
    layout = _conv_state_layout(conv_state, dim)
    num_cache_lines, state_capacity, stride_istate_seq, stride_istate_dim, stride_istate_token, dim_last = layout
    width, stride_w_dim, stride_w_width = _conv_weight_layout(weight, dim, dim_last)
    if not 2 <= width <= 7:
        raise ValueError(f"Unsupported convolution width: {width}")
    if max_query_len < 1:
        raise ValueError("max_query_len must be >= 1")
    state_len = width - 1 + (max_query_len - 1 if num_accepted_tokens is not None else 0)
    if state_capacity < state_len:
        raise ValueError(f"convolution state too short: need {state_len}, got {state_capacity}")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported convolution activation: {activation}")
    original_dtype = x.dtype
    if x.dtype != conv_state.dtype:
        x = x.to(conv_state.dtype)
    if out is None:
        out_buf = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.device != x.device:
            raise ValueError("convolution output must match the input shape and device")
        if out.dtype != original_dtype:
            raise ValueError("convolution output must have the input dtype")
        out_buf = out
    batch = conv_state_indices.numel()
    if query_start_loc.numel() != batch + 1:
        raise ValueError("convolution request boundaries must match cache indices")
    if num_accepted_tokens is not None and num_accepted_tokens.numel() != batch:
        raise ValueError("convolution accepted counts must match cache indices")
    _causal_conv1d_update_kernel[(batch, triton.cdiv(dim, 256))](
        x,
        weight,
        bias,
        conv_state,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        out_buf,
        batch,
        dim,
        max_query_len,
        state_len,
        num_cache_lines,
        0,
        x.stride(1),
        x.stride(0),
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        conv_state_indices.stride(0),
        0,
        out_buf.stride(1),
        out_buf.stride(0),
        null_block_id,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ("silu", "swish"),
        IS_VARLEN=True,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        NP2_STATELEN=triton.next_power_of_2(state_len),
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_N=256,
        PDL_SUPPORTED=False,
    )
    return out_buf if out_buf.dtype == original_dtype else out_buf.to(original_dtype)


def causal_conv1d_update_npu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = -1,
    null_block_id: int = 0,
    out: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """No-host-sync NPU Triton ``causal_conv1d_update`` for GDN decode.

    The PyTorch fallback in :mod:`vllm_ascend.ops.causal_conv1d` reads
    ``conv_state_indices``/``num_accepted_tokens`` via ``.item()`` per sequence,
    which introduces host syncs and prevents ACL graph capture for qwen3.5
    hybrid decode. This path launches the upstream Triton kernel with CUDA-only
    PDL disabled and keeps every shape/stride on device. It accepts both GDN's
    dim-last layouts and the dim-first layouts used by upstream Mamba2 callers
    (``vllm.model_executor.layers.mamba.mamba_mixer2``), and supports varlen
    decode both with and without speculative ``num_accepted_tokens``.
    """
    if isinstance(activation, bool):
        activation = "silu" if activation else None
    if query_start_loc is not None:
        if conv_state_indices is None:
            raise ValueError("query_start_loc requires conv_state_indices")
        return causal_conv1d_update_varlen(
            x,
            conv_state,
            weight,
            conv_state_indices=conv_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
            bias=bias,
            activation=activation,
            null_block_id=null_block_id,
            out=out,
        )
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported GDN convolution activation: {activation}")
    original_dtype = x.dtype
    original_shape = x.shape
    if x.dtype != conv_state.dtype:
        x = x.to(conv_state.dtype)
    if out is not None and (out.shape != original_shape or out.device != x.device):
        raise ValueError("GDN convolution output must match input shape/device")
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    if x.dim() != 3:
        raise ValueError(f"GDN convolution expects 2D/3D input, got {tuple(original_shape)}")
    batch, dim, seqlen = x.shape
    if weight.ndim != 2:
        raise ValueError("GDN convolution weight must be 2D")
    if weight.shape[0] != dim and weight.shape[1] == dim:
        weight = weight.transpose(0, 1)
    if weight.shape[0] != dim:
        raise ValueError(f"GDN convolution weight dim mismatch: {tuple(weight.shape)} vs {dim}")
    width = weight.shape[1]
    if not 2 <= width <= 7:
        raise ValueError(f"Unsupported GDN convolution width: {width}")
    if conv_state.ndim != 3:
        raise ValueError("GDN convolution state must be 3D")
    if conv_state.shape[-1] == dim:
        # dim-last GDN layout: [blocks, history, dim]
        num_cache_lines = conv_state.shape[0]
        state_capacity = conv_state.shape[1]
        stride_istate_seq = conv_state.stride(0)
        stride_istate_dim = conv_state.stride(2)
        stride_istate_token = conv_state.stride(1)
    elif conv_state.shape[1] == dim:
        # upstream layout: [blocks, dim, history]
        num_cache_lines = conv_state.shape[0]
        state_capacity = conv_state.shape[2]
        stride_istate_seq = conv_state.stride(0)
        stride_istate_dim = conv_state.stride(1)
        stride_istate_token = conv_state.stride(2)
    else:
        raise ValueError(f"GDN convolution state dim mismatch: {tuple(conv_state.shape)} vs {dim}")
    state_len = width - 1 + (seqlen - 1 if num_accepted_tokens is not None else 0)
    if state_capacity < state_len:
        raise ValueError(f"GDN convolution state too short: need {state_len}, got {state_capacity}")
    if out is None:
        out_buf = torch.empty_like(x)
        provided_out = None
    elif out.dtype == x.dtype:
        out_buf = out.unsqueeze(-1) if unsqueeze else out
        provided_out = out
    else:
        out_buf = torch.empty_like(x)
        provided_out = out
    stride_x_seq, stride_x_dim, stride_x_token = x.stride()
    stride_o_seq, stride_o_dim, stride_o_token = out_buf.stride()
    stride_w_dim, stride_w_width = weight.stride()
    stride_state_indices = conv_state_indices.stride(0) if conv_state_indices is not None else 0
    _causal_conv1d_update_kernel[(batch, triton.cdiv(dim, 256))](
        x,
        weight,
        bias,
        conv_state,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        out_buf,
        batch,
        dim,
        seqlen,
        state_len,
        num_cache_lines,
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        stride_state_indices,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        null_block_id,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ("silu", "swish"),
        IS_VARLEN=False,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        NP2_STATELEN=triton.next_power_of_2(state_len),
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_N=256,
        PDL_SUPPORTED=False,
    )
    if provided_out is not None and out_buf is not provided_out:
        provided_out.copy_(out_buf.squeeze(-1).to(provided_out.dtype) if unsqueeze else out_buf.to(provided_out.dtype))
    result = provided_out if provided_out is not None else out_buf
    if unsqueeze:
        result = result.squeeze(-1)
    return result if result.dtype == original_dtype else result.to(original_dtype)


def extract_last_width(x, start_loc, width):
    end_loc = start_loc[1:]
    offsets = torch.arange(width, device=x.device)
    indices = end_loc.unsqueeze(1) - width + offsets.unsqueeze(0)  # (num_seqs, width)

    return x[:, indices].permute(1, 0, 2)
