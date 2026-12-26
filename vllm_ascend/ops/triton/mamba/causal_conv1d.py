# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import _causal_conv1d_update_kernel
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID  # type: ignore

from vllm_ascend.utils import vllm_version_is

__all__ = ["PAD_SLOT_ID", "causal_conv1d_update_npu", "extract_last_width"]


def causal_conv1d_update_varlen(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    null_block_id: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update GDN's dim-last state using device query boundaries.

    The model input may contain graph-padding tokens beyond the final live
    boundary. Use the upstream strided Triton kernel, with CUDA PDL disabled,
    instead of the native convolution's padded-input path. Keep state/weight
    layouts as views: [blocks, history, dim] and [width, dim], respectively.
    """
    if x.ndim != 2 or weight.ndim != 2 or conv_state.ndim != 3:
        raise ValueError("GDN convolution requires 2D inputs/weights and 3D states")
    dim = x.shape[1]
    width = weight.shape[0]
    state_len = width - 1 + max_query_len - 1
    if weight.shape[1] != dim or conv_state.shape[2] != dim:
        raise ValueError("GDN convolution requires token-major inputs and dim-last weights/states")
    if not 2 <= width <= 6 or max_query_len < 1 or conv_state.shape[1] < state_len:
        raise ValueError("Unsupported GDN convolution width or insufficient speculative state history")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported GDN convolution activation: {activation}")
    if out is None:
        out = torch.empty_like(x)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("GDN convolution output must match the input shape, dtype and device")
    batch = conv_state_indices.numel()
    if query_start_loc.numel() != batch + 1 or num_accepted_tokens.numel() != batch:
        raise ValueError("GDN convolution request boundaries and accepted counts must match cache indices")
    pdl_keyword = "launch_pdl" if vllm_version_is("0.35.0") else "PDL_SUPPORTED"
    _causal_conv1d_update_kernel[(batch, triton.cdiv(dim, 256))](
        x,
        weight,
        bias,
        conv_state,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        out,
        batch,
        dim,
        max_query_len,
        state_len,
        conv_state.shape[0],
        0,
        x.stride(1),
        x.stride(0),
        weight.stride(1),
        weight.stride(0),
        conv_state.stride(0),
        conv_state.stride(2),
        conv_state.stride(1),
        conv_state_indices.stride(0),
        0,
        out.stride(1),
        out.stride(0),
        null_block_id,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ("silu", "swish"),
        IS_VARLEN=True,
        IS_SPEC_DECODING=True,
        NP2_STATELEN=triton.next_power_of_2(state_len),
        HAS_NULL_BLOCK=True,
        BLOCK_N=256,
        **{pdl_keyword: False},
    )
    return out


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
    PDL disabled and keeps every shape/stride on device.
    """
    if isinstance(activation, bool):
        activation = "silu" if activation else None
    if query_start_loc is not None:
        if conv_state_indices is None or num_accepted_tokens is None:
            raise ValueError("query_start_loc requires conv_state_indices and num_accepted_tokens")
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
    if not 2 <= width <= 6:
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
    pdl_keyword = "launch_pdl" if vllm_version_is("0.35.0") else "PDL_SUPPORTED"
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
        **{pdl_keyword: False},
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
