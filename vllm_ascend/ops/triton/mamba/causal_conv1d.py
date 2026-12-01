# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    NULL_BLOCK_ID,
    _causal_conv1d_update_kernel,
    causal_conv1d_update,
)
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID  # type: ignore

__all__ = ["PAD_SLOT_ID", "causal_conv1d_update_npu", "extract_last_width"]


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
    null_block_id: int = NULL_BLOCK_ID,
    validate_data: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """NPU drop-in replacement for the upstream ``causal_conv1d_update``.

    The upstream wrapper assumes the mamba layout: ``conv_state`` is
    ``(cache_lines, dim, state_len)`` and ``weight`` is ``(dim, width)``.
    GDN/KDA layers keep a dim-last layout instead — ``conv_state`` is
    ``(cache_lines, state_len, dim)`` and ``weight`` is ``(width, dim)`` —
    and calling the upstream wrapper directly swaps the dim and history
    strides, silently corrupting every decode step.

    Resolve the layout from the token feature width, normalize the dim-last
    tensors into mamba orientation as stride views (no copies), and delegate
    to the upstream wrapper, which launches the Triton kernel with the
    varlen/spec-decode kwargs intact. Unknown layouts raise ``ValueError``
    instead of computing garbage.
    """
    if x.dim() == 3:
        dim = x.shape[1]
    elif x.dim() == 2:
        dim = x.shape[-1]
    else:
        raise ValueError(f"causal_conv1d_update expects 2D/3D inputs, got {x.dim()}D")
    if weight.dim() != 2 or conv_state.dim() != 3:
        raise ValueError("causal_conv1d_update expects 2D weights and 3D states")
    if weight.shape[1] == dim and weight.shape[0] != dim and conv_state.shape[2] == dim:
        # GDN/KDA dim-last layout: (width, dim) weights over
        # (cache_lines, state_len, dim) states.
        weight = weight.transpose(0, 1)
        conv_state = conv_state.transpose(1, 2)
    elif weight.shape[0] != dim or conv_state.shape[1] != dim:
        raise ValueError(
            "Unsupported causal_conv1d_update layout: "
            f"weight {tuple(weight.shape)}, conv_state {tuple(conv_state.shape)}, "
            f"x feature dim {dim}"
        )
    return causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        activation,
        conv_state_indices=conv_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        query_start_loc=query_start_loc,
        max_query_len=max_query_len,
        null_block_id=null_block_id,
        validate_data=validate_data,
        out=out,
    )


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
        launch_pdl=False,
    )
    return out


def extract_last_width(x, start_loc, width):
    end_loc = start_loc[1:]
    offsets = torch.arange(width, device=x.device)
    indices = end_loc.unsqueeze(1) - width + offsets.unsqueeze(0)  # (num_seqs, width)

    return x[:, indices].permute(1, 0, 2)
