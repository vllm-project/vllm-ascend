# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import _causal_conv1d_update_kernel
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID  # type: ignore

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
    validate_data=False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Host-sync-free ``causal_conv1d_update`` for the Ascend Triton kernel.

    Signature-compatible drop-in for
    ``vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update``:
    the parameters, their order (including ``validate_data`` between
    ``null_block_id`` and ``out``) and their defaults all match, because
    ``patch_triton`` rebinds that module attribute for every caller. Unlike the
    upstream wrapper this path never syncs with the host -- no ``.item()``, no
    per-request loop -- and ``launch_pdl`` is pinned to False instead of
    re-probing the platform architecture on every call, since Ascend Triton has
    no ``tl.extra.cuda.gdc_*`` dependent-launch instructions.

    The kernel addresses the convolution state through strides, so both
    arrangements are served: the upstream contract
    ``conv_state=(cache_lines, dim, state_len)`` with ``weight=(dim, width)``
    (what every vLLM caller passes, after normalizing the cache view), and the
    dim-last ``conv_state=(cache_lines, state_len, dim)`` with
    ``weight=(width, dim)``. The layout is accepted only when it is
    unambiguous: a state/weight shape that fits both readings is resolved by
    the hidden dim, which is always much larger than the history length, and
    anything still ambiguous or unrecognized raises ``ValueError`` instead of
    computing on a guessed layout.
    """
    if validate_data:
        assert null_block_id is not None
        assert x.stride(1) == 1
    if isinstance(activation, bool):
        activation = "silu" if activation else None
    elif activation is not None:
        assert activation in ["silu", "swish"]

    original_x_dtype = x.dtype
    x = x.to(conv_state.dtype)
    if out is None:
        out = x
    else:
        if out.shape != x.shape:
            raise ValueError(
                f"causal_conv1d_update_npu: `out` shape {tuple(out.shape)} must match `x` shape {tuple(x.shape)}."
            )
        if out.dtype != original_x_dtype or out.device != x.device:
            raise ValueError("causal_conv1d_update_npu: `out` must have the same dtype and device as the input `x`.")

    unsqueeze = query_start_loc is None and x.dim() == 2
    if unsqueeze:
        # make (batch, dim, seqlen) with seqlen == 1
        x = x.unsqueeze(-1)
        out = out.unsqueeze(-1)

    if x.dim() not in (2, 3):
        raise ValueError(
            "causal_conv1d_update_npu: x must be (batch, dim), (batch, dim, seqlen)"
            f" or (num_tokens, dim), got {tuple(x.shape)}"
        )
    if query_start_loc is not None:
        if x.dim() != 2:
            raise ValueError(f"causal_conv1d_update_npu: varlen inputs must be (num_tokens, dim), got {tuple(x.shape)}")
        if max_query_len < 1:
            raise ValueError(f"causal_conv1d_update_npu: varlen inputs need max_query_len >= 1, got {max_query_len}")
    if conv_state.dim() != 3 or weight.dim() != 2:
        raise ValueError(
            "causal_conv1d_update_npu: conv_state must be 3-D and weight must be "
            f"2-D, got {tuple(conv_state.shape)} and {tuple(weight.shape)}"
        )

    dim = x.shape[1]
    if query_start_loc is None:
        if conv_state_indices is not None:
            batch = conv_state_indices.shape[0]
        else:
            batch = x.shape[0]
        seqlen = x.shape[2]
        stride_x_seq, stride_x_dim, stride_x_token = x.stride()
        stride_o_seq, stride_o_dim, stride_o_token = out.stride()
    else:
        if conv_state_indices is None:
            raise ValueError("causal_conv1d_update_npu: query_start_loc requires conv_state_indices")
        batch = conv_state_indices.shape[0]
        seqlen = max_query_len
        # x (num_tokens, dim): token-major
        stride_x_token, stride_x_dim = x.stride()
        stride_x_seq = 0
        stride_o_token, stride_o_dim = out.stride()
        stride_o_seq = 0

    # Resolve the state layout BEFORE deriving the history length. A dim-first
    # state carries `dim` on axis 1 and pairs with a (dim, width) weight; a
    # dim-last state carries it on axis 2 and pairs with a (width, dim) weight.
    num_cache_lines, state_axis_1, state_axis_2 = conv_state.shape
    weight_axis_0, weight_axis_1 = weight.shape
    dim_first = state_axis_1 == dim and weight_axis_0 == dim
    dim_last = state_axis_2 == dim and weight_axis_1 == dim
    if dim_first and dim_last:
        # Only `state_len == width` leaves both readings shape-consistent. The
        # hidden dim is the large axis (typically >= 256) while the history
        # length and the kernel width are tiny (<= 7), so it breaks the tie;
        # equal axes stay ambiguous and fail loudly below.
        if state_axis_1 == state_axis_2:
            raise ValueError(
                "causal_conv1d_update_npu: ambiguous conv_state layout "
                f"{tuple(conv_state.shape)} with weight {tuple(weight.shape)}; "
                "pass the dim-first (cache_lines, dim, state_len) view that the "
                "vLLM callers normalize to"
            )
        dim_first = state_axis_1 > state_axis_2
    elif not dim_first and not dim_last:
        raise ValueError(
            "causal_conv1d_update_npu: unrecognized conv_state layout "
            f"{tuple(conv_state.shape)} for dim={dim} and weight "
            f"{tuple(weight.shape)}"
        )

    width = weight_axis_1 if dim_first else weight_axis_0
    if not 2 <= width <= 7:
        raise ValueError(f"causal_conv1d_update_npu: supports widths 2 to 7, got {width}")
    state_len = state_axis_2 if dim_first else state_axis_1
    if state_len < width - 1:
        raise ValueError(
            f"causal_conv1d_update_npu: conv_state history length {state_len} is shorter than width - 1 = {width - 1}"
        )
    if dim_first:
        # (cache_lines, dim, state_len) with (dim, width) weights
        stride_w_dim, stride_w_width = weight.stride()
        stride_istate_seq, stride_istate_dim, stride_istate_token = conv_state.stride()
    else:
        # (cache_lines, state_len, dim) with (width, dim) weights
        stride_w_dim, stride_w_width = weight.stride(1), weight.stride(0)
        stride_istate_seq, stride_istate_token, stride_istate_dim = conv_state.stride()

    if validate_data:
        if conv_state_indices is None:
            assert conv_state.shape[0] >= batch
        else:
            assert batch == conv_state_indices.shape[0]
        assert num_cache_lines >= batch
        # the strided weight load must walk the feature axis with stride 1
        if dim_first:
            assert weight.stride(1) == 1
        else:
            assert weight.stride(0) == 1

    if num_accepted_tokens is not None:
        state_len = width - 1 + (seqlen - 1)  # effective state_len needed
    else:
        state_len = width - 1
    np2_statelen = triton.next_power_of_2(state_len)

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
        conv_state_indices.stride(0) if conv_state_indices is not None else 0,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        null_block_id,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ("silu", "swish"),
        IS_VARLEN=query_start_loc is not None,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        NP2_STATELEN=np2_statelen,
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_N=256,
        launch_pdl=False,
    )
    if unsqueeze:
        out = out.squeeze(-1)
    return out.to(original_x_dtype)
