#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ruff: noqa: E501
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2

from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, init_device_properties_triton

from .chunk_delta_h import chunk_gated_delta_rule_fwd_h_kda
from .cumsum import chunk_local_cumsum
from .fused_recurrent_kda import fused_recurrent_gated_delta_rule_fwd_kernel
from .gate import DEFAULT_KDA_LOWER_BOUND, apply_kda_gate
from .l2norm import l2norm_fwd
from .solve_tril import solve_tril_kda
from .utils import FLA_CHUNK_SIZE, prepare_chunk_indices

BT_LIST_AUTOTUNE = [32, 64, 128]
NUM_WARPS_AUTOTUNE = [4, 8, 16, 32]
RCP_LN2 = 1.4426950408889634
# Upper bound on the V tile size for fused_recurrent_kda on Ascend UB.
# Each [BV, BK] fp32 state tile uses 4 * BV * BK bytes; leaving 6x headroom
# (ub_bytes // 24 elements) keeps double-buffered (multibuffer=True) state
# updates and temporaries safely within 192 KB UB (BV=64 at BK=128, BV=32 at BK=256).
_RECURRENT_KDA_MAX_BV = 64
_RECURRENT_KDA_UB_BYTES_PER_STATE_ELEM = 24


def _prev_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _select_recurrent_kda_bv(k_dim: int, v_dim: int, ub_bytes: int) -> int:
    bk = next_power_of_2(k_dim)
    max_bv_by_ub = _prev_power_of_2(max(1, (ub_bytes // _RECURRENT_KDA_UB_BYTES_PER_STATE_ELEM) // bk))
    return min(next_power_of_2(v_dim), max_bv_by_ub, _RECURRENT_KDA_MAX_BV)


# The multi-row kernel is used only up to this feature width.
_NORM_MULTIROW_MAX_FEATURES = 512
# Flattened token/head rows: smaller batches use smaller tiles to launch
# more programs, while prefill keeps the original 32-row tile.
_KIMI_NORM_SMALL_BATCH_MAX_ROWS = 256
_KIMI_NORM_MEDIUM_BATCH_MAX_ROWS = 768
_KIMI_NORM_SMALL_BATCH_TILE_ROWS = 4
_KIMI_NORM_MEDIUM_BATCH_TILE_ROWS = 16
_NORM_MULTIROW_DEFAULT_TILE_ROWS = 32
# Packed-gate BT=32 overflows UB at D=384 on A3/A5 and D=512 on A3.
_KIMI_NORM_WIDE_FEATURE_THRESHOLD = 256
_KIMI_NORM_WIDE_FEATURE_TILE_ROWS = 16


def _shares_storage(tensor: torch.Tensor, others: tuple[torch.Tensor | None, ...]) -> bool:
    if tensor.numel() == 0:
        return False
    target_ptr = tensor.untyped_storage().data_ptr()
    return any(
        other is not None and other.numel() > 0 and other.untyped_storage().data_ptr() == target_ptr for other in others
    )


def fused_recurrent_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    out: torch.Tensor | None = None,
    a_log: torch.Tensor | None = None,
    g_bias: torch.Tensor | None = None,
    compute_gate: bool = False,
    sigmoid_beta: bool = False,
    lower_bound: float = DEFAULT_KDA_LOWER_BOUND,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    total_tokens = T if cu_seqlens is not None else B * T

    can_write_out_directly = (
        out is not None
        and out.is_contiguous()
        and out.shape == v.shape
        and out.dtype == v.dtype
        and out.device == v.device
        and not _shares_storage(out, (q, k, v, g, beta, initial_state, a_log, g_bias))
    )
    o = out if can_write_out_directly else torch.empty_like(v)

    can_reuse_initial_state = (
        inplace_final_state
        and initial_state is not None
        and (ssm_state_indices is not None or initial_state.shape[0] >= total_tokens)
    )
    if can_reuse_initial_state:
        final_state = initial_state
    else:
        state_dtype = initial_state.dtype if initial_state is not None else torch.float32
        final_state = q.new_empty(total_tokens, HV, V, K, dtype=state_dtype)
        inplace_final_state = False

    if N == 0 or T == 0:
        return o, final_state

    init_device_properties_triton()
    BK = next_power_of_2(K)
    BV = _select_recurrent_kda_bv(K, V, get_ub_size_bytes())
    NK, NV = cdiv(K, BK), cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    stride_init_state_token = 0 if initial_state is None else initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        # 1D ssm_state_indices holds one slot per sequence; keep token stride 0 so
        # multi-token sequences update their own slot rather than reading OOB.
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 0
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=float(scale),
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        IS_KDA=True,
        a_log=a_log,
        g_bias=g_bias,
        lower_bound=float(lower_bound),
        COMPUTE_GATE=compute_gate,
        SIGMOID_BETA=sigmoid_beta,
        multibuffer=True,
    )

    return o, final_state


def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.LongTensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    sigmoid_beta: bool = False,
    a_log: torch.Tensor | None = None,
    g_bias: torch.Tensor | None = None,
    compute_gate: bool = False,
    lower_bound: float | None = -5.0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
            f"Please flatten variable-length inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5

    a_log_arg: torch.Tensor | None = None
    g_bias_arg: torch.Tensor | None = None
    resolved_lower_bound = DEFAULT_KDA_LOWER_BOUND if lower_bound is None else float(lower_bound)
    if compute_gate:
        if a_log is None:
            raise ValueError("compute_gate requires a_log.")
        heads = a_log.numel()
        hv = v.shape[2]
        k_dim = k.shape[-1]
        if g.shape[-2] != heads or g.shape[-2] != hv:
            raise ValueError(
                f"KDA gate head dim mismatch: raw_g shape {tuple(g.shape)} vs A_log numel {heads} and v heads {hv}."
            )
        if g.shape[-1] != k_dim:
            raise ValueError(f"KDA gate feature dim mismatch: raw_g last dim {g.shape[-1]} vs key dim {k_dim}.")
        a_log_arg = a_log if a_log.device == g.device else a_log.to(device=g.device)
        a_log_arg = a_log_arg.reshape(-1).contiguous()
        if g_bias is not None:
            expected_bias = heads * k_dim
            if g_bias.numel() != expected_bias:
                raise ValueError(
                    f"KDA gate bias size mismatch: expected {expected_bias} elements, got {g_bias.numel()}."
                )
            g_bias_arg = g_bias if g_bias.device == g.device else g_bias.to(device=g.device)
            g_bias_arg = g_bias_arg.reshape(heads, k_dim).contiguous()

    o, final_state = fused_recurrent_kda_fwd(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=inplace_final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        out=out,
        a_log=a_log_arg,
        g_bias=g_bias_arg,
        compute_gate=compute_gate,
        sigmoid_beta=sigmoid_beta,
        lower_bound=resolved_lower_bound,
    )
    if out is not None and o is not out:
        out.copy_(o)
        return out, final_state
    return o, final_state


@triton.heuristics(
    {
        "STORE_RESIDUAL_OUT": lambda args: args["residual_out"] is not None,
        "HAS_RESIDUAL": lambda args: args["residual"] is not None,
        "HAS_WEIGHT": lambda args: args["w"] is not None,
        "HAS_BIAS": lambda args: args["b"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "Y_ROWS", "eps", "G_ROW_STRIDE", "G_COL_STRIDE"])
def layer_norm_gated_fwd_kernel(
    x,  # pointer to the input
    g,  # pointer to the gate
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    residual,  # pointer to the residual
    residual_out,  # pointer to the residual
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    token_indices,  # optional source token for each output token
    eps,  # epsilon to avoid division by zero
    T,  # number of rows in x
    Y_ROWS,  # output capacity, including zero padding
    G_ROW_STRIDE,
    G_COL_STRIDE,
    D: tl.constexpr,  # number of columns in x
    H: tl.constexpr,  # number of heads per token
    PAD_OUTPUT: tl.constexpr,
    PACKED_GATE: tl.constexpr,
    STRIDED_GATE: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)

    o_d = tl.arange(0, BD)
    m_d = o_d < D

    rows = i_t * BT + tl.arange(0, BT)
    out_rows = rows
    if token_indices is not None:
        # Map whole tokens, keeping the head offset. Row T is masked by the regular padding path.
        num_tokens = T // H
        tokens = tl.load(token_indices + rows // H, rows < Y_ROWS, other=num_tokens).to(tl.int32)
        tokens = tl.where(tokens < 0, tokens + num_tokens, tokens)
        rows = tl.where((tokens >= 0) & (tokens < num_tokens), tokens * H + rows % H, T)
    mask = (rows[:, None] < T) & m_d[None, :]
    offsets = rows[:, None] * D + o_d[None, :]
    b_x = tl.load(x + offsets, mask, other=0).to(tl.float32)
    if HAS_RESIDUAL:
        p_res = tl.make_block_ptr(residual, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        b_x += tl.load(p_res, boundary_check=(0, 1)).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        p_res_out = tl.make_block_ptr(residual_out, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        tl.store(p_res_out, b_x.to(p_res_out.dtype.element_ty), boundary_check=(0, 1))
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=1) / D
        p_mean = tl.make_block_ptr(mean, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_mean, b_mean.to(p_mean.dtype.element_ty), boundary_check=(0,))
        b_xbar = tl.where(m_d[None, :], b_x - b_mean[:, None], 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    else:
        b_xbar = tl.where(m_d[None, :], b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)

    if STORE_RSTD:
        p_rstd = tl.make_block_ptr(rstd, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), boundary_check=(0,))

    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
    b_x_hat = (b_x - b_mean[:, None]) * b_rstd[:, None] if not IS_RMS_NORM else b_x * b_rstd[:, None]
    b_y = b_x_hat * b_w[None, :] if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b[None, :]

    # swish/sigmoid output gate
    if PACKED_GATE:
        beta_width = H
        gate_width = H * D
        packed_row_width = beta_width + gate_width + gate_width
        g_rows = (rows // H) * packed_row_width + (rows % H) * D
        g_offsets = g_rows[:, None] + o_d[None, :]
    elif STRIDED_GATE:
        g_offsets = rows[:, None] * G_ROW_STRIDE + o_d[None, :] * G_COL_STRIDE
    else:
        g_offsets = offsets
    b_g = tl.load(g + g_offsets, mask, other=0).to(tl.float32)
    if ACTIVATION == "swish" or ACTIVATION == "silu":
        b_y = b_y * b_g * tl.sigmoid(b_g)
    elif ACTIVATION == "sigmoid":
        b_y = b_y * tl.sigmoid(b_g)

    if PAD_OUTPUT or token_indices is not None:
        # Input/gate loads stop at T; padded output rows must still be written.
        # Select zero explicitly so NaN weights/bias cannot contaminate padding.
        b_y = tl.where(rows[:, None] < T, b_y, 0.0)
        output_mask = (out_rows[:, None] < Y_ROWS) & m_d[None, :]
        output_offsets = out_rows[:, None] * D + o_d[None, :]
        tl.store(y + output_offsets, b_y.to(y.dtype.element_ty), output_mask)
    else:
        tl.store(y + offsets, b_y.to(y.dtype.element_ty), mask)


@triton.heuristics(
    {
        "STORE_RESIDUAL_OUT": lambda args: args["residual_out"] is not None,
        "HAS_RESIDUAL": lambda args: args["residual"] is not None,
        "HAS_WEIGHT": lambda args: args["w"] is not None,
        "HAS_BIAS": lambda args: args["b"] is not None,
    }
)
@triton.jit(do_not_specialize=["G_ROW_STRIDE", "G_COL_STRIDE"])
def layer_norm_gated_fwd_kernel1(
    x,  # pointer to the input
    g,  # pointer to the gate
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    residual,  # pointer to the residual
    residual_out,  # pointer to the residual
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps,  # epsilon to avoid division by zero
    G_ROW_STRIDE,
    G_COL_STRIDE,
    D: tl.constexpr,  # number of columns in x
    STRIDED_GATE: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    if STRIDED_GATE:
        g += i_t * G_ROW_STRIDE
    else:
        g += i_t * D
    if HAS_RESIDUAL:
        residual += i_t * D
    if STORE_RESIDUAL_OUT:
        residual_out += i_t * D

    o_d = tl.arange(0, BD)
    m_d = o_d < D
    b_x = tl.load(x + o_d, mask=m_d, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        b_x += tl.load(residual + o_d, mask=m_d, other=0.0).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        tl.store(residual_out + o_d, b_x, mask=m_d)
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=0) / D
        tl.store(mean + i_t, b_mean)
        b_xbar = tl.where(m_d, b_x - b_mean, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    else:
        b_xbar = tl.where(m_d, b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)
    if rstd is not None:
        tl.store(rstd + i_t, b_rstd)

    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
    b_x_hat = (b_x - b_mean) * b_rstd if not IS_RMS_NORM else b_x * b_rstd
    b_y = b_x_hat * b_w if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b

    # swish/sigmoid output gate
    if STRIDED_GATE:
        b_g = tl.load(g + o_d * G_COL_STRIDE, mask=m_d, other=0.0).to(tl.float32)
    else:
        b_g = tl.load(g + o_d, mask=m_d, other=0.0).to(tl.float32)
    if ACTIVATION == "swish" or ACTIVATION == "silu":
        b_y = b_y * b_g * tl.sigmoid(b_g)
    elif ACTIVATION == "sigmoid":
        b_y = b_y * tl.sigmoid(b_g)

    # Write output
    tl.store(y + o_d, b_y, mask=m_d)


def layer_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
    return_stats: bool = True,
):
    if residual is not None:
        residual_dtype = residual.dtype
    T, D = x.shape
    if residual is not None:
        assert residual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)
    # allocate output
    y = x if out_dtype is None else torch.empty_like(x, dtype=out_dtype)
    if residual is not None or (residual_dtype is not None and residual_dtype != x.dtype):
        residual_out = torch.empty(T, D, device=x.device, dtype=residual_dtype)
    else:
        residual_out = None
    mean = torch.empty((T,), dtype=torch.float, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((T,), dtype=torch.float, device=x.device) if return_stats else None
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    strided_gate = g.stride() != (D, 1)

    if D <= _NORM_MULTIROW_MAX_FEATURES:
        BT = min(_NORM_MULTIROW_DEFAULT_TILE_ROWS, next_power_of_2(max(1, T)))
        layer_norm_gated_fwd_kernel[(cdiv(T, BT),)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            token_indices=None,
            eps=eps,
            T=T,
            Y_ROWS=T,
            G_ROW_STRIDE=g.stride(0),
            G_COL_STRIDE=g.stride(1),
            D=D,
            H=1,
            PAD_OUTPUT=False,
            PACKED_GATE=False,
            STRIDED_GATE=strided_gate,
            STORE_RSTD=return_stats,
            BD=BD,
            BT=BT,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            num_warps=4,
        )
    else:
        layer_norm_gated_fwd_kernel1[(T,)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            G_ROW_STRIDE=g.stride(0),
            G_COL_STRIDE=g.stride(1),
            D=D,
            STRIDED_GATE=strided_gate,
            BD=BD,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            num_warps=4,
        )
    # residual_out is None if residual is None and residual_dtype == input_dtype
    return y, mean, rstd, residual_out if residual_out is not None else x


def _packed_bfg_row_width(num_heads: int, head_dim: int) -> int:
    # One beta value per head, followed by raw and output gate vectors.
    gate_width = num_heads * head_dim
    return num_heads + gate_width + gate_width


def rms_norm_gated(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    residual: torch.Tensor | None = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
    *,
    token_indices: torch.Tensor | None = None,
):
    """Apply gated RMSNorm, optionally selecting tokens or padding a caller-owned output.

    For [T,H,D] or [1,T,H,D] inputs, out may have a larger token dimension.
    Only input tokens read x/g; all extra output tokens are explicitly zero.
    token_indices selects the same rows of x and g on the token axis (-3).
    Indices must be in [-T, T) and may repeat.
    Residual and prenorm modes retain the original equal-shape contract.
    """
    x_shape_og = x.shape
    if token_indices is not None:
        if residual is not None or prenorm or out is not None:
            raise ValueError("Indexed RMSNorm requires a separate output without residual or prenorm.")
        if token_indices.ndim != 1 or token_indices.dtype not in (torch.int32, torch.int64) or x.ndim < 3:
            raise ValueError("Expected a token vector of integer indices and input shaped [..., T, H, D].")
        # Reuse PCP's persistent buffer; narrow indices in the fused kernel, without a per-layer copy.
        token_indices = token_indices.to(device=x.device).contiguous()
    padded_output = out is not None and out.shape != x.shape
    if padded_output:
        if (
            residual is not None
            or prenorm
            or x.ndim not in (3, 4)
            or (x.ndim == 4 and x.shape[0] != 1)
            or out.ndim != x.ndim
            or out.shape[:-3] != x.shape[:-3]
            or out.shape[-2:] != x.shape[-2:]
            or out.shape[-3] < x.shape[-3]
            or not out.is_contiguous()
        ):
            raise ValueError(
                "Padded norm output requires a contiguous token-extended output without residual or prenorm."
            )
    # K3 gates are views into the packed BFG projection. Flattening their
    # token/head dimensions would materialize the projection gaps each layer.
    if (
        residual is None
        and not prenorm
        and x.shape[-1] <= _NORM_MULTIROW_MAX_FEATURES
        and x.ndim in (3, 4)
        and g.ndim in (3, 4)
        and (x.ndim == 3 or x.shape[0] == 1)
        and (g.ndim == 3 or g.shape[0] == 1)
        and x.is_contiguous()
        and (
            g.is_contiguous()
            or (
                g.stride(-1) == 1
                and g.stride(-2) == x.shape[-1]
                and g.stride(-3) == _packed_bfg_row_width(x.shape[-2], x.shape[-1])
            )
        )
    ):
        if g.shape[-3:] != x.shape[-3:]:
            raise ValueError("The norm input and gate must have matching rows and features.")
        if out is not None and (out.dtype != x.dtype or out.device != x.device):
            raise ValueError("The norm output must match the input dtype and device.")
        if out is not None and not out.is_contiguous():
            raise ValueError("Direct norm output must be contiguous.")
        if weight is not None and weight.shape != (x.shape[-1],):
            raise ValueError("The norm weight must match the feature dimension.")
        if bias is not None and bias.shape != (x.shape[-1],):
            raise ValueError("The norm bias must match the feature dimension.")
        if token_indices is not None:
            out = x.new_empty((*x.shape[:-3], token_indices.numel(), *x.shape[-2:]))
        y = torch.empty_like(x) if out is None else out
        rows = x.numel() // x.shape[-1]
        output_rows = y.numel() // x.shape[-1]
        if output_rows:
            packed_gate = not g.is_contiguous()
            # Spread small decode batches over the vector cores, while keeping
            # the original per-program row count for chunked prefill.
            if rows <= _KIMI_NORM_SMALL_BATCH_MAX_ROWS:
                block_rows = _KIMI_NORM_SMALL_BATCH_TILE_ROWS
            elif rows <= _KIMI_NORM_MEDIUM_BATCH_MAX_ROWS:
                block_rows = _KIMI_NORM_MEDIUM_BATCH_TILE_ROWS
            else:
                block_rows = _NORM_MULTIROW_DEFAULT_TILE_ROWS
            if x.shape[-1] > _KIMI_NORM_WIDE_FEATURE_THRESHOLD:
                block_rows = min(block_rows, _KIMI_NORM_WIDE_FEATURE_TILE_ROWS)
            layer_norm_gated_fwd_kernel[(cdiv(output_rows, block_rows),)](
                x=x,
                g=g,
                y=y,
                w=weight,
                b=bias,
                residual=None,
                residual_out=None,
                mean=None,
                rstd=None,
                token_indices=token_indices,
                eps=eps,
                T=rows,
                Y_ROWS=output_rows,
                G_ROW_STRIDE=x.shape[-1],
                G_COL_STRIDE=1,
                D=x.shape[-1],
                H=x.shape[-2],
                PAD_OUTPUT=padded_output,
                PACKED_GATE=packed_gate,
                STRIDED_GATE=False,
                STORE_RSTD=False,
                BD=next_power_of_2(x.shape[-1]),
                BT=block_rows,
                ACTIVATION=activation,
                IS_RMS_NORM=True,
                num_warps=4,
            )
        return y
    if out is not None:
        if residual is not None or prenorm:
            raise ValueError("Direct norm output does not support residual or prenorm.")
        if out.dtype != x.dtype or out.device != x.device:
            raise ValueError("The norm output must match the input dtype and device.")
    # reshape input data into 2D tensor
    x = x.contiguous().reshape(-1, x.shape[-1])
    # Unsupported layouts may still need materialization during reshape.
    g = g.reshape(-1, g.shape[-1])
    if residual is not None:
        assert residual.shape == x_shape_og
        residual = residual.contiguous().reshape(-1, residual.shape[-1])
    residual_dtype = residual.dtype if residual is not None else (torch.float if residual_in_fp32 else None)
    y, _, _, residual_out = layer_norm_gated_fwd(
        x=x,
        g=g,
        weight=weight,
        bias=bias,
        activation=activation,
        eps=eps,
        residual=residual,
        out_dtype=x.dtype,  # Preserve the input, as in the v0.26 K3 fused norm gate.
        residual_dtype=residual_dtype,
        is_rms_norm=True,
        return_stats=False,
    )
    y = y.reshape(x_shape_og)
    if token_indices is not None:
        return y[..., token_indices, :, :]
    if out is not None:
        if padded_output:
            out.narrow(-3, 0, x_shape_og[-3]).copy_(y)
            out.narrow(-3, x_shape_og[-3], out.shape[-3] - x_shape_og[-3]).zero_()
        else:
            out.copy_(y)
        return out
    return y if not prenorm else (y, residual_out.reshape(x_shape_og))


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[triton.Config({"BK": 64}, num_warps=4, num_stages=2)],
    key=["BC"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter(
    q,
    k,
    g,
    beta,
    A,
    Aqk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT
    Aqk += (bos * H + i_h) * BT

    for i_i in range(1, NC):
        if i_t * BT + i_i * BC < T:
            p_b = tl.make_block_ptr(
                beta + bos * H + i_h,
                (T,),
                (H,),
                (i_t * BT + i_i * BC,),
                (BC,),
                (0,),
            )
            b_b = tl.load(p_b, boundary_check=(0,))

            for i_j in range(0, i_i):
                b_A = tl.zeros([BC, BC], dtype=tl.float32)
                b_Aqk = tl.zeros([BC, BC], dtype=tl.float32)
                for i_k in range(tl.cdiv(K, BK)):
                    p_q = tl.make_block_ptr(
                        q,
                        (T, K),
                        (H * K, 1),
                        (i_t * BT + i_i * BC, i_k * BK),
                        (BC, BK),
                        (1, 0),
                    )
                    p_k = tl.make_block_ptr(
                        k,
                        (T, K),
                        (H * K, 1),
                        (i_t * BT + i_i * BC, i_k * BK),
                        (BC, BK),
                        (1, 0),
                    )
                    p_g = tl.make_block_ptr(
                        g,
                        (T, K),
                        (H * K, 1),
                        (i_t * BT + i_i * BC, i_k * BK),
                        (BC, BK),
                        (1, 0),
                    )
                    b_kt = tl.make_block_ptr(
                        k,
                        (K, T),
                        (1, H * K),
                        (i_k * BK, i_t * BT + i_j * BC),
                        (BK, BC),
                        (0, 1),
                    )
                    p_gk = tl.make_block_ptr(
                        g,
                        (K, T),
                        (1, H * K),
                        (i_k * BK, i_t * BT + i_j * BC),
                        (BK, BC),
                        (0, 1),
                    )

                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = o_k < K
                    b_gn = tl.load(
                        g + (i_t * BT + i_i * BC) * H * K + o_k,
                        mask=m_k,
                        other=0,
                    )
                    b_g = tl.load(p_g, boundary_check=(0, 1))
                    b_k = tl.load(p_k, boundary_check=(0, 1)) * tl.exp2(b_g - b_gn[None, :])
                    b_gk = tl.load(p_gk, boundary_check=(0, 1))
                    b_kt_val = tl.load(b_kt, boundary_check=(0, 1))
                    b_ktg = b_kt_val * tl.exp2(b_gn[:, None] - b_gk)
                    b_A += tl.dot(b_k, b_ktg)

                    b_q = tl.load(p_q, boundary_check=(0, 1))
                    b_qg = b_q * tl.exp2(b_g - b_gn[None, :]) * scale
                    b_Aqk += tl.dot(b_qg, b_ktg)

                b_A *= b_b[:, None]

                p_A = tl.make_block_ptr(
                    A,
                    (T, BT),
                    (H * BT, 1),
                    (i_t * BT + i_i * BC, i_j * BC),
                    (BC, BC),
                    (1, 0),
                )
                tl.store(
                    p_A,
                    b_A.to(A.dtype.element_ty),
                    boundary_check=(0, 1),
                )
                p_Aqk = tl.make_block_ptr(
                    Aqk,
                    (T, BT),
                    (H * BT, 1),
                    (i_t * BT + i_i * BC, i_j * BC),
                    (BC, BC),
                    (1, 0),
                )
                tl.store(
                    p_Aqk,
                    b_Aqk.to(Aqk.dtype.element_ty),
                    boundary_check=(0, 1),
                )


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[triton.Config({}, num_warps=4)],
    key=["BK", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra(
    q,
    k,
    g,
    beta,
    A,
    Aqk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_i, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_A = (i_t * BT + i_i * BC + o_i) < T
    o_A = (bos + i_t * BT + i_i * BC + o_i) * H * BT + i_h * BT + i_i * BC

    p_q = tl.make_block_ptr(
        q + (bos * H + i_h) * K,
        (T, K),
        (H * K, 1),
        (i_t * BT + i_i * BC, 0),
        (BC, BK),
        (1, 0),
    )
    p_k = tl.make_block_ptr(
        k + (bos * H + i_h) * K,
        (T, K),
        (H * K, 1),
        (i_t * BT + i_i * BC, 0),
        (BC, BK),
        (1, 0),
    )
    p_g = tl.make_block_ptr(
        g + (bos * H + i_h) * K,
        (T, K),
        (H * K, 1),
        (i_t * BT + i_i * BC, 0),
        (BC, BK),
        (1, 0),
    )
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_g = tl.load(p_g, boundary_check=(0, 1))

    p_b = beta + (bos + i_t * BT + i_i * BC + o_i) * H + i_h
    b_k = b_k * tl.load(p_b, mask=m_A, other=0)[:, None]

    p_kt = k + (bos + i_t * BT + i_i * BC) * H * K + i_h * K + o_k
    p_gk = g + (bos + i_t * BT + i_i * BC) * H * K + i_h * K + o_k

    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        b_kt = tl.load(p_kt, mask=m_k, other=0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_k, other=0).to(tl.float32)
        b_ktg = b_kt[None, :] * tl.exp2(b_g - b_gk[None, :])
        b_A = tl.sum(b_k * b_ktg, 1)
        b_A = tl.where(o_i > j, b_A, 0.0)
        b_Aqk = tl.sum(b_q * b_ktg, 1)
        b_Aqk = tl.where(o_i >= j, b_Aqk * scale, 0.0)
        tl.store(A + o_A + j, b_A, mask=m_A)
        tl.store(Aqk + o_A + j, b_Aqk, mask=m_A)
        p_kt += H * K
        p_gk += H * K


def chunk_kda_scaled_dot_kkt_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    output_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Compute beta * K * K^T.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, H]`.
        gk (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H, K]` applied to the key tensor. Default: `None`.
        cu_seqlens (torch.Tensor):
            The cumulative sequence lengths of the input tensor.
            Default: None
        chunk_size (int):
            The chunk size. Default: 64.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float32`

    Returns:
        beta * K * K^T of shape `[B, T, H, BT]` where `BT` is the chunk size.
    """
    B, T, H, K = k.shape
    assert K <= 256
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BC = min(16, BT)
    NC = cdiv(BT, BC)
    BK = max(next_power_of_2(K), 16)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=output_dtype)
    Aqk = torch.zeros(B, T, H, BT, device=k.device, dtype=output_dtype)
    grid = (NT, B * H)
    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter[grid](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        A=A,
        Aqk=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        NC=NC,
    )

    grid = (NT, NC, B * H)
    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[grid](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        A=A,
        Aqk=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
    )
    return A, Aqk


@triton.heuristics(
    {
        "STORE_QG": lambda args: args["qg"] is not None,
        "STORE_KG": lambda args: args["kg"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[triton.Config({}, num_warps=8, num_stages=2)],
    key=["H", "K", "V", "BT", "BK", "BV", "IS_VARLEN"],
)
@triton.jit(do_not_specialize=["T"])
def recompute_w_u_fwd_kernel(
    q,
    k,
    qg,
    kg,
    v,
    beta,
    w,
    u,
    A,
    gk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    p_b = tl.make_block_ptr(beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    b_b = tl.load(p_b, boundary_check=(0,))

    p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    b_A = tl.load(p_A, boundary_check=(0, 1))

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v + (bos * H + i_h) * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        p_u = tl.make_block_ptr(
            u + (bos * H + i_h) * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, input_precision=DOT_PRECISION)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))

    for i_k in range(tl.cdiv(K, BK)):
        p_w = tl.make_block_ptr(
            w + (bos * H + i_h) * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        p_k = tl.make_block_ptr(
            k + (bos * H + i_h) * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_kb = b_k * b_b[:, None]

        p_gk = tl.make_block_ptr(
            gk + (bos * H + i_h) * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        b_gk = tl.load(p_gk, boundary_check=(0, 1))
        b_kb *= tl.exp2(b_gk)
        if STORE_QG:
            p_q = tl.make_block_ptr(
                q + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_qg = tl.make_block_ptr(
                qg + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_qg = b_q * tl.exp2(b_gk)
            tl.store(p_qg, b_qg.to(p_qg.dtype.element_ty), boundary_check=(0, 1))
        if STORE_KG:
            last_idx = min(i_t * BT + BT, T) - 1

            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_gn = tl.load(gk + ((bos + last_idx) * H + i_h) * K + o_k, mask=m_k, other=0.0)
            b_kg = b_k * tl.exp2(b_gn - b_gk)

            p_kg = tl.make_block_ptr(
                kg + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            tl.store(p_kg, b_kg.to(p_kg.dtype.element_ty), boundary_check=(0, 1))

        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    q: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = A.shape[-1]
    BK = 64
    BV = 64

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    w = torch.empty_like(k)
    u = torch.empty_like(v)
    kg = torch.empty_like(k) if gk is not None else None
    recompute_w_u_fwd_kernel[(NT, B * H)](
        q=q,
        k=k,
        qg=None,
        kg=kg,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        DOT_PRECISION="ieee",
    )
    return w, u, None, kg


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[triton.Config({"BK": 64, "BV": 128}, num_warps=2, num_stages=4)],
    key=["BT"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_gla_fwd_kernel_o(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q + (bos * H + i_h) * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        p_g = tl.make_block_ptr(
            g + (bos * H + i_h) * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        p_h = tl.make_block_ptr(
            h + (i_tg * H + i_h) * K * V,
            (V, K),
            (K, 1),
            (i_v * BV, i_k * BK),
            (BV, BK),
            (1, 0),
        )

        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)
        # [BT, BK]
        b_g = tl.load(p_g, boundary_check=(0, 1))
        # [BT, BK]
        b_qg = (b_q * tl.exp2(b_g)).to(b_q.dtype)
        # [BV, BK]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        # [BT, BV]
        if i_k >= 0:
            b_o += tl.dot(b_qg, tl.trans(b_h).to(b_qg.dtype))
    p_v = tl.make_block_ptr(
        v + (bos * H + i_h) * V,
        (T, V),
        (H * V, 1),
        (i_t * BT, i_v * BV),
        (BT, BV),
        (1, 0),
    )
    p_o = tl.make_block_ptr(
        o + (bos * H + i_h) * V,
        (T, V),
        (H * V, 1),
        (i_t * BT, i_v * BV),
        (BT, BV),
        (1, 0),
    )
    p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    # [BT, BV]
    b_v = tl.load(p_v, boundary_check=(0, 1))
    # [BT, BT]
    b_A = tl.load(p_A, boundary_check=(0, 1))
    b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
    b_o += tl.dot(b_A, b_v, allow_tf32=False)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
):
    B, T, H, K, V = *q.shape, v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    def grid(meta):
        return (cdiv(V, meta["BV"]), NT, B * H)

    chunk_gla_fwd_kernel_o[grid](
        q=q,
        v=v,
        g=g,
        h=h,
        o=o,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return o


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    prebuilt_meta=None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
):
    chunk_size = FLA_CHUNK_SIZE
    chunk_indices_chunk64 = None if prebuilt_meta is None else prebuilt_meta.chunk_indices_chunk64
    chunk_offsets_chunk64 = None if prebuilt_meta is None else prebuilt_meta.chunk_offsets_chunk64
    g = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
    )
    g = g * RCP_LN2
    # the intra Aqk is kept in fp32
    # the computation has very marginal effect on the entire throughput
    A, Aqk = chunk_kda_scaled_dot_kkt_fwd(
        q=q,
        k=k,
        gk=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        chunk_size=chunk_size,
        output_dtype=torch.float32,
    )
    A = solve_tril_kda(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        output_dtype=k.dtype,
    )
    w, u, _, kg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        gk=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
    )
    del A
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h_kda(
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        chunk_offsets=chunk_offsets_chunk64,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
    )
    del w, u, kg
    o = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=g,
        A=Aqk,
        h=h,
        o=v,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        chunk_size=chunk_size,
    )
    del Aqk, v_new, h
    return o, final_state


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    prebuilt_meta=None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    **kwargs,
):
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q.contiguous(), use_tiled_kernel=True)
        k = l2norm_fwd(k.contiguous(), use_tiled_kernel=True)

    o, final_state = chunk_kda_fwd(
        q=q,
        k=k,
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=scale,
        initial_state=initial_state.contiguous(),
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        prebuilt_meta=prebuilt_meta,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
    )
    return o, final_state


@triton.autotune(
    configs=[
        triton.Config({"BT": bt}, num_warps=nw, num_stages=ns)
        for bt in BT_LIST_AUTOTUNE
        for nw in NUM_WARPS_AUTOTUNE
        for ns in [2, 3]
    ],
    key=["H", "D"],
)
@triton.jit
def kda_gate_fwd_kernel(
    g,
    A,
    y,
    g_bias,
    lower_bound,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    T,
    H,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    n_t = i_t * BT

    b_a = tl.load(A + i_h).to(tl.float32)
    b_a = -tl.exp(b_a)

    stride_row = H * D
    stride_col = 1

    g_ptr = tl.make_block_ptr(
        base=g + i_h * D,
        shape=(T, D),
        strides=(stride_row, stride_col),
        offsets=(n_t, 0),
        block_shape=(BT, BD),
        order=(1, 0),
    )

    y_ptr = tl.make_block_ptr(
        base=y + i_h * D,
        shape=(T, D),
        strides=(stride_row, stride_col),
        offsets=(n_t, 0),
        block_shape=(BT, BD),
        order=(1, 0),
    )

    b_g = tl.load(g_ptr, boundary_check=(0, 1)).to(tl.float32)

    if HAS_BIAS:
        n_d = tl.arange(0, BD)
        bias_mask = n_d < D
        b_bias = tl.load(g_bias + i_h * D + n_d, mask=bias_mask, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]

    if USE_LOWER_BOUND:
        # Upstream's bounded gate: y = lower_bound * sigmoid(a * g), a
        # closed form that replaces the softplus path. b_a carries the
        # negated A here (see its load above), so the flip restores
        # upstream's sign.
        b_y = lower_bound * tl.sigmoid(-b_a * b_g)
    else:
        # softplus(x, beta) = (1/beta) * log(1 + exp(beta * x))
        # When beta * x > threshold, use linear approximation x
        # Use threshold to switch to linear when beta*x > threshold
        g_scaled = b_g * beta
        use_linear = g_scaled > threshold
        sp = tl.where(use_linear, b_g, (1.0 / beta) * tl.log(1.0 + tl.exp(g_scaled)))
        b_y = b_a * sp

    tl.store(y_ptr, b_y.to(y.dtype.element_ty), boundary_check=(0, 1))


def fused_kda_gate(
    g: torch.Tensor,
    A: torch.Tensor,
    head_k_dim: int,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """
    Forward pass for KDA gate:
      input g: [..., H*D]
      param A: [H] or [1, 1, H, 1]
      beta: softplus beta parameter
      threshold: softplus threshold parameter
      lower_bound: optional gate lower bound (bounded sigmoid path)
      return  : [..., H, D]
    """
    orig_shape = g.shape[:-1]

    g = g.view(-1, g.shape[-1])
    T = g.shape[0]
    HD = g.shape[1]
    H = A.numel()
    assert H * head_k_dim == HD

    y = torch.empty_like(g, dtype=torch.float32)

    def grid(meta):
        return (cdiv(T, meta["BT"]), H)

    kda_gate_fwd_kernel[grid](
        g,
        A,
        y,
        g_bias,
        lower_bound or 0.0,
        beta,
        threshold,
        T,
        H,
        head_k_dim,
        BD=next_power_of_2(head_k_dim),
        HAS_BIAS=g_bias is not None,
        USE_LOWER_BOUND=lower_bound is not None,
    )

    y = y.view(*orig_shape, H, head_k_dim)
    return y


def chunk_kda_with_fused_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float = -5.0,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    # NPU-only parameter in the tail; **kwargs keeps upstream-only
    # extras harmless.
    safe_gate: bool = False,
    **kwargs,
):
    """Prefill KDA from a raw gate projection, matching upstream FLA's API.

    Upstream fuses gate + chunk-local cumsum in one Triton kernel. On NPU the
    existing ``chunk_kda`` path already does the cumsum, so only the gate is
    expanded here (safe sigmoid for GLM-5.3-Flash, softplus otherwise).
    """
    g = apply_kda_gate(raw_g, A_log, g_bias, safe_gate=safe_gate, lower_bound=lower_bound)
    return chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
