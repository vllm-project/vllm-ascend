# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import DEFAULT_UB_SIZE_BYTES, get_ub_size_bytes

_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "stride_z_token", "M", "N", "eps"])
def _layer_norm_fwd_1pass_kernel_npu(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row: tl.int64,  # how much to increase the pointer when moving by 1 row
    stride_y_row: tl.int64,
    stride_z_row: tl.int64,
    stride_z_token: tl.int64,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    Z_HEADS: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    pid_m = tl.program_id(0)
    group = tl.program_id(1)
    if not IS_RMS_NORM:
        Mean += group * M
    Rstd += group * M
    W += group * N
    if HAS_BIAS:
        B += group * N

    # Compute row indices for this program
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    # Mask for valid rows and cols
    row_mask = rows < M
    col_mask = cols < N

    # Load weight once (broadcasted over rows)
    w = tl.load(W + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=col_mask).to(tl.float32)

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)

    # Load Z if needed
    if HAS_Z:
        if Z_HEADS:
            z_offsets = (rows // Z_HEADS) * stride_z_token + (rows % Z_HEADS) * stride_z_row
        else:
            z_offsets = rows * stride_z_row
        z_ptrs = Z + z_offsets[:, None] + cols[None, :] + group * N
        z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    # Compute statistics per row
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=1) / N  # [BLOCK_M]
        xbar = tl.where(col_mask[None, :], x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N
        tl.store(Mean + rows, mean, mask=row_mask)
    else:
        xbar = tl.where(col_mask[None, :], x, 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N

    rstd = 1.0 / tl.sqrt(var + eps)  # [BLOCK_M]
    tl.store(Rstd + rows, rstd, mask=row_mask)

    # Normalize
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :]
    if HAS_BIAS:
        y += b[None, :]

    # Post-gate
    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)

    # Store output
    y_ptrs = Y + rows[:, None] * stride_y_row + cols[None, :] + group * N
    tl.store(y_ptrs, y, mask=row_mask[:, None] & col_mask[None, :])


def layer_norm_fwd_npu(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size

    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N) or (z.ndim == 3 and z.shape[0] * z.shape[1] == M and z.shape[2] == N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError(f"layer_norm_fwd_npu: Feature dim too large, got {group_size}, max supported is {BLOCK_N}.")

    # Choose BLOCK_M: e.g., 16, 32, 64 — depends on NPU vector core capacity
    BLOCK_M = 64  # Tune this based on your NPU's register/shared memory

    # Now grid is (num blocks over M, num groups)
    grid = (triton.cdiv(M, BLOCK_M), ngroups)
    _layer_norm_fwd_1pass_kernel_npu[grid](
        x,
        out,
        weight,
        bias,
        z,
        mean,
        rstd,
        x.stride(0),
        out.stride(0),
        z.stride(-2) if z is not None else 0,
        z.stride(0) if z is not None and z.ndim == 3 else 0,
        M,
        group_size,
        eps,
        Z_HEADS=z.shape[1] if z is not None and z.ndim == 3 else 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        ACTIVATION=_activation_id(activation),
        # Remove multibuffer if not needed
    )
    return out, mean, rstd


_MAX_NPU_GRID_DIM = 65535
# Small flat head tiles do not fill a contiguous DMA tile; keep them on the masked path.
_MIN_FLAT_BLOCK_H = 4
_FLAT_TILE_MAX_ELEMENTS = 8192
_FLAT_TILE_BYTES_PER_ELEMENT = 32
_MASKED_TILE_RESERVE_BYTES = 6 * 1024
_MASKED_TILE_BYTES_PER_ELEMENT = 32
_FALLBACK_MAX_BLOCK_T = 64
_FALLBACK_SMALL_TOKEN_LIMIT = 8
# Triton's Ascend architecture table reports 256 KiB raw UB for A5, while
# BishengIR reports 248 KiB usable after its fixed reservation. Keep this
# override private to the 3D kernels so other Triton kernels retain
# get_ub_size_bytes() behavior.
_BYTES_PER_KIB = 1024
_A5_TRITON_RAW_UB_KIB = 256
_A5_USABLE_UB_KIB = 248
_A5_USABLE_UB_BYTES = _A5_USABLE_UB_KIB * _BYTES_PER_KIB
_A5_TRITON_ARCH_PREFIXES = ("ascend950", "ascend910_95")


def _a5_usable_ub_bytes() -> int:
    """Return A5 usable UB bytes from Triton's arch table, or 0 if unavailable."""
    try:
        arch_utils = getattr(getattr(getattr(triton, "backends", None), "ascend", None), "utils", None)
        ub_size_for_arch = getattr(arch_utils, "ub_size_in_kbytes_for_arch", None)
        if ub_size_for_arch is None:
            return 0
        arch = getattr(triton.runtime.driver.active.get_current_target(), "arch", None)
        if not isinstance(arch, str) or not arch.lower().startswith(_A5_TRITON_ARCH_PREFIXES):
            return 0
        ub_kb = ub_size_for_arch(arch)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return 0
    if not isinstance(ub_kb, int) or ub_kb <= 0:
        return 0
    if ub_kb == _A5_TRITON_RAW_UB_KIB:
        return _A5_USABLE_UB_BYTES
    return ub_kb * _BYTES_PER_KIB


def _get_ub_budget_bytes() -> int:
    """Return the UB budget for the 3D gated norm kernels."""
    ub_bytes = _a5_usable_ub_bytes()
    if ub_bytes > 0:
        return ub_bytes
    try:
        return get_ub_size_bytes()
    except AssertionError:
        return DEFAULT_UB_SIZE_BYTES


# TODO: Remove this Ascend-local 3D gated RMSNorm when upstream vLLM/FLA
# provides an equivalent 3D strided implementation for the A5 GDN output norm.
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(
    do_not_specialize=[
        "stride_x_t",
        "stride_y_t",
        "stride_z_t",
        "eps",
    ]
)
def _layer_norm_fwd_1pass_3d_kernel_npu(
    X,
    Y,
    W,
    Z,
    stride_x_t: tl.int64,
    stride_y_t: tl.int64,
    stride_z_t: tl.int64,
    eps,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Fast unmasked 1D contiguous-DMA 3D RMSNorm with optional gating.

    Preconditions (enforced by launcher):
    - X, Y, Z are (T, H, D) with stride_h == D and stride_d == 1;
    - H % BLOCK_H == 0, D is a power of two, and T <= 65535.
    Each program handles one contiguous (BLOCK_H * D) slice of a single token,
    turning X/Z loads and Y store into unmasked contiguous DMA bursts even when
    Z has a wide token stride.
    """
    t = tl.program_id(0)
    hb = tl.program_id(1)
    h0 = hb * BLOCK_H
    elem_base = h0 * D

    d_off = tl.arange(0, D)
    flat_off = tl.arange(0, BLOCK_H * D)
    w = tl.load(W + d_off).to(tl.float32)

    x_raw = tl.load(X + t * stride_x_t + elem_base + flat_off)
    x = x_raw.reshape(BLOCK_H, D).to(tl.float32)

    if HAS_Z:
        z_raw = tl.load(Z + t * stride_z_t + elem_base + flat_off)
        z = z_raw.reshape(BLOCK_H, D).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    var = tl.sum(x * x, axis=1) / D
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x * rstd[:, None] * w[None, :]

    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)

    tl.store(Y + t * stride_y_t + elem_base + flat_off, y.reshape(BLOCK_H * D))


@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(
    do_not_specialize=[
        "stride_x_t",
        "stride_x_h",
        "stride_y_t",
        "stride_y_h",
        "stride_z_t",
        "stride_z_h",
        "T",
        "H",
        "D",
        "eps",
    ]
)
def _layer_norm_fwd_1pass_3d_fallback_kernel_npu(
    X,
    Y,
    W,
    Z,
    stride_x_t: tl.int64,
    stride_x_h: tl.int64,
    stride_y_t: tl.int64,
    stride_y_h: tl.int64,
    stride_z_t: tl.int64,
    stride_z_h: tl.int64,
    T,
    H,
    D,
    eps,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """General strided 3D RMSNorm fallback for arbitrary H/D/strides or T > 65535."""
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d_off = tl.arange(0, BLOCK_D)
    t_mask = t_off < T
    d_mask = d_off < D
    mask = t_mask[:, None] & d_mask[None, :]

    w = tl.load(W + d_off, mask=d_mask).to(tl.float32)

    x_ptrs = X + t_off[:, None] * stride_x_t + pid_h * stride_x_h + d_off[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    if HAS_Z:
        z_ptrs = Z + t_off[:, None] * stride_z_t + pid_h * stride_z_h + d_off[None, :]
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    var = tl.sum(x * x, axis=1) / D
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x * rstd[:, None] * w[None, :]

    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)

    y_ptrs = Y + t_off[:, None] * stride_y_t + pid_h * stride_y_h + d_off[None, :]
    tl.store(y_ptrs, y, mask=mask)


def _select_flat_block_h(H: int, D: int, ub_bytes: int | None = None) -> int | None:
    """Return the largest exact divisor BLOCK_H of H fitting the hardware UB budget.

    Budget ~32 bytes per FP32 working element (x, z, y and intermediate temporaries)
    capped at 8192 elements. On A5's 248 KiB usable UB this yields BLOCK_H=48 for
    D=128; A2/A3 fall back to 192 KiB and 310P has its own forward.
    """
    if H <= 0 or D <= 0:
        return None
    budget_bytes = _get_ub_budget_bytes() if ub_bytes is None else ub_bytes
    max_elems = min(_FLAT_TILE_MAX_ELEMENTS, budget_bytes // _FLAT_TILE_BYTES_PER_ELEMENT)
    max_bh = min(H, max_elems // D)
    for bh in range(max_bh, 0, -1):
        if H % bh == 0:
            return bh
    return None


def _layer_norm_fwd_3d_launch(
    x,
    weight,
    eps,
    z=None,
    out=None,
    norm_before_gate=True,
    activation: str = "swish",
):
    """Dispatch dense head tiles, masked strides or oversized native rows.

    The GDN caller writes into its outer custom op's declared output buffer.
    Other callers receive a contiguous tensor matching the fake implementation.
    """
    if x.ndim != 3:
        raise ValueError(f"layer_norm_fwd_3d_npu expects 3D input, got shape={tuple(x.shape)}")
    T, H, D = x.shape
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or x.stride(-1) != 1:
        raise ValueError("Expected BF16, FP16 or FP32 input with unit feature stride")
    if weight is None:
        raise ValueError("Invalid weight: expected a tensor")
    for name, tensor, shape, dtype in (
        ("weight", weight, (D,), x.dtype),
        ("z", z, x.shape, x.dtype),
        ("out", out, x.shape, x.dtype),
    ):
        if tensor is None:
            continue
        if tensor.device != x.device or tensor.shape != shape or tensor.stride(-1) != 1:
            raise ValueError(f"Invalid {name} device, shape or feature stride")
        if tensor.dtype != dtype and not (name == "weight" and tensor.dtype == torch.float32):
            raise ValueError(f"Invalid {name} dtype for 3D normalization")
    if out is None:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

    act_id = _activation_id(activation)

    if D == 0:
        raise ValueError("3D normalization requires a nonempty feature dimension")
    if T == 0 or H == 0:
        return out

    # Fast path: contiguous (H, D) slice per token, power-of-two D, exact
    # BLOCK_H divisor, and valid NPU grid dimensions.
    d_is_pow2 = D > 0 and (D & (D - 1) == 0)
    hd_contiguous = x.stride(1) == D and out.stride(1) == D and (z is None or z.stride(1) == D)
    flat_bh = _select_flat_block_h(H, D) if (d_is_pow2 and hd_contiguous and T <= _MAX_NPU_GRID_DIM) else None
    if flat_bh is not None and flat_bh >= _MIN_FLAT_BLOCK_H and H // flat_bh <= _MAX_NPU_GRID_DIM:
        grid = (T, H // flat_bh)
        _layer_norm_fwd_1pass_3d_kernel_npu[grid](
            x,
            out,
            weight,
            z,
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None else 0,
            eps,
            D=D,
            BLOCK_H=flat_bh,
            NORM_BEFORE_GATE=norm_before_gate,
            ACTIVATION=act_id,
        )
        return out

    BLOCK_D = triton.next_power_of_2(D)
    # Reserve space for masked loads, affine vectors and compiler temporaries.
    # Bucket token counts to avoid compiling one fallback per power of two.
    max_elems = max(0, _get_ub_budget_bytes() - _MASKED_TILE_RESERVE_BYTES) // _MASKED_TILE_BYTES_PER_ELEMENT
    max_block_t = max(1, min(_FALLBACK_MAX_BLOCK_T, max_elems // BLOCK_D))
    BLOCK_T = min(
        max_block_t,
        1 if T == 1 else _FALLBACK_SMALL_TOKEN_LIMIT if T <= _FALLBACK_SMALL_TOKEN_LIMIT else max_block_t,
    )
    grid = (triton.cdiv(T, BLOCK_T), H)
    if max_elems < BLOCK_D or max(grid) > _MAX_NPU_GRID_DIM:
        # One padded row cannot fit in UB, or the device grid would overflow.
        # Keep these rare shapes on native ops instead of launching an unsafe tile.
        values = x.float()
        gate = None
        if z is not None:
            gate = torch.nn.functional.silu(z.float()) if act_id == _ACTIVATION_SWISH else z.float().sigmoid()
            if not norm_before_gate:
                values = values * gate
        inv = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
        result = values * inv * weight.float()
        if gate is not None and norm_before_gate:
            result = result * gate
        out.copy_(result)
        return out
    _layer_norm_fwd_1pass_3d_fallback_kernel_npu[grid](
        x,
        out,
        weight,
        z,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        z.stride(0) if z is not None else 0,
        z.stride(1) if z is not None else 0,
        T,
        H,
        D,
        eps,
        BLOCK_T=BLOCK_T,
        BLOCK_D=BLOCK_D,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=act_id,
    )
    return out


def layer_norm_fwd_3d_npu(
    x,
    weight,
    eps,
    z=None,
    out=None,
    norm_before_gate=True,
    activation: str = "swish",
):
    """3D strided gated RMSNorm forward used by GDN output norm."""
    return _layer_norm_fwd_3d_launch(
        x,
        weight,
        eps,
        z=z,
        out=out,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )


def _triton_layer_norm_gated_3d_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None,
    eps: float,
    norm_before_gate: bool,
    activation: str = "swish",
) -> torch.Tensor:
    return layer_norm_fwd_3d_npu(
        x,
        weight,
        eps,
        z=z,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )


def _triton_layer_norm_gated_3d_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None,
    eps: float,
    norm_before_gate: bool,
    activation: str = "swish",
) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="triton_layer_norm_gated_3d",
    op_func=_triton_layer_norm_gated_3d_op,
    fake_impl=_triton_layer_norm_gated_3d_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
