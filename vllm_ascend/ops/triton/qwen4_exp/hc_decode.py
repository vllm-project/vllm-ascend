# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Small-row ND Mix for Qwen4Exp graphs that traced the non-NZ branch."""

from __future__ import annotations

import threading
from functools import lru_cache

import torch
from vllm import envs
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.qwen4_exp import hc
from vllm_ascend.utils import is_internal_npu_format

# One M tile per projection. N tiles distribute output columns across Cubes.
BLOCK_M = 32
_BLOCK_M = BLOCK_M
_BLOCK_N = 64
_BLOCK_K = 128
# Cap each Up weight tile at 64 columns x 256 BF16 entries.
_MAX_UP_K = 256
_SINGLE_TILE_UP = is_950()
_STREAMS = 4
_MAX_HIDDEN = 4096
_MAX_RANK = 512


@triton.jit(do_not_specialize=["rows"])
def _down_partials_kernel(
    x_ptr,
    down_ptr,
    partial_ptr,
    rows,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    PITCH: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    split = tl.program_id(0)
    m = tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Splits own disjoint, equally sized slices of K and distinct scratch.
    for start in range(0, WIDTH // SPLITS, BLOCK_K):
        k = split * (WIDTH // SPLITS) + start + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m[:, None] * WIDTH + k[None, :], mask=m[:, None] < rows, other=0.0)
        w = tl.load(down_ptr + n[:, None] * WIDTH + k[None, :], mask=n[:, None] < COLS, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    offsets = (split * rows + m[:, None]) * PITCH + n[None, :]
    tl.store(partial_ptr + offsets, acc, mask=m[:, None] < rows)


@triton.jit(do_not_specialize=["rows"])
def _reduce_activate_kernel(
    partial_ptr,
    activated_ptr,
    injection_ptr,
    rows,
    RANK: tl.constexpr,
    COLS: tl.constexpr,
    PITCH: tl.constexpr,
    STREAMS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS)
    offsets = (splits[:, None] * rows + row) * PITCH + n[None, :]
    parts = tl.load(partial_ptr + offsets, mask=n[None, :] < COLS, other=0.0)
    # Match the BF16 linear output boundary before SiLU and the final injection.
    values = tl.sum(parts, axis=0).to(tl.bfloat16).to(tl.float32) / STREAMS
    sigmoid = tl.sigmoid(values)
    tl.store(activated_ptr + row * RANK + n, values * sigmoid, mask=n < RANK)
    if COLS > RANK:
        tl.store(injection_ptr + row * STREAMS + n - RANK, 2.0 * sigmoid, mask=(n >= RANK) & (n < COLS))


@triton.jit(do_not_specialize=["rows"])
def _up_gate_kernel(
    activated_ptr,
    up_ptr,
    x_ptr,
    mixed_ptr,
    rows,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    STREAMS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m = tl.arange(0, BLOCK_M)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    active = m[:, None] < rows
    mixed = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    if RANK == BLOCK_R:
        rk = tl.arange(0, BLOCK_R)
        a_full = tl.load(activated_ptr + m[:, None] * RANK + rk[None, :], mask=active, other=0.0)
    for stream in tl.static_range(STREAMS):
        cols = stream * HIDDEN + n
        if RANK == BLOCK_R:
            w_full = tl.load(up_ptr + cols[:, None] * RANK + rk[None, :])
            logits = tl.dot(a_full, tl.trans(w_full))
        else:
            logits = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for start in range(0, RANK, BLOCK_R):
                k = start + tl.arange(0, BLOCK_R)
                a = tl.load(activated_ptr + m[:, None] * RANK + k[None, :], mask=active, other=0.0)
                w = tl.load(up_ptr + cols[:, None] * RANK + k[None, :])
                logits = tl.dot(a, tl.trans(w), logits)
        gate = logits.to(tl.bfloat16).to(tl.float32)
        x = tl.load(x_ptr + m[:, None] * (STREAMS * HIDDEN) + cols[None, :], mask=active, other=0.0)
        mixed += x.to(tl.float32) * tl.sigmoid(gate)
    tl.store(mixed_ptr + m[:, None] * HIDDEN + n[None, :], mixed / STREAMS, mask=active)


def _split_count(width: int, cols: int, cubes: int) -> int:
    """Fit one wave of output tiles, keeping equal, aligned power-of-two reductions."""
    if width <= 0 or cols <= 0 or width % _BLOCK_K:
        return 1
    n_tiles = (cols + _BLOCK_N - 1) // _BLOCK_N
    k_tiles = width // _BLOCK_K
    # The lowest set bit is the largest power of two dividing k_tiles.
    budget = max(1, min(cubes // n_tiles, k_tiles & -k_tiles))
    return 1 << (budget.bit_length() - 1)


@lru_cache
def _cube_count(device: torch.device) -> int:
    # Query the tensor's device, reusing triton_utils for the worker's active NPU.
    try:
        if device.index is None or device.index == torch.npu.current_device():
            # Load Ascend-specific Triton extensions lazily so CPU tests can import this module.
            from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

            init_device_properties_triton()
            return int(get_aicore_num())
        props = triton.runtime.driver.active.utils.get_device_properties(device.index)
        return int(props.get("num_aicore", 0))
    except (AssertionError, AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        return 0


# A cold capture must never compile these kernels. Remember only geometry
# warmed on this worker thread, never device tensors, streams or addresses.
_warm = threading.local()


def _up_tile(rank: int) -> int:
    return min(rank & -rank, _MAX_UP_K)


def _run_decode(
    x: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    streams: int,
    rank: int,
    eps: float,
    cols: int,
    splits: int,
    *,
    normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    hidden = width // streams
    if normalized is None:
        normalized = hc._grouped_gemma_rmsnorm(x, gamma, eps, streams)
    # Complete N tiles keep the FP32 scratch aligned even with four injection columns.
    n_tiles = triton.cdiv(cols, _BLOCK_N)
    pitch = n_tiles * _BLOCK_N
    partials = x.new_empty((splits, rows, pitch), dtype=torch.float32)
    activated = x.new_empty((rows, rank))
    injection = x.new_empty((rows, cols - rank))
    mixed = x.new_empty((rows, hidden))
    _down_partials_kernel[(splits, n_tiles)](
        normalized,
        down,
        partials,
        rows,
        width,
        cols,
        pitch,
        splits,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        enable_fp_fusion=False,
    )
    _reduce_activate_kernel[(rows,)](
        partials,
        activated,
        injection if cols > rank else None,
        rows,
        rank,
        cols,
        pitch,
        streams,
        splits,
        triton.next_power_of_2(cols),
        enable_fp_fusion=False,
    )
    _up_gate_kernel[(hidden // _BLOCK_N,)](
        activated,
        up,
        normalized,
        mixed,
        rows,
        hidden,
        rank,
        streams,
        _up_tile(rank),
        _BLOCK_M,
        _BLOCK_N,
        enable_fp_fusion=False,
    )
    return mixed, injection


def _dense_nd(x: torch.Tensor, *others: torch.Tensor) -> bool:
    return (
        x.device.type == "npu"
        and hc._has_prefill_layout(x, *others)
        and not any(is_internal_npu_format(t) for t in (x, *others))
    )


def can_prepare_decode_mix(
    x: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    streams: int,
    rank: int,
    cols: int,
) -> bool:
    """Check static dtype and column geometry; leave row count and physical format to runtime."""
    if x.ndim != 2 or streams != _STREAMS:
        return False
    width = x.shape[1]
    # Bound the unrolled gate loop and tile storage. Only live Down columns
    # are consumed, even when the checkpoint loader pads the merged weight.
    if (
        not 0 < width <= _STREAMS * _MAX_HIDDEN
        or width % (_STREAMS * _BLOCK_N)
        or not 0 < rank <= _MAX_RANK
        or rank % _BLOCK_N
    ):
        return False
    # On 950 the multi-tile Up path regressed against CANN. Apply the same
    # decision to standalone Mix and to Mix after a full or masked Combine.
    if _SINGLE_TILE_UP and rank != _up_tile(rank):
        return False
    return (
        gamma.shape == (width,)
        and gamma.dtype == torch.float32
        and down.ndim == 2
        and down.shape[1] == width
        and down.shape[0] >= cols
        and up.shape == (width, rank)
        and x.dtype == down.dtype == up.dtype == torch.bfloat16
        and gamma.device == down.device == up.device == x.device
    )


def _capture_status() -> bool | None:
    is_capturing = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return is_capturing() if callable(is_capturing) else None


def try_decode_mix(
    x: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    streams: int,
    rank: int,
    eps: float,
    use_combine: bool,
    *,
    combine_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run Split-K Down and fused Up when eligible; return None to select fallback."""
    cols = rank + streams if use_combine else rank
    if (
        x.ndim != 2
        or not 0 < x.shape[0] <= _BLOCK_M
        or not HAS_TRITON
        or envs.VLLM_BATCH_INVARIANT
        or not can_prepare_decode_mix(x, gamma, down, up, streams, rank, cols)
    ):
        return None
    extra: tuple[torch.Tensor, ...] = ()
    if combine_inputs is not None:
        block_output, injection = combine_inputs
        if (
            block_output.shape != (x.shape[0], x.shape[1] // streams)
            or injection.shape != (x.shape[0], streams)
            or not (block_output.dtype == injection.dtype == torch.bfloat16)
            or not (block_output.device == injection.device == x.device)
        ):
            return None
        extra = (block_output, injection)
    if not _dense_nd(x, gamma, down, up, *extra):
        return None
    splits = _split_count(x.shape[1], cols, _cube_count(x.device))
    capturing = _capture_status() if splits > 1 else None
    if capturing is None:
        return None
    # V2 runs the compiled graph in NONE mode before FULL capture. Require
    # a successful warmup of this exact bucket even on older Triton builds.
    has_combine = combine_inputs is not None
    key = (x.device, x.shape, streams, rank, cols, eps, splits, has_combine)
    if capturing and key not in getattr(_warm, "keys", ()):
        return None
    if combine_inputs is not None:
        combined, normalized = hc._hc_combine_final_norm(x, combine_inputs[0], combine_inputs[1], gamma, eps, streams)
        mixed, next_injection = _run_decode(
            combined,
            gamma,
            down,
            up,
            streams,
            rank,
            eps,
            cols,
            splits,
            normalized=normalized,
        )
    else:
        combined = x
        mixed, next_injection = _run_decode(x, gamma, down, up, streams, rank, eps, cols, splits)
    if not capturing:
        if not hasattr(_warm, "keys"):
            _warm.keys = set()
        _warm.keys.add(key)
    return combined, mixed, next_injection


def _decode_mix(
    x: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    streams: int,
    rank: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    decoded = try_decode_mix(x, gamma, down, up, streams, rank, eps, use_combine)
    if decoded is not None:
        return decoded[1], decoded[2]
    mixed, injection = hc._cann_textgr_mix(x, gamma, down, up, streams, rank, eps, use_combine)
    return mixed, injection if injection is not None else x.new_empty((x.shape[0], 0))


def _decode_mix_fake(
    x: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    streams: int,
    rank: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gamma, down, up, rank, eps
    rows, width = x.shape
    return x.new_empty((rows, width // streams)), x.new_empty((rows, streams if use_combine else 0))


direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_decode_mix",
    op_func=_decode_mix,
    fake_impl=_decode_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
