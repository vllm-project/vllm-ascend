# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Triton prefill kernels for dense BF16 Qwen4Exp HyperConnection inputs."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import get_current_hardware_profile

# GatedResidual maps injection logits to (0, 2) via 2 * sigmoid(logit / streams).
INJECTION_SIGMOID_SCALE = 2.0

# Cube matrix-multiply fractal alignment and bounded on-chip SRAM tile regime.
_CUBE_ALIGN = 16
_MAX_STREAMS = 8
_MAX_HIDDEN = 4096
_MAX_RANK = 512
_MAX_GATE_COLS = 64
_INT32_MAX = torch.iinfo(torch.int32).max


def _valid_tile_dim(n: int, minimum: int, maximum: int) -> bool:
    # tl.arange requires power-of-two lengths. Cube dimensions also need alignment.
    return minimum <= n <= maximum and (n & (n - 1)) == 0


def _fits_int32_rows(rows: int, width: int) -> bool:
    return rows <= 0 or width <= 0 or rows * width - 1 <= _INT32_MAX


@triton.jit
def _hc_prefill_combine_kernel(
    residual_ptr,
    block_ptr,
    injection_ptr,
    combined_ptr,
    gamma_ptr,
    norm_ptr,
    STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    cols = tl.arange(0, HIDDEN)
    # Keep at most 16 KiB of rounded BF16 updates live across the four reductions.
    DEFER_RMS: tl.constexpr = norm_ptr is not None and gamma_ptr is None and STREAMS == 4 and HIDDEN <= 2048
    if DEFER_RMS:
        weights = tl.load(injection_ptr + row * STREAMS + tl.arange(0, STREAMS)).to(tl.float32)
        even, odd = tl.split(tl.reshape(weights, (2, 2)))
        w0, w2 = tl.split(even)
        w1, w3 = tl.split(odd)
        coefficients = (w0, w1, w2, w3)
        updates = ()  # type: tuple[tl.tensor, ...]
    block = tl.load(block_ptr + row * HIDDEN + cols).to(tl.float32)
    row_base = row * (STREAMS * HIDDEN)
    for stream in tl.static_range(STREAMS):
        offsets = stream * HIDDEN + cols
        indices = row_base + offsets
        residual = tl.load(residual_ptr + indices).to(tl.float32)
        if DEFER_RMS:
            weight = coefficients[stream]
        else:
            weight = tl.load(injection_ptr + row * STREAMS + stream).to(tl.float32)
        combined = (residual + weight * block).to(tl.bfloat16)
        tl.store(combined_ptr + indices, combined)

        if DEFER_RMS:
            updates += (combined,)
        elif norm_ptr is not None:
            values = combined.to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) / HIDDEN + EPS)
            if gamma_ptr is None:
                # Store scales stream-major so projection tiles read contiguous addresses.
                tl.store(norm_ptr + stream * tl.num_programs(0) + row, inv_rms)
            else:
                gamma = tl.load(gamma_ptr + offsets)
                normalized = (values * inv_rms) * (1.0 + gamma)
                tl.store(norm_ptr + indices, normalized.to(tl.bfloat16))
    if DEFER_RMS:
        # Issue the independent reductions before consuming their scalar results.
        # A single 2-D reduction changes the summation order on Ascend 950.
        sums = ()  # type: tuple[tl.tensor, ...]
        for stream in tl.static_range(STREAMS):
            values = updates[stream].to(tl.float32)
            sums += (tl.sum(values * values, axis=0),)
        for stream in tl.static_range(STREAMS):
            inv_rms = tl.rsqrt(sums[stream] / HIDDEN + EPS)
            tl.store(norm_ptr + stream * tl.num_programs(0) + row, inv_rms)


@triton.jit
def _load_norm(values_ptr, inv_ptr, gamma_ptr, offsets, m, cols, stream, rows):
    values = tl.load(values_ptr + offsets, mask=m[:, None] < rows, other=0.0)
    if inv_ptr is not None:
        # Reconstruct the normalized BF16 tile on-chip from combined residual and inv_rms.
        inv = tl.load(inv_ptr + stream * rows + m, mask=m < rows, other=0.0)
        gamma = tl.load(gamma_ptr + cols)
        values = ((values.to(tl.float32) * inv[:, None]) * (1.0 + gamma[None, :])).to(tl.bfloat16)
    return values


@triton.jit(do_not_specialize=["rows"])
def _hc_down_project_kernel(
    values_ptr,
    inv_ptr,
    gamma_ptr,
    down_ptr,
    activated_ptr,
    next_injection_ptr,
    rows,
    WIDTH: tl.constexpr,
    STREAMS: tl.constexpr,
    RANK: tl.constexpr,
    GATE_COLS: tl.constexpr,
    INJECTION_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    # Reuse each on-chip input tile for both parts of the packed projection.
    tl.static_assert(WIDTH % (STREAMS * BLOCK_K) == 0)
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, RANK)
    features = tl.zeros((BLOCK_M, RANK), tl.float32)
    # A final mixer consumes the previous injection, but has no injection projection.
    if GATE_COLS:
        tl.static_assert(GATE_COLS >= STREAMS)
        gates = tl.arange(0, GATE_COLS)
        logits = tl.zeros((BLOCK_M, GATE_COLS), tl.float32)
    hidden: tl.constexpr = WIDTH // STREAMS
    for start in range(0, WIDTH, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        offsets = m[:, None] * WIDTH + k[None, :]
        x = _load_norm(values_ptr, inv_ptr, gamma_ptr, offsets, m, k, start // hidden, rows)
        w = tl.load(down_ptr + n[:, None] * WIDTH + k[None, :])
        features = tl.dot(x, tl.trans(w), features)
        if GATE_COLS:
            if inv_ptr is not None and STREAMS == 4:
                # Fill the Cube tile with copies of the four live rows. Avoid a
                # masked load on each K step without reading uninitialized padding.
                gate_weights = tl.load(down_ptr + (RANK + (gates % STREAMS)[:, None]) * WIDTH + k[None, :])
            else:
                gate_weights = tl.load(
                    down_ptr + (RANK + gates[:, None]) * WIDTH + k[None, :],
                    mask=gates[:, None] < STREAMS,
                    other=0.0,
                )
            logits = tl.dot(x, tl.trans(gate_weights), logits)

    f = features.to(tl.bfloat16).to(tl.float32) / STREAMS
    activated = f * tl.sigmoid(f)
    tl.store(activated_ptr + m[:, None] * RANK + n[None, :], activated.to(tl.bfloat16), mask=m[:, None] < rows)
    if GATE_COLS:
        g = logits.to(tl.bfloat16).to(tl.float32) / STREAMS
        injection = INJECTION_SCALE * tl.sigmoid(g)
        tl.store(
            next_injection_ptr + m[:, None] * STREAMS + gates[None, :],
            injection.to(tl.bfloat16),
            mask=(m[:, None] < rows) & (gates[None, :] < STREAMS),
        )


@triton.jit(do_not_specialize=["rows"])
def _hc_up_mix_kernel(
    activated_ptr,
    up_ptr,
    values_ptr,
    inv_ptr,
    gamma_ptr,
    mixed_ptr,
    rows,
    STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    # Consume each stream's gate tile immediately on-chip so full-width gates never hit HBM.
    tl.static_assert(HIDDEN % BLOCK_N == 0)
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, RANK)
    active = m[:, None] < rows
    x = tl.load(activated_ptr + m[:, None] * RANK + k[None, :], mask=active, other=0.0)
    mixed = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for stream in tl.static_range(STREAMS):
        cols = stream * HIDDEN + n
        w = tl.load(up_ptr + cols[:, None] * RANK + k[None, :])
        gate = tl.dot(x, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
        offsets = m[:, None] * (STREAMS * HIDDEN) + cols[None, :]
        values = _load_norm(values_ptr, inv_ptr, gamma_ptr, offsets, m, cols, stream, rows).to(tl.float32)
        scaled_gate = (1.0 / STREAMS) / (1.0 + tl.exp(-gate))
        mixed += values * scaled_gate
    tl.store(mixed_ptr + m[:, None] * HIDDEN + n[None, :], mixed.to(tl.bfloat16), mask=active)


def supports_combine_shape(rows: int, streams: int, hidden: int) -> bool:
    """Check structural invariants for the single-row prefill residual combine kernel."""
    profile = get_current_hardware_profile()
    return (
        rows >= profile.qwen4exp_hc_prefill_combine_min_rows
        and 0 < streams <= _MAX_STREAMS
        and _valid_tile_dim(hidden, 1, _MAX_HIDDEN)
        and _fits_int32_rows(rows, streams * hidden)
    )


def _projection_tile(hidden: int, tile: tuple[int, int, int]) -> tuple[int, int, int]:
    block_m, block_n, block_k = tile
    return block_m, min(block_n, hidden), min(block_k, hidden)


def supports_mix_columns(
    width: int,
    hidden: int,
    streams: int,
    gamma_width: int,
    down_shape: tuple[int, int],
    up_shape: tuple[int, int],
) -> bool:
    """Check static column geometry against Triton power-of-two and Cube tile alignment."""
    down_cols, down_width = down_shape
    up_width, rank = up_shape
    gate_cols = down_cols - rank
    _, block_n, block_k = _projection_tile(hidden, get_current_hardware_profile().qwen4exp_hc_prefill_tile)
    return (
        0 < streams <= _MAX_STREAMS
        and _valid_tile_dim(hidden, _CUBE_ALIGN, _MAX_HIDDEN)
        and width == streams * hidden == gamma_width == down_width == up_width
        and _valid_tile_dim(rank, _CUBE_ALIGN, _MAX_RANK)
        and (gate_cols == 0 or _valid_tile_dim(gate_cols, _CUBE_ALIGN, _MAX_GATE_COLS))
        and block_n > 0
        and hidden % block_n == 0
        and block_k > 0
        and hidden % block_k == 0
    )


def supports_mix_rows(rows: int, width: int, rank: int) -> bool:
    """Check runtime row threshold and int32 pointer range including tile padding."""
    profile = get_current_hardware_profile()
    if rows < profile.qwen4exp_hc_prefill_mix_min_rows:
        return False
    block_m = profile.qwen4exp_hc_prefill_tile[0]
    padded_rows = triton.cdiv(rows, block_m) * block_m
    # Both projections index activated[m, :] with stride rank, which can exceed width.
    return _fits_int32_rows(padded_rows, max(width, rank))


def _launch_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    *,
    gamma: torch.Tensor | None = None,
    norm: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Write the per-row update to out (or a new tensor) and optionally compute RMSNorm."""
    combined = residual.new_empty(residual.shape) if out is None else out
    _hc_prefill_combine_kernel[(residual.shape[0],)](
        residual,
        block_output,
        injection,
        combined,
        gamma,
        norm,
        STREAMS=injection.shape[1],
        HIDDEN=block_output.shape[1],
        EPS=float(eps),
        enable_fp_fusion=False,
    )
    return combined


def _launch_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch residual+RMSNorm, down projection, and on-chip gated up-mixing."""
    rows, width = residual.shape
    hidden = block_output.shape[1]
    streams = injection.shape[1]
    rank = up.shape[1]
    gate_cols = down.shape[0] - rank

    profile = get_current_hardware_profile()
    recompute = profile.qwen4exp_hc_recompute_norm
    block_m, block_n, block_k = _projection_tile(hidden, profile.qwen4exp_hc_prefill_tile)
    # In a graph, shorten the reuse distance for combined rows to one Down wave.
    # In eager execution the extra host launches cost more than the saved reads.
    chunk = rows
    if recompute and (streams, hidden, rank) == (4, 2048, 256) and torch.npu.is_current_stream_capturing():
        # Load Ascend-specific Triton extensions only on the device path.
        from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

        init_device_properties_triton()
        chunk = min(rows, get_aicore_num() * block_m)
    combined = residual.new_empty(residual.shape)
    mixed = block_output.new_empty(block_output.shape)
    next_injection = injection.new_empty((rows, streams if gate_cols else 0))
    norm = gamma.new_empty((streams, chunk)) if recompute else residual.new_empty(residual.shape)
    activated = residual.new_empty((chunk, rank))

    for start in range(0, rows, chunk):
        count = min(chunk, rows - start)
        if chunk == rows:
            x, block, inj = residual, block_output, injection
            updated, mixed_out, injection_out = combined, mixed, next_injection
        else:
            part = slice(start, start + count)
            x, block, inj = residual[part], block_output[part], injection[part]
            updated, mixed_out, injection_out = combined[part], mixed[part], next_injection[part]
        # All three kernels use the live count as the scale stride on the tail.
        # The next group reuses norm and activated on the same stream.
        _launch_combine(x, block, inj, gamma=None if recompute else gamma, norm=norm, eps=eps, out=updated)
        norm_args = (updated, norm, gamma) if recompute else (norm, None, None)
        row_tiles = triton.cdiv(count, block_m)
        _hc_down_project_kernel[(row_tiles,)](
            *norm_args,
            down,
            activated,
            injection_out if gate_cols else None,
            count,
            WIDTH=width,
            STREAMS=streams,
            RANK=rank,
            # At most eight live streams fit in one Cube tile irrespective of weight padding.
            GATE_COLS=_CUBE_ALIGN if gate_cols else 0,
            INJECTION_SCALE=INJECTION_SIGMOID_SCALE,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            enable_fp_fusion=not recompute,
        )
        _hc_up_mix_kernel[(row_tiles, hidden // block_n)](
            activated,
            up,
            *norm_args,
            mixed_out,
            count,
            STREAMS=streams,
            HIDDEN=hidden,
            RANK=rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            enable_fp_fusion=not recompute,
        )
    return combined, mixed, next_injection
