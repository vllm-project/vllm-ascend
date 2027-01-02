# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Triton prefill kernels for dense BF16 Qwen4Exp HyperConnection inputs."""

from __future__ import annotations

import contextlib
import os
import threading
from typing import NamedTuple

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

# GatedResidual maps injection logits to (0, 2) via 2 * sigmoid(logit / streams).
INJECTION_SIGMOID_SCALE = 2.0

# Measured local row counts after sequence sharding. Both devices use the
# same M/N/K projection tile, independent of the number of physical cores.
COMBINE_MIN_ROWS = 2048
PROJECTION_TILE = (64, 128, 256)

# Cube matrix-multiply fractal alignment and bounded on-chip SRAM tile regime.
_CUBE_ALIGN = 16
_MAX_STREAMS = 8
_MAX_HIDDEN = 4096
_MAX_RANK = 512
_MAX_GATE_COLS = 64
_INT32_MAX = torch.iinfo(torch.int32).max


class _Tuning(NamedTuple):
    mix_min_rows: int
    recompute_norm: bool


def _tuning_for(device: AscendDeviceType) -> _Tuning | None:
    # On A2/A3 replay regressed at 2048 rows and materializing BF16 was faster.
    if device in (AscendDeviceType.A2, AscendDeviceType.A3):
        return _Tuning(2816, recompute_norm=False)
    if device == AscendDeviceType.A5:
        return _Tuning(3072, recompute_norm=True)
    return None


# Read the installation's device type once, outside graph tracing.
TUNING = _tuning_for(get_ascend_device_type())


def _valid_tile_dim(n: int, minimum: int, maximum: int) -> bool:
    # tl.arange requires power-of-two lengths. Cube dimensions also need alignment.
    return minimum <= n <= maximum and (n & (n - 1)) == 0


def _fits_int32_rows(rows: int, width: int) -> bool:
    return rows * width - 1 <= _INT32_MAX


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


@triton.jit(do_not_specialize=["rows"])
def _hc_gate_mix_sum_kernel(
    gate_ptr,
    norm_ptr,
    mixed_ptr,
    rows,
    STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Persistently fuse sigmoid(gate) * norm reduction across HC streams."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    n_c = tl.cdiv(HIDDEN, BLOCK_N)
    n_m = (rows + BLOCK_M - 1) // BLOCK_M
    total = n_m * n_c
    rm = tl.arange(0, BLOCK_M)[:, None]
    cn = tl.arange(0, BLOCK_N)[None, :]
    inv_s: tl.constexpr = 1.0 / STREAMS
    width: tl.constexpr = STREAMS * HIDDEN
    for tile in range(pid, total, num_pids):
        pm = tile // n_c
        pn = tile % n_c
        r = pm * BLOCK_M + rm
        c0 = pn * BLOCK_N + cn
        mask = (r < rows) & (c0 < HIDDEN)
        r64 = r.to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for s in tl.static_range(STREAMS):
            off = r64 * width + s * HIDDEN + c0
            g = tl.load(gate_ptr + off, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(norm_ptr + off, mask=mask, other=0.0).to(tl.float32)
            acc += v * (inv_s * tl.sigmoid(g))
        tl.store(mixed_ptr + r64 * HIDDEN + c0, acc.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["rows", "down_stride"])
def _hc_down_act_inject_bm_kernel(
    down_out_ptr,
    activated_ptr,
    inj_out_ptr,
    rows,
    down_stride,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    STREAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_INJ: tl.constexpr,
) -> None:
    """Persistently apply 1/S scaling, SiLU activation, and 2*sigmoid injection."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    rm = tl.arange(0, BLOCK_M)[:, None]
    r_cols = tl.arange(0, BLOCK_R)[None, :]
    r_col_mask = r_cols < RANK
    s_cols = tl.arange(0, STREAMS)[None, :]
    inv_s: tl.constexpr = 1.0 / STREAMS
    n_tiles = (rows + BLOCK_M - 1) // BLOCK_M
    for tile in range(pid, n_tiles, num_pids):
        r = tile * BLOCK_M + rm
        rmask = r < rows
        r64 = r.to(tl.int64)
        f_mask = rmask & r_col_mask
        f = tl.load(down_out_ptr + r64 * down_stride + r_cols, mask=f_mask, other=0.0).to(tl.float32) * inv_s
        tl.store(activated_ptr + r64 * RANK + r_cols, (f * tl.sigmoid(f)).to(tl.bfloat16), mask=f_mask)
        if HAS_INJ:
            g = tl.load(down_out_ptr + r64 * down_stride + RANK + s_cols, mask=rmask, other=0.0).to(tl.float32) * inv_s
            tl.store(inj_out_ptr + r64 * STREAMS + s_cols, (2.0 * tl.sigmoid(g)).to(tl.bfloat16), mask=rmask)


def supports_combine_shape(rows: int, streams: int, hidden: int) -> bool:
    """Check structural invariants for the single-row prefill residual combine kernel."""
    return (
        rows >= COMBINE_MIN_ROWS
        and 0 < streams <= _MAX_STREAMS
        and _valid_tile_dim(hidden, 1, _MAX_HIDDEN)
        and _fits_int32_rows(rows, streams * hidden)
    )


def _projection_tile(hidden: int) -> tuple[int, int, int]:
    block_m, block_n, block_k = PROJECTION_TILE
    if hidden >= 256 and hidden % 256 == 0:
        return block_m, 256, 256
    return block_m, min(block_n, hidden), min(block_k, hidden)


_ASCENDC_COMBINE_NORM_AVAILABLE: bool | None = None
_ASCENDC_SAFE_UB_BYTES = 192 * 1024 - 8 * 1024


def _has_ascendc_combine_norm() -> bool:
    global _ASCENDC_COMBINE_NORM_AVAILABLE
    if _ASCENDC_COMBINE_NORM_AVAILABLE is not None:
        return _ASCENDC_COMBINE_NORM_AVAILABLE
    with contextlib.suppress(ImportError, OSError):
        import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401
    _ASCENDC_COMBINE_NORM_AVAILABLE = hasattr(torch.ops, "_C_ascend") and hasattr(
        torch.ops._C_ascend, "hc_prefill_combine_norm_bf16"
    )
    return _ASCENDC_COMBINE_NORM_AVAILABLE


def _is_nd_format(tensor: torch.Tensor) -> bool:
    import torch_npu

    return bool(torch_npu.get_npu_format(tensor) == 2)


def _ascendc_combine_norm_ub_bytes(streams: int, hidden: int) -> int:
    return (4 * streams + 26) * hidden + 384 * streams + 2112


def _vectorcore_grid(num_tiles: int) -> int:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    cores = get_vectorcore_num()
    if cores <= 0:
        cores = 48
    return max(1, min(cores, num_tiles))


def _ensure_nd_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    import torch_npu

    if torch_npu.get_npu_format(tensor) != 2:  # ACL_FORMAT_ND
        tensor = torch_npu.npu_format_cast(tensor, 2)
    return tensor.contiguous()


def _supports_ascendc_mix_columns(
    width: int,
    hidden: int,
    streams: int,
    gamma_width: int,
    down_shape: tuple[int, int],
    up_shape: tuple[int, int],
) -> bool:
    """Check column geometry for the eager AscendC combine_norm + CANN down_proj path."""
    down_cols, down_width = down_shape
    up_width, rank = up_shape
    gate_cols = down_cols - rank
    valid_hidden = 64 <= hidden <= _MAX_HIDDEN and hidden % 64 == 0
    valid_rank = 16 <= rank <= _MAX_RANK and (_valid_tile_dim(rank, _CUBE_ALIGN, _MAX_RANK) or rank % 64 == 0)
    valid_gates = gate_cols == 0 or streams <= gate_cols <= _MAX_GATE_COLS
    return (
        _has_ascendc_combine_norm()
        and _valid_tile_dim(streams, 1, _MAX_STREAMS)
        and valid_hidden
        and _ascendc_combine_norm_ub_bytes(streams, hidden) <= _ASCENDC_SAFE_UB_BYTES
        and width == streams * hidden == gamma_width == down_width == up_width
        and valid_rank
        and valid_gates
    )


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
    return (
        0 < streams <= _MAX_STREAMS
        and _valid_tile_dim(hidden, _CUBE_ALIGN, _MAX_HIDDEN)
        and width == streams * hidden == gamma_width == down_width == up_width
        and _valid_tile_dim(rank, _CUBE_ALIGN, _MAX_RANK)
        and (gate_cols == 0 or _valid_tile_dim(gate_cols, _CUBE_ALIGN, _MAX_GATE_COLS))
    )


def supports_mix_rows(rows: int, width: int, rank: int) -> bool:
    """Check runtime row threshold and int32 pointer range including tile padding."""
    if TUNING is None or rows < TUNING.mix_min_rows:
        return False
    block_m = PROJECTION_TILE[0]
    padded_rows = triton.cdiv(rows, block_m) * block_m
    # Both projections index activated[m, :] with stride rank, which can exceed width.
    return _fits_int32_rows(padded_rows, max(width, rank))


# One current context per thread. Entries contain compiled code and scalar
# signatures only, never a tensor, an input address or a stream.
_mix_state = threading.local()


def _launcher_context(device):
    """Admit only the Ascend driver and specialization policy used by the full-argument ABI."""
    try:
        import acl  # type: ignore[import-not-found, import-untyped]
        from triton.backends.ascend.compiler import AscendBackend  # type: ignore[import-not-found, import-untyped]

        driver = triton.runtime.driver.active
        if device.type != "npu" or device.index != driver.get_current_device():
            return None
        target = driver.get_current_target()
        if target.backend != "npu" or not AscendBackend.supports_target(target):
            return None
        runtime = triton.knobs.runtime
        if (
            runtime.debug
            or runtime.interpret
            or runtime.jit_cache_hook
            or runtime.jit_post_compile_hook
            or runtime.add_stages_inspection_hook
            or runtime.launch_enter_hook.calls
            or runtime.launch_exit_hook.calls
            or triton.knobs.compilation.instrumentation_mode
            or AscendBackend.instrumentation
        ):
            return None
        context, status = acl.rt.get_context()
        if status or not context:
            return None
        return (os.getpid(), device, driver, context), target, AscendBackend.get_tensor_specialization
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _mix_launchers(device, capturing):
    if capturing:
        return None
    kernels = (_hc_prefill_combine_kernel, _hc_down_project_kernel, _hc_up_mix_kernel)
    if any(getattr(kernel, "pre_run_hooks", None) for kernel in kernels):
        return None
    context = _launcher_context(device)
    if context is None:
        return None
    if getattr(_mix_state, "context", None) != context:
        _mix_state.entries = {}
        _mix_state.context = context
    return _mix_state.entries, context[1], context[2]


def _supported_compiled(compiled):
    # Both runners resolve the active device stream on each invocation.
    from triton.backends.ascend.block_batching import BatchKernel  # type: ignore[import-not-found, import-untyped]
    from triton.compiler import CompiledKernel  # type: ignore[import-not-found, import-untyped]

    return type(compiled) in (CompiledKernel, BatchKernel)


def _bind_launcher(kernel, compiled, grid, tensors, params, target, fusion):
    """Validate the ordered signature, including optional pointers and the dynamic row count."""
    if compiled is None or not _supported_compiled(compiled):
        return None
    if compiled.metadata.target != target or compiled.metadata.enable_fp_fusion != fusion:
        return None
    types = {torch.bfloat16: "*bf16", torch.float32: "*fp32"}
    expected = ["constexpr" if t is None else types[t.dtype] for t in tensors]
    # Only the two projections take rows as a runtime scalar.
    runtime = int(kernel is not _hc_prefill_combine_kernel)
    expected.extend(["i32"] * runtime + ["constexpr"] * (len(params) - runtime))
    signature = compiled.src.signature
    if list(signature) != list(kernel.arg_names) or list(signature.values()) != expected:
        return None
    args = tensors + params
    if compiled.src.constants != {(i,): args[i] for i, ty in enumerate(expected) if ty == "constexpr"}:
        return None
    runner = compiled[grid + (1,) * (3 - len(grid))]
    return runner if callable(runner) else None


def _launch_mix_kernel(launchers, slot, kernel, grid, tensors, params, fusion):
    """Dispatch once, binding the returned executable only after a successful native launch."""
    key = None
    if launchers is not None:
        entries, target, specialize = launchers
        try:
            layouts = tuple(None if t is None else (t.dtype, specialize(t, align=True)) for t in tensors)
        except (AttributeError, TypeError, RuntimeError, ValueError):
            # Leave specialization to Triton and skip binding for this call.
            pass
        else:
            key = kernel, grid, layouts, params, fusion
            entry = entries.get(slot)
            if entry is not None and entry[0] == key:
                entry[1](*tensors, *params)
                return

    compiled = kernel[grid](*tensors, *params, enable_fp_fusion=fusion)
    if key is None:
        return
    try:
        runner = _bind_launcher(kernel, compiled, grid, tensors, params, target, fusion)
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError, IndexError):
        # An unsupported binding cannot invalidate the launch that already ran.
        return
    if runner is not None:
        entries[slot] = key, runner


def _launch_combine(residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
    """Update the residual without computing RMSNorm."""
    combined = residual.new_empty(residual.shape)
    _hc_prefill_combine_kernel[(residual.shape[0],)](
        residual,
        block_output,
        injection,
        combined,
        None,
        None,
        STREAMS=injection.shape[1],
        HIDDEN=block_output.shape[1],
        EPS=1e-6,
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
    *,
    nz_down: torch.Tensor | None = None,
    nz_up: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Launch residual+RMSNorm, down projection, and on-chip gated up-mixing."""
    rows, width = residual.shape
    hidden = block_output.shape[1]
    streams = injection.shape[1]
    rank = up.shape[1]
    gate_cols = down.shape[0] - rank

    assert TUNING is not None
    recompute = TUNING.recompute_norm
    block_m, block_n, block_k = _projection_tile(hidden)
    capturing = False
    launchers = None
    if not torch.compiler.is_compiling():
        is_capturing = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        if callable(is_capturing):
            capturing = is_capturing()
            launchers = _mix_launchers(residual.device, capturing)
    # In a graph, shorten the reuse distance for combined rows to one Down wave.
    # In eager execution the extra host launches cost more than the saved reads.
    chunk = rows
    if recompute and (streams, hidden, rank) == (4, 2048, 256) and capturing:
        # Load Ascend-specific Triton extensions only on the device path.
        from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

        init_device_properties_triton()
        chunk = min(rows, get_aicore_num() * block_m)
    if (
        not recompute
        and not capturing
        and chunk == rows
        and width > 0
        and rows <= 2147483647 // width
        and _supports_ascendc_mix_columns(width, hidden, streams, gamma.numel(), down.shape, up.shape)
        and residual.dtype == torch.bfloat16
        and block_output.dtype == torch.bfloat16
        and injection.dtype == torch.bfloat16
        and gamma.dtype == torch.float32
        and residual.is_contiguous()
        and block_output.is_contiguous()
        and injection.is_contiguous()
        and gamma.is_contiguous()
        and _is_nd_format(residual)
        and _is_nd_format(block_output)
        and _is_nd_format(injection)
        and _is_nd_format(gamma)
    ):
        combined, norm = torch.ops._C_ascend.hc_prefill_combine_norm_bf16(
            residual, block_output, injection, gamma, float(eps)
        )
        valid_nz_down = (
            nz_down is not None
            and nz_down.ndim == 2
            and nz_down.shape[0] >= down.shape[0]
            and nz_down.shape[1] == down.shape[1]
            and nz_down.dtype == down.dtype
            and nz_down.device == down.device
        )
        down_weight = nz_down if valid_nz_down else down
        down_out = _ensure_nd_contiguous(torch.nn.functional.linear(norm, down_weight))
        activated = residual.new_empty((rows, rank))
        next_injection = injection.new_empty((rows, streams if gate_cols else 0))
        block_r = triton.next_power_of_2(rank)
        act_tiles = triton.cdiv(rows, 16)
        _hc_down_act_inject_bm_kernel[(_vectorcore_grid(act_tiles),)](
            down_out,
            activated,
            next_injection if gate_cols else activated,
            rows,
            down_out.stride(0),
            RANK=rank,
            BLOCK_R=block_r,
            STREAMS=streams,
            BLOCK_M=16,
            HAS_INJ=bool(gate_cols),
        )
        mixed = block_output.new_empty(block_output.shape)
        if rank == block_r and hidden % block_n == 0:
            row_tiles = triton.cdiv(rows, block_m)
            _launch_mix_kernel(
                launchers,
                "up",
                _hc_up_mix_kernel,
                (row_tiles, hidden // block_n),
                (activated, up, norm, None, None, mixed),
                (rows, streams, hidden, rank, block_m, block_n),
                True,
            )
        else:
            valid_nz_up = (
                nz_up is not None
                and nz_up.ndim == 2
                and nz_up.shape == up.shape
                and nz_up.dtype == up.dtype
                and nz_up.device == up.device
            )
            up_weight = nz_up if valid_nz_up else up
            gate = _ensure_nd_contiguous(torch.nn.functional.linear(activated, up_weight))
            sum_bn = min(hidden, 512 if hidden % 512 == 0 else (256 if hidden % 256 == 0 else 128))
            sum_tiles = triton.cdiv(rows, 16) * triton.cdiv(hidden, sum_bn)
            _hc_gate_mix_sum_kernel[(_vectorcore_grid(sum_tiles),)](
                gate,
                norm,
                mixed,
                rows,
                STREAMS=streams,
                HIDDEN=hidden,
                BLOCK_M=16,
                BLOCK_N=sum_bn,
            )
        return combined, mixed, next_injection

    if not supports_mix_columns(width, hidden, streams, gamma.numel(), down.shape, up.shape):
        return None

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
        _launch_mix_kernel(
            launchers,
            "combine",
            _hc_prefill_combine_kernel,
            (count,),
            (x, block, inj, updated, None if recompute else gamma, norm),
            (streams, hidden, float(eps)),
            False,
        )
        norm_args = (updated, norm, gamma) if recompute else (norm, None, None)
        row_tiles = triton.cdiv(count, block_m)
        # At most eight live streams fit in a single Cube tile.
        gates = _CUBE_ALIGN if gate_cols else 0
        _launch_mix_kernel(
            launchers,
            "down" if gates else "final_down",
            _hc_down_project_kernel,
            (row_tiles,),
            (*norm_args, down, activated, injection_out if gates else None),
            (count, width, streams, rank, gates, INJECTION_SIGMOID_SCALE, block_m, block_k),
            not recompute,
        )
        _launch_mix_kernel(
            launchers,
            "up",
            _hc_up_mix_kernel,
            (row_tiles, hidden // block_n),
            (activated, up, *norm_args, mixed_out),
            (count, streams, hidden, rank, block_m, block_n),
            not recompute,
        )
    return combined, mixed, next_injection
