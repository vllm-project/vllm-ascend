"""Select gated LayerNorm launch parameters from shape and device properties."""

from __future__ import annotations

from types import MappingProxyType
from typing import Literal, NamedTuple


class LaunchSpec(NamedTuple):
    impl: Literal["FT_BASE", "FT_PERSIST_HOIST"]
    block_m: int


# Smaller BASE tiles expose more parallel work at short M and reduce UB pressure.
BM_BASE16 = 16

BM_HOIST = 32
# Shared empirical cutoff: S = ceil(M / HOIST_BM) / P >= 0.25.
# B3 BASE/HOIST comparisons cover N128 through N4096 near this boundary.
# Prefer one rule across widths, accepting small local losses and the missed
# HOIST8 gain at N512/M72. This is a performance tradeoff, not a UB bound.
# Below one wave, S is a wave fraction, not iterations per active program.
HOIST_QUARTER_WAVE_DIVISOR = 4

# Keep the general BASE16 path within its existing BN512 envelope.
BASE16_MAX_N_GROUP = 512

# Match the resource budget used to validate the wide tiles. The UB getter
# can supply the platform default when the driver does not report a capacity.
MIN_FULL_TILE_UB_BYTES = 192 * 1024
WIDE_FT_VECTOR_CORES = 40
WIDE_FT_MIN_N_GROUP = 129
WIDE_FT_MAX_N_GROUP = 8192
# FP16 pre-gate RMSNorm was validated at BN1024 with BASE BM4.
WIDE_FP16_BLOCK_N = 1024

_MAX_I32_OFFSET = (1 << 31) - 1

WideRmsMode = Literal["bf16_post_gate", "fp16_pre_gate"]

# Each entry gives (BASE BM, HOIST BM) for BF16 RMSNorm with post-gating.
# BN is N_group rounded up to a power of two. One FP32 intermediate takes
# 4 * BN bytes per row or 4 * BM * BN bytes per tile. Peak UB also depends
# on live gate and reduction temporaries, alignment and buffer reuse, so the
# table uses compile and device results to qualify tiles.
#
# The BN2048, BN4096 and BN8192 probes started with 8192 elements per tile.
# BN8192 uses BASE BM1 because HOIST BM1 overflowed UB in the B4 compile probe.
_WIDE_BF16_ROW_TILES = MappingProxyType(
    {256: (16, 16), 512: (16, 8), 1024: (4, 4), 2048: (4, 4), 4096: (2, 2), 8192: (1, None)}
)


class DispatchConfigError(ValueError):
    """Raised when a selector input is invalid."""


def _is_positive_exact_int(value) -> bool:
    return type(value) is int and value > 0


def _validate_inputs(M, N_group, ngroups, runtime_p, ub_bytes) -> None:
    for name, value in (("M", M), ("N_group", N_group), ("ngroups", ngroups)):
        if not _is_positive_exact_int(value):
            raise DispatchConfigError(f"{name} must be a positive exact int")
    if runtime_p is not None and not _is_positive_exact_int(runtime_p):
        raise DispatchConfigError("runtime_p must be None or a positive exact int")
    if ub_bytes is not None and not _is_positive_exact_int(ub_bytes):
        raise DispatchConfigError("ub_bytes must be None or a positive exact int")


def _select_full_tile_launch(M: int, runtime_p: int, base_bm: int, hoist_bm: int | None) -> LaunchSpec:
    """Choose execution after the caller qualifies each candidate row tile."""
    if hoist_bm is not None:
        hoist_tiles = (M + hoist_bm - 1) // hoist_bm
        if HOIST_QUARTER_WAVE_DIVISOR * hoist_tiles >= runtime_p:
            return LaunchSpec("FT_PERSIST_HOIST", hoist_bm)
    return LaunchSpec("FT_BASE", base_bm)


def _select_wide_rms_launch(M: int, N_group: int, runtime_p: int, mode: WideRmsMode) -> LaunchSpec | None:
    block_n = 1 << (N_group - 1).bit_length()
    if mode == "bf16_post_gate":
        base_bm, hoist_bm = _WIDE_BF16_ROW_TILES[block_n]
    elif mode == "fp16_pre_gate" and block_n == WIDE_FP16_BLOCK_N:
        base_bm, hoist_bm = 4, None
    else:
        return None

    spec = _select_full_tile_launch(M, runtime_p, base_bm, hoist_bm)

    # Eligible operands and the allocated output have row stride N_group.
    # Include the masked lanes in the last row and column tiles.
    last_row = ((M + spec.block_m - 1) // spec.block_m) * spec.block_m - 1
    if last_row * N_group + block_n - 1 > _MAX_I32_OFFSET:
        return None
    return spec


def _select_layernorm_launch(
    M,
    N_group,
    ngroups,
    runtime_p,
    *,
    ub_bytes: int | None = None,
    wide_rms_mode: WideRmsMode | None = None,
) -> LaunchSpec:
    """Select a full-tile launch. The wrapper identifies eligible wide RMSNorm layouts."""
    _validate_inputs(M, N_group, ngroups, runtime_p, ub_bytes)
    if ngroups > 1 or runtime_p is None:
        return LaunchSpec("FT_BASE", 64)

    if N_group > 128:
        if ub_bytes is None or ub_bytes < MIN_FULL_TILE_UB_BYTES:
            return LaunchSpec("FT_BASE", 64)
        if (
            wide_rms_mode is not None
            and runtime_p == WIDE_FT_VECTOR_CORES
            and WIDE_FT_MIN_N_GROUP <= N_group <= WIDE_FT_MAX_N_GROUP
        ):
            spec = _select_wide_rms_launch(M, N_group, runtime_p, wide_rms_mode)
            if spec is not None:
                return spec
        if N_group <= BASE16_MAX_N_GROUP:
            return LaunchSpec("FT_BASE", BM_BASE16)
        return LaunchSpec("FT_BASE", 64)

    if N_group < 128:
        return LaunchSpec("FT_BASE", BM_BASE16)

    return _select_full_tile_launch(M, runtime_p, BM_BASE16, BM_HOIST)
