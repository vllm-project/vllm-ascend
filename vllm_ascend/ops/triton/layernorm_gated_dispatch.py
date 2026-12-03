"""Select gated LayerNorm row tiles and execution from qualified resource estimates."""

from __future__ import annotations

from typing import Literal, NamedTuple


class LaunchSpec(NamedTuple):
    impl: Literal["FT_BASE", "FT_PERSIST_HOIST"]
    block_m: int


# Empirical performance caps, independent of the resource estimate below.
# Short workloads favor smaller BASE tiles; HOIST reuses parameters across row tiles.
BASE_BM_CAP = 16
HOIST_BM_CAP = 32

# Resource estimates are calibrated against B3 evidence, independently of P.
# P comes from the initialized runtime; it controls workload selection and grid.
# The existing UB getter may supply its compatibility default, not SoC identity.
# Larger reported capacities do not expand the calibrated budget or mode scope.
CALIBRATED_UB_BYTES = 192 * 1024
# Each route's width feasibility follows its estimate; no separate BN whitelist.
# At BN16384 even the lightest BM1 exceeds the budget: BASE 264 / HOIST 328 KiB.

# Effective working-set model in bytes, not exact compiler allocation or a bound:
# F = 4*BM*BN (FP32 matrix), V = 4*BN (parameter vector), and C = dtype_size*BM*BN
# for FP16/BF16 activation conversion; C=0 for native FP32 activations.
# Parameter vectors compute in FP32 regardless of their storage dtype; an FP32
# weight must not turn a BF16 activation tile into an FP32-input estimate.
# BASE  = (3+z)*F + (1+z*(1-p))*C + (1+b)*V + R
# HOIST = (5+2*z+b)*F + (1+int(z or b))*C + R
# z/b/p mean gate/bias/normalize-before-gate. Coefficients summarize live stages
# and backend reuse assumptions, calibrated against compile/device evidence.
# HOIST's broadcast parameters are included in F; do not count them again as V.
# R covers unmodeled statistics, alignment and scratch. 8 KiB is an empirical
# reserve, not a measured fixed compiler overhead or a uniquely fitted value.
UB_RESERVE_BYTES = 8 * 1024

# Shared empirical performance cutoff: S = ceil(M / HOIST_BM) / P >= 0.25.
# B3 comparisons and boundary probes favor one rule over per-width exceptions.
# This accepts local tradeoffs; it is neither a UB limit nor universal optimality.
# Below one wave, S is a wave fraction, not iterations per active program.
HOIST_QUARTER_WAVE_DIVISOR = 4
_MAX_I32_OFFSET = (1 << 31) - 1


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


def _estimate_ub_bytes(bm, bn, element_size, has_gate, has_bias, norm_before_gate, *, hoist):
    fp32_tile = 4 * bm * bn
    parameter_vector = 4 * bn
    conversion_tile = 0 if element_size == 4 else element_size * bm * bn
    gate, bias, post_gate = int(has_gate), int(has_bias), int(norm_before_gate)
    if hoist:
        return (5 + 2 * gate + bias) * fp32_tile + (1 + int(has_gate or has_bias)) * conversion_tile + UB_RESERVE_BYTES
    return (
        (3 + gate) * fp32_tile
        + (1 + gate * (1 - post_gate)) * conversion_tile
        + (1 + bias) * parameter_vector
        + UB_RESERVE_BYTES
    )


def _select_block_m(bn, element_size, has_gate, has_bias, norm_before_gate, *, hoist):
    """Choose the largest power-of-two BM within the calibrated UB budget.

    Args:
        bn: Column tile, rounded up from the per-group width to a power of two.
        element_size: Activation storage bytes (2 or 4), not parameter precision.
        has_gate: Whether a gate tensor is present.
        has_bias: Whether a bias tensor is present.
        norm_before_gate: True for normalization followed by gating.
        hoist: Use the HOIST estimate and BM cap if true; otherwise use BASE.

    Returns:
        The largest fitting BM up to the selected cap, or None if even BM1 fails.
    """
    bm = HOIST_BM_CAP if hoist else BASE_BM_CAP
    while bm >= 1:
        if (
            _estimate_ub_bytes(bm, bn, element_size, has_gate, has_bias, norm_before_gate, hoist=hoist)
            <= CALIBRATED_UB_BYTES
        ):
            return bm
        bm //= 2
    # If even BM1 does not fit, the route is unavailable; never force a BM1 clamp.
    return None


def _offsets_fit(M, bn, bm, row_strides, *, group_size, ngroups):
    if bm is None:
        return False
    last_row = ((M + bm - 1) // bm) * bm - 1
    # Every BASE program owns one group. Bound its parameter/data group offset
    # and group-major statistics, including masked row/column lanes.
    last_column = (ngroups - 1) * group_size + bn - 1
    last_statistic = (ngroups - 1) * M + last_row
    return (
        last_statistic <= _MAX_I32_OFFSET
        and last_column <= _MAX_I32_OFFSET
        and all(
            type(stride) is int and stride >= 0 and last_row * stride + last_column <= _MAX_I32_OFFSET
            for stride in row_strides
        )
    )


def _select_full_tile_launch(M: int, runtime_p: int, base_bm: int, hoist_bm: int | None) -> LaunchSpec:
    if hoist_bm is not None and HOIST_QUARTER_WAVE_DIVISOR * ((M + hoist_bm - 1) // hoist_bm) >= runtime_p:
        return LaunchSpec("FT_PERSIST_HOIST", hoist_bm)
    return LaunchSpec("FT_BASE", base_bm)


def _select_layernorm_launch(
    M,
    N_group,
    ngroups,
    runtime_p,
    *,
    ub_bytes: int | None = None,
    base_eligible: bool = False,
    hoist_eligible: bool = False,
    element_size: int = 2,
    has_gate: bool = True,
    has_bias: bool = False,
    norm_before_gate: bool = True,
    row_strides: tuple[int, ...] | None = None,
) -> LaunchSpec:
    """Qualify modes, estimate each tile independently, then apply one workload rule."""
    _validate_inputs(M, N_group, ngroups, runtime_p, ub_bytes)
    fallback = LaunchSpec("FT_BASE", 64)
    if runtime_p is None or ub_bytes is None or ub_bytes < CALIBRATED_UB_BYTES:
        return fallback
    if type(element_size) is not int or element_size not in (2, 4):
        return fallback

    bn = 1 << (N_group - 1).bit_length()
    if not base_eligible:
        return fallback
    strides = (ngroups * N_group,) * (3 if has_gate else 2) if row_strides is None else row_strides
    if len(strides) != (3 if has_gate else 2):
        raise DispatchConfigError("row strides must describe x, out and the optional gate")

    base_bm = _select_block_m(bn, element_size, has_gate, has_bias, norm_before_gate, hoist=False)
    hoist_bm = (
        _select_block_m(bn, element_size, has_gate, has_bias, norm_before_gate, hoist=True)
        if hoist_eligible and ngroups == 1
        else None
    )
    if not _offsets_fit(M, bn, base_bm, strides, group_size=N_group, ngroups=ngroups):
        return fallback
    if not _offsets_fit(M, bn, hoist_bm, strides, group_size=N_group, ngroups=ngroups):
        hoist_bm = None
    return _select_full_tile_launch(M, runtime_p, base_bm, hoist_bm)
