from __future__ import annotations

import catlass.tla as tla

METADATA_ELEMENTS = 1024


METADATA_FIELDS = 8


LD_RECORD_START = 36


S2_TILE_TOKENS = 256


QUERY_ROWS = 6


LD_FIXED_COST = 6


ROW_BASE_COST = 20


_SCRATCH_RESERVED = 6


@tla.jit
def _qli_check_cu(cu: tla.Tensor, batch: tla.Constexpr[int]):
    """Validate cu prefix contents only."""
    ok = tla.Int64(1)
    if cu[0] != 0:
        ok = tla.Int64(0)
    b = tla.Int64(0)
    while b < tla.Int64(batch):
        if cu[b].to(tla.Int64) > cu[b + tla.Int64(1)].to(tla.Int64):
            ok = tla.Int64(0)
        b = b + tla.Int64(1)
    return ok


@tla.jit
def _qli_check_cu_used(
    cu: tla.Tensor,
    used: tla.Tensor,
    batch: tla.Constexpr[int],
):
    """Validate nondecreasing cu plus used inside each physical interval."""
    ok = _qli_check_cu(cu, batch)
    b = tla.Int64(0)
    while b < tla.Int64(batch):
        current = used[b].to(tla.Int64)
        if current < tla.Int64(0):
            ok = tla.Int64(0)
        if current > cu[b + tla.Int64(1)].to(tla.Int64) - cu[b].to(tla.Int64):
            ok = tla.Int64(0)
        b = b + tla.Int64(1)
    return ok


@tla.jit
def _qli_check_nonnegative(used: tla.Tensor, batch: tla.Constexpr[int]):
    """Validate a seqused vector without cu boundaries."""
    ok = tla.Int64(1)
    b = tla.Int64(0)
    while b < tla.Int64(batch):
        if used[b].to(tla.Int64) < tla.Int64(0):
            ok = tla.Int64(0)
        b = b + tla.Int64(1)
    return ok
