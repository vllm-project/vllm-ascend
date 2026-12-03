from __future__ import annotations

import catlass.tla as tla

METADATA_ELEMENTS = 1024


METADATA_FIELDS = 8


LD_RECORD_START = 36


LD_RECORD_COUNT = METADATA_ELEMENTS // METADATA_FIELDS - LD_RECORD_START - 1


QUERY_ROWS = 6


S1_TASK_FIELDS = 8


CONTROL_SLOTS = 8


MAX_TOPK = 8192


TASK_Q_START = 0


TASK_Q_ROWS = 1


TASK_K_BASE = 2


TASK_K_LEN = 3


TASK_BATCH = 4


TASK_WORKER = 5


TASK_TILE_BEGIN = 6


TASK_TILE_END = 7


CONTROL_SEG_COUNT = 0


CONTROL_TASK_COUNT = 1


CONTROL_SLOT_COUNT = 2


CONTROL_OVERFLOW = 3


@tla.jit
def _qli_plan_visible(
    actual: tla.Int64,
    residual: tla.Int64,
    used_q: tla.Int64,
    query_offset: tla.Int64,
    active: tla.Int64,
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
):
    """Group-level visible length, identical to cannBot ``__call__``."""
    if tla.const_expr(mask_mode == 3):
        numerator = actual * tla.Int64(cmp_ratio) + residual - used_q + query_offset + active
        visible = tla.Int64(0)
        if numerator > tla.Int64(0):
            visible = numerator // tla.Int64(cmp_ratio)
        if visible > actual:
            visible = actual
        if active == tla.Int64(0):
            visible = tla.Int64(0)
    else:
        visible = actual
        if active == tla.Int64(0):
            visible = tla.Int64(0)
    return visible


@tla.jit
def _qli_plan_row_visible(
    actual: tla.Int64,
    residual: tla.Int64,
    used_q: tla.Int64,
    query_offset: tla.Int64,
    row: tla.Int64,
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
):
    """Per-row visible length, identical to ``_compute_nonempty_task``."""
    if tla.const_expr(mask_mode == 3):
        numerator = actual * tla.Int64(cmp_ratio) + residual - used_q + query_offset + row + tla.Int64(1)
        value = tla.Int64(0)
        if numerator > tla.Int64(0):
            value = numerator // tla.Int64(cmp_ratio)
        if value > actual:
            value = actual
    else:
        value = actual
    return value


@tla.jit
def _qli_plan_sequence(
    cu_seqlens_q: tla.Tensor,
    cu_seqlens_k: tla.Tensor,
    seqused_q: tla.Tensor,
    seqused_k: tla.Tensor,
    cmp_residual_k: tla.Tensor,
    b: tla.Int64,
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
):
    """Read one batch's Q/K extents exactly like the cannBot task loop."""
    q_begin = tla.Int64(0)
    q_end = tla.Int64(total_q)
    if tla.const_expr(has_cuq):
        q_begin = cu_seqlens_q[b].to(tla.Int64)
        q_end = cu_seqlens_q[b + tla.Int64(1)].to(tla.Int64)
    used_q = q_end - q_begin
    if tla.const_expr(has_squ):
        used_q = seqused_q[b].to(tla.Int64)
    actual_s2 = tla.Int64(capacity)
    if tla.const_expr(has_sku):
        actual_s2 = seqused_k[b].to(tla.Int64)
    else:
        if tla.const_expr(has_cuk):
            actual_s2 = cu_seqlens_k[b + tla.Int64(1)].to(tla.Int64) - cu_seqlens_k[b].to(tla.Int64)
    residual = tla.Int64(0)
    if tla.const_expr(has_residual):
        residual = cmp_residual_k[b].to(tla.Int64)
    return q_begin, q_end, used_q, actual_s2, residual


@tla.jit
def _qli_plan_offset(
    cu_seqlens_q: tla.Tensor,
    b: tla.Int64,
    has_cuq: tla.Constexpr[bool],
):
    """Query row begin of one batch (0 when no cu_seqlens_q is supplied)."""
    value = tla.Int64(0)
    if tla.const_expr(has_cuq):
        value = cu_seqlens_q[b].to(tla.Int64)
    return value


@tla.jit
def _qli_plan_k_base(
    cu_seqlens_k: tla.Tensor,
    b: tla.Int64,
    has_cuk: tla.Constexpr[bool],
):
    """TND token base of one batch; PA always uses 0."""
    value = tla.Int64(0)
    if tla.const_expr(has_cuk):
        value = cu_seqlens_k[b].to(tla.Int64)
    return value


def _total_groups_upper(total_q: int, batch_size: int, query_rows: int) -> int:
    """Static upper bound on the scheduler group count."""
    return (total_q + query_rows - 1) // query_rows + batch_size


def _plan_capacities(total_q: int, batch_size: int, workers: int, query_rows: int):
    """Return ``(total_groups_upper, max_tasks, max_segments, max_slots)``.

    Each worker touches at most ``groups_touched + 2`` groups (one partial
    first group, one partial last group and any number of complete groups),
    so all (worker, group) pairs fit in ``groups + 2 * workers``.  Each split
    group gets one partial slot per writer and every worker writes at most two
    partial slots, so ``4 * workers + 4`` is a comfortable slot bound.
    """
    groups_upper = _total_groups_upper(total_q, batch_size, query_rows)
    max_entries = groups_upper + 2 * workers + 4
    max_slots = 4 * workers + 4
    return groups_upper, max_entries, max_entries, max_slots
