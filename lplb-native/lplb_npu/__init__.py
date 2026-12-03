# SPDX-License-Identifier: MIT
# This file is part of the LPLB NPU port; see the LICENSE file in the repository root.

"""Python entry points of the LPLB NPU direct-launch operators.

Importing this package loads the compiled extension ``lplb_npu._C``, which
registers the ``torch.library`` namespace ``lplb_npu`` at static-initialisation
time (see ``csrc/ops/lplb/op_plugin/lplb_plugin.cpp`` and
``csrc/ops/solve/op_plugin/solve_plugin.cpp``).  The functions below are thin
wrappers around that namespace; all computation happens in the Ascend C kernels
launched by the plugins, never in Python.

The public API is the one fixed by the accepted black-box design
(``0.1-黑盒测试设计.md``):

* ``count_idx(idx, n_sms, block_dim=256) -> (Tensor, Tensor)``
* ``map_idx(mapping_idx, o_weight, local_workload_by_sm, o2r, phy2log,
  n_sms, block_dim=256) -> Tensor``
* ``solve(local_workload, r2o, phy2log, avail_num) ->
  (Tensor, Tensor)``
* ``Planner`` compatibility adapter (``planner.py``)
"""

from __future__ import annotations

import torch

from . import _C  # noqa: F401  (loads the .abi3.so and registers the operators)
from .planner import BLOCK_DIM, DEFAULT_N_SMS, Planner


__all__ = ['BLOCK_DIM', 'DEFAULT_N_SMS', 'Planner', 'count_idx', 'map_idx', 'solve', 'solve_fused']


def count_idx(
    idx: torch.Tensor,
    n_sms: int,
    block_dim: int = BLOCK_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count logical expert indices on the NPU.

    Args:
        idx: ``int64`` indices with values in ``[-1, 256)``; ``-1`` is ignored.
        n_sms: Number of launched blocks; also the number of output rows.
        block_dim: Alignment granularity of the segment split (default 256).

    Returns:
        ``(total, matrix)`` with shapes ``(256,)`` and ``(n_sms, 256)``, both
        ``int32`` on the device of ``idx``.  ``total`` excludes ``-1`` and row
        ``r`` of ``matrix`` is the inclusive prefix count of the first
        ``min(n, A * (r + 1))`` elements with ``A = align_up(ceil(n / n_sms),
        block_dim)``.
    """
    return torch.ops.lplb_npu.count_idx(idx, n_sms, block_dim)


def map_idx(
    mapping_idx: torch.Tensor,
    o_weight: torch.Tensor,
    local_workload_by_sm: torch.Tensor,
    o2r: torch.Tensor,
    phy2log: torch.Tensor,
    n_sms: int,
    block_dim: int = BLOCK_DIM,
) -> torch.Tensor:
    """Map logical expert indices to physical experts on the NPU.

    Args:
        mapping_idx: ``int64`` logical indices in ``[-1, 256)``; ``-1`` is kept.
        o_weight: ``float32`` of shape ``(n_group, group_size, dup_per_rank)``,
            e.g. ``(4, 8, 2)`` for the official CUBE_8P2E topology.
        local_workload_by_sm: ``int32`` prefix matrix ``(n_sms, 256)`` produced
            by :func:`count_idx` for the same ``mapping_idx`` and ``n_sms``.
        o2r: ``int32`` original-to-redundant indices of shape ``(8, 2)``.
        phy2log: ``int32`` physical-to-logical mapping of shape ``(320,)``.
        n_sms: Number of launched blocks matching ``local_workload_by_sm``.
        block_dim: Alignment granularity of the segment split (default 256).

    Returns:
        ``int64`` tensor with the same shape as ``mapping_idx``.
    """
    return torch.ops.lplb_npu.map_idx(
        mapping_idx,
        o_weight,
        local_workload_by_sm,
        o2r,
        phy2log,
        n_sms,
        block_dim,
    )


def solve(
    local_workload: torch.Tensor,
    r2o: torch.Tensor,
    phy2log: torch.Tensor,
    avail_num: torch.Tensor,
    refine_from: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve the per-group load-balancing LP on the NPU.

    Args:
        local_workload: ``int32`` contiguous workload statistics with shape
            ``(n_group, group_size, n_local_logical)`` and ``256`` elements in
            total (``N_LOGICAL``).
        r2o: ``int32`` original-to-redundant mapping of shape
            ``(group_size, dup_per_rank)``; ``(8,1)``, ``(8,2)``, ``(16,2)``,
            ``(32,1)`` and ``(32,2)`` are instantiated.  Non-contiguous views
            are accepted and made contiguous internally.
        phy2log: ``int32`` physical-to-logical mapping with
            ``n_group * group_size * n_physical_experts_per_rank`` entries and
            values in ``[0, 256)``; non-contiguous views are accepted.
        avail_num: ``int32`` counter with one element, accumulated in place by
            the number of groups that produced an available solution.
        refine_from: 1-based first IPM step that runs the iterative refinement
            and the compensated dual residual; earlier steps use a plain fp32
            vector residual and skip the second normal-equation solve (half
            cost per step).  ``1`` (default) keeps the original always-refined
            behaviour; ``5`` refines only the output step.


    Returns:
        ``(probs, global_workload)``: ``probs`` is ``float32`` with shape
        ``(n_group, group_size, dup_per_rank)`` (the 0.5 fallback of every
        unavailable group is already applied), ``global_workload`` is
        ``float32`` with the shape of ``local_workload`` and equals
        ``local_workload / max(local_workload)``.
    """
    return torch.ops.lplb_npu.solve(local_workload, r2o, phy2log, avail_num, refine_from)


def solve_fused(
    w_hist: torch.Tensor,
    wk_src: torch.Tensor,
    wk_idx: torch.Tensor,
    wk_scale: torch.Tensor,
    r2o: torch.Tensor,
    phy2log: torch.Tensor,
    avail_num: torch.Tensor,
    ow_slot: torch.Tensor,
    o_weight: torch.Tensor,
    n_local_logical: int,
    refine_from: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-op variant of :func:`solve` plus the caller-side glue.

    One operator replaces the planner's per-call torch chain (``wk`` build,
    solve, ``o_weight`` fill/scatter): the scale kernel builds ``wk`` from
    ``w_hist[wk_src] * wk_scale`` at ``wk_idx`` in-kernel, and the groups kernel
    additionally scatters the raw view-space ratios into
    ``o_weight[ow_slot]`` (pre-filled with the 0.5 fallback in-kernel).

    Args:
        w_hist: ``int32`` contiguous global workload, ``N_LOGICAL`` entries.
        wk_src: ``int32`` index of the source entry of every ``wk`` entry.
        wk_idx: ``int32`` scatter position of every ``wk`` entry
            (``[0, n_local_logical)``).
        wk_scale: ``float32`` multiplier of every ``wk`` entry (1.0 or the
            1/ndup out-of-domain share).
        r2o / phy2log / avail_num / refine_from: identical to :func:`solve`.
        ow_slot: ``int32`` permutation of ``[0, group_size * dup_per_rank)``:
            the ``o_weight`` position of every probs slot (``ow_idx`` reordered
            from edge order into probs-slot order by the caller).
        o_weight: ``float32`` ``group_size * dup_per_rank`` tensor, overwritten
            in place (fallback fill + raw view-space ratios).
        n_local_logical: ``N_LOGICAL / group_size`` (same value the plain path
            uses to reshape ``wk``).

    Returns:
        ``(probs, global_workload)`` with the same semantics as
        :func:`solve`, for parity tests and diagnostics; the caller's
        ``o_weight`` holds the view-space ratios consumed by ``map_idx``.
    """
    return torch.ops.lplb_npu.solve_fused(
        w_hist, wk_src, wk_idx, wk_scale, r2o, phy2log, avail_num, ow_slot, o_weight,
        n_local_logical, refine_from,
    )
