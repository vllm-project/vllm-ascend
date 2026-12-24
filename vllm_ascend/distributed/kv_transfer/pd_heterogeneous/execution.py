"""Execution boundary for plans produced by the heterogeneous planner."""

from __future__ import annotations

from .transfer_contract import Bucket, TransferPlan


class TransferPlanExecutor:
    """Keep plan execution behind a backend-neutral V2 boundary."""

    @staticmethod
    def execute(
        plan: TransferPlan,
        pp_rank: int,
        pcp_rank: int,
        tp_rank: int,
        entries: Bucket,
    ) -> None:
        plan.execute(pp_rank, pcp_rank, tp_rank, entries)
