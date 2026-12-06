# SPDX-License-Identifier: Apache-2.0
from collections.abc import Collection
from contextvars import ContextVar
from dataclasses import dataclass, field

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import Request


@dataclass(frozen=True)
class MambaPrefillCheckpointPlan:
    request_id: str
    query_start: int
    query_end: int
    checkpoint_position: int
    groups: tuple[MambaManager, ...]

    @property
    def num_pages(self) -> int:
        return len(self.groups)


@dataclass
class MambaPrefillCheckpointScheduleState:
    plans: dict[str, MambaPrefillCheckpointPlan] = field(default_factory=dict)
    reservations: list["_Reservation"] = field(default_factory=list)


@dataclass(eq=False)
class _Reservation:
    plan: MambaPrefillCheckpointPlan
    blocks: tuple[KVCacheBlock, ...]
    cancelled: bool = False


class MambaPrefillCheckpointBlocks:
    """Own all checkpoint pages for a request until completion or rollback."""

    def __init__(self, pool: BlockPool):
        self.pool = pool
        self._pending: set[_Reservation] = set()
        # EngineCore retains each SchedulerOutput until update_from_output.
        self.step_reservations: dict[int, list[_Reservation]] = {}

    def reserve(self, plan: MambaPrefillCheckpointPlan) -> _Reservation | None:
        hash_size = self.pool.hash_block_size
        if not plan.query_start < plan.checkpoint_position < plan.query_end or plan.checkpoint_position % hash_size:
            raise ValueError("Checkpoint position must be inside the query and hash aligned")
        if (
            not plan.groups
            or len({group.kv_cache_group_id for group in plan.groups}) != plan.num_pages
            or any(group.block_size <= 0 or group.block_size % hash_size for group in plan.groups)
        ):
            raise ValueError("Checkpoint groups must be unique with hash-aligned block sizes")
        if plan.num_pages > self.pool.get_num_free_blocks():
            return None
        blocks = tuple(self.pool.get_new_blocks(plan.num_pages))
        reservation = _Reservation(plan, blocks)
        self._pending.add(reservation)
        return reservation

    def take_mamba_prefill_checkpoints(
        self, schedule_state: MambaPrefillCheckpointScheduleState, scheduled_req_ids: Collection[str]
    ) -> tuple[dict[int, dict[str, tuple[int, int]]], list[_Reservation]]:
        """Drain the step's export targets and return the reservations retained for completion."""
        mamba_prefill_checkpoints = {}
        step_reservations = []
        for reservation in schedule_state.reservations:
            plan = reservation.plan
            req_id = plan.request_id
            if req_id not in scheduled_req_ids:
                self.finish(reservation)
                continue
            offset = plan.checkpoint_position - plan.query_start
            for group, block in zip(plan.groups, reservation.blocks, strict=True):
                mamba_prefill_checkpoints.setdefault(group.kv_cache_group_id, {})[req_id] = (offset, block.block_id)
            step_reservations.append(reservation)
        schedule_state.reservations = []
        return mamba_prefill_checkpoints, step_reservations

    def discard(self, reservation: _Reservation) -> None:
        if reservation in self._pending:
            self.finish(reservation)

    def cancel_request(self, request_id: str) -> None:
        for reservation in self._pending:
            if reservation.plan.request_id == request_id:
                reservation.cancelled = True

    def finish(self, reservation: _Reservation, request: Request | None = None) -> bool:
        """Publish a completed request's pages, or release unpublished pages."""
        if request is not None and reservation.plan.request_id != request.request_id:
            raise ValueError("Checkpoint completion belongs to another request")
        self._pending.remove(reservation)
        publish = request is not None and not reservation.cancelled
        plan, blocks = reservation.plan, reservation.blocks
        try:
            if request is not None and publish:
                for group, block in zip(plan.groups, blocks, strict=True):
                    self.pool.cache_partial_block(
                        request, block, plan.checkpoint_position, group.kv_cache_group_id, group.block_size
                    )
        except Exception:
            # The held pages belong exclusively to this reservation. Remove
            # any hashes published before a later group failed.
            for block in blocks:
                if block.block_hash is not None:
                    self.pool._maybe_evict_cached_block(block)
            raise
        finally:
            self.pool.free_blocks(blocks)
        return publish


def checkpoint_pages(manager) -> MambaPrefillCheckpointBlocks:
    pages = getattr(manager, "_ascend_mamba_prefill_checkpoint_blocks", None)
    if pages is None:
        pages = MambaPrefillCheckpointBlocks(manager.block_pool)
        manager._ascend_mamba_prefill_checkpoint_blocks = pages
    return pages


mamba_checkpoint_schedule_state: ContextVar[MambaPrefillCheckpointScheduleState | None] = ContextVar(
    "ascend_mamba_checkpoint_schedule_state", default=None
)
