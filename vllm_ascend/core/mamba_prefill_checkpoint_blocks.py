# SPDX-License-Identifier: Apache-2.0
from collections.abc import Collection
from contextvars import ContextVar
from dataclasses import dataclass, field

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request


@dataclass(frozen=True)
class MambaPrefillCheckpointGroup:
    group_id: int
    block_size: int


@dataclass(frozen=True)
class MambaPrefillCheckpointPlan:
    request_id: str
    query_start: int
    query_end: int
    position: int
    groups: tuple[MambaPrefillCheckpointGroup, ...]

    @property
    def num_pages(self) -> int:
        return len(self.groups)


@dataclass
class MambaPrefillCheckpointStep:
    candidate: MambaPrefillCheckpointPlan | None = None
    plans: dict[str, MambaPrefillCheckpointPlan] = field(default_factory=dict)
    reservations: list["_Reservation"] = field(default_factory=list)


@dataclass
class _Reservation:
    reservation_id: int
    plan: MambaPrefillCheckpointPlan
    blocks: tuple[KVCacheBlock, ...]
    cancelled: bool = False


class MambaPrefillCheckpointManager:
    """Own all checkpoint pages for a request until completion or rollback."""

    def __init__(self, pool: BlockPool):
        self.pool = pool
        self._pending: dict[int, _Reservation] = {}
        self._next_reservation_id = 0
        # EngineCore retains each SchedulerOutput until update_from_output.
        self.step_reservations: dict[int, dict[int, str]] = {}
        self._native_retries: set[str] = set()

    def retry_native(self, request_id: str) -> None:
        self._native_retries.add(request_id)

    def take_native_retry(self, request_id: str) -> bool:
        if request_id not in self._native_retries:
            return False
        self._native_retries.remove(request_id)
        return True

    def reserve(self, plan: MambaPrefillCheckpointPlan) -> _Reservation | None:
        hash_size = self.pool.hash_block_size
        if not plan.query_start < plan.position < plan.query_end or plan.position % hash_size:
            raise ValueError("Checkpoint position must be inside the query and hash aligned")
        if (
            not plan.groups
            or len({group.group_id for group in plan.groups}) != plan.num_pages
            or any(group.block_size <= 0 or group.block_size % hash_size for group in plan.groups)
        ):
            raise ValueError("Checkpoint groups must be unique with hash-aligned block sizes")
        if plan.num_pages > self.pool.get_num_free_blocks():
            return None
        blocks = tuple(self.pool.get_new_blocks(plan.num_pages))
        reservation_id = self._next_reservation_id
        self._next_reservation_id += 1
        reservation = _Reservation(reservation_id, plan, blocks)
        self._pending[reservation_id] = reservation
        return reservation

    def take_mamba_prefill_checkpoints(
        self, step: MambaPrefillCheckpointStep, scheduled_req_ids: Collection[str]
    ) -> tuple[dict[int, dict[str, tuple[int, int]]], dict[int, str]]:
        """Drain the step's export targets and return the reservations retained for completion."""
        mamba_prefill_checkpoints = {}
        step_reservations = {}
        for reservation in step.reservations:
            plan = reservation.plan
            req_id = plan.request_id
            if req_id not in scheduled_req_ids:
                self.finish(reservation.reservation_id)
                continue
            offset = plan.position - plan.query_start
            for group, block in zip(plan.groups, reservation.blocks, strict=True):
                mamba_prefill_checkpoints.setdefault(group.group_id, {})[req_id] = (offset, block.block_id)
            step_reservations[reservation.reservation_id] = req_id
        step.reservations = []
        return mamba_prefill_checkpoints, step_reservations

    def discard(self, reservation_id: int) -> None:
        if reservation_id in self._pending:
            self.finish(reservation_id)

    def cancel_request(self, request_id: str) -> None:
        self._native_retries.discard(request_id)
        for reservation in self._pending.values():
            if reservation.plan.request_id == request_id:
                reservation.cancelled = True

    def finish(self, reservation_id: int, request: Request | None = None) -> bool:
        """Publish a completed request's pages, or release unpublished pages."""
        reservation = self._pending[reservation_id]
        if request is not None and reservation.plan.request_id != request.request_id:
            raise ValueError("Checkpoint completion belongs to another request")
        del self._pending[reservation_id]
        publish = request is not None and not reservation.cancelled
        plan, blocks = reservation.plan, reservation.blocks
        try:
            if request is not None and publish:
                for group, block in zip(plan.groups, blocks, strict=True):
                    self.pool.cache_partial_block(request, block, plan.position, group.group_id, group.block_size)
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


def checkpoint_pages(manager) -> MambaPrefillCheckpointManager:
    pages = getattr(manager, "_ascend_mamba_prefill_checkpoint_manager", None)
    if pages is None:
        pages = MambaPrefillCheckpointManager(manager.block_pool)
        manager._ascend_mamba_prefill_checkpoint_manager = pages
    return pages


mamba_checkpoint_step: ContextVar[MambaPrefillCheckpointStep | None] = ContextVar(
    "ascend_mamba_checkpoint_step", default=None
)
