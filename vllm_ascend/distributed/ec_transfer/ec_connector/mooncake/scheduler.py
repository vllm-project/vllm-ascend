# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side admission for Mooncake encoder-cache transfers."""

from __future__ import annotations

import time
from collections import OrderedDict
from enum import Enum, auto
from typing import Any

from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
    _RESERVATION_TTL_SECONDS,
    MooncakeECConfig,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    ECMooncakeScheduler,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    TensorSpec,
)
from vllm.logger import logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import (
    MAX_POOL_FULL_TRANSFERS,
    AscendECMooncakeConnectorMetadata,
    AscendECMooncakeWorkerMetadata,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import LoadAckMailbox, LoadAckTransferTable
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.progress import MAX_PREFETCH_REQUESTS


class _StoreGetState(Enum):
    """Describe GET progress, terminal outcomes, and detached request ownership."""

    PENDING = auto()
    HIT = auto()
    MISS = auto()
    FAILED = auto()
    ABANDONED = auto()


class AscendECMooncakeScheduler(ECMooncakeScheduler):
    """Coordinate direct cache loads and asynchronous Store GETs."""

    def __init__(self, vllm_config: Any) -> None:
        """Initialize asynchronous GET admission budgets and request waiters."""
        super().__init__(vllm_config)
        ec_config = vllm_config.ec_transfer_config
        assert ec_config is not None
        extra = ec_config.ec_connector_extra_config
        self._store_get_enabled = self._cross_encoder_cache
        configured_bytes = int(extra.get("ascend_store_get_async_bytes", 2 * 1024**3))
        self._store_get_max_bytes = configured_bytes if configured_bytes > 0 else 0
        self._store_get_bytes = 0
        self._store_get_states: dict[str, _StoreGetState] = {}
        self._store_get_sizes: dict[str, int] = {}
        self._store_get_waiters: dict[str, set[str]] = {}
        self._store_get_to_dispatch: dict[str, TensorSpec] = {}
        self._store_get_to_consume: set[str] = set()
        self._store_get_to_recompute: set[str] = set()
        self._store_get_to_discard: set[str] = set()
        self._pool_full_transfers: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._pool_full_requests: set[str] = set()
        self._load_ack_mailbox: LoadAckMailbox | None = None
        self._load_ack_transfers: LoadAckTransferTable | None = None
        self._text_prefix_window = 0
        self._progress_while_waiting = False
        self._preload_while_waiting = False
        scheduler_config = vllm_config.scheduler_config
        kv_config = vllm_config.kv_transfer_config
        if self._is_consumer and not self._is_producer and kv_config is not None and kv_config.kv_role == "kv_producer":
            parallel_config = vllm_config.parallel_config
            ascend_scheduler_config = init_ascend_config(vllm_config).scheduler_config
            if parallel_config.pipeline_parallel_size > 1 and ascend_scheduler_config.enable_ec_mooncake_early_load_ack:
                self._initialize_load_acks(vllm_config)
            self._progress_while_waiting = ascend_scheduler_config.enable_ec_mooncake_wait_progress
            self._preload_while_waiting = ascend_scheduler_config.enable_ec_mooncake_wait_preload
            if self._preload_while_waiting and not self._progress_while_waiting:
                raise ValueError("Mooncake wait preload requires wait progress")
            if self._progress_while_waiting:
                if self._load_ack_mailbox is None or parallel_config.prefill_context_parallel_size != 1:
                    raise ValueError("Mooncake wait progress requires PP>1, PCP=1 and an active early-load ACK mailbox")
                logger.info("Mooncake EC wait progress enabled; wait preload=%s", self._preload_while_waiting)
            if (
                scheduler_config.enable_chunked_prefill
                and parallel_config.prefill_context_parallel_size == 1
                and ascend_scheduler_config.enable_ec_mooncake_text_prefix_overlap
            ):
                # Include positions that a speculative drafter can read past the chunk.
                lookahead = max(
                    1, getattr(vllm_config, "num_prefill_lookahead_tokens", vllm_config.num_speculative_tokens)
                )
                self._text_prefix_window = (
                    max(
                        scheduler_config.max_num_batched_tokens,
                        getattr(scheduler_config, "max_num_scheduled_tokens", None) or 0,
                    )
                    + lookahead
                )
                logger.info("Mooncake EC text-prefix overlap enabled with a %d-token window", self._text_prefix_window)

    def _initialize_load_acks(self, vllm_config: Any) -> None:
        config = MooncakeECConfig.from_vllm_config(vllm_config)
        shards = vllm_config.parallel_config.tensor_parallel_size
        try:
            self._load_ack_mailbox = LoadAckMailbox()
        except OSError as error:
            logger.warning("Mooncake EC cannot open a local load ACK socket: %s", error)
            return
        # Replace the empty base table before handling any request.
        self._load_ack_transfers = LoadAckTransferTable(config.pool_size, _RESERVATION_TTL_SECONDS, shards)
        self._transfers = self._load_ack_transfers
        logger.info("Mooncake EC early load ACK enabled for %d receiving TP ranks", shards)

    def _drain_push_notifications(self) -> None:
        super()._drain_push_notifications()
        if self._load_ack_mailbox is None or self._load_ack_transfers is None:
            return
        now = time.monotonic()
        for generation, rank in self._load_ack_mailbox.drain():
            completed = self._load_ack_transfers.acknowledge(generation, rank, now)
            if completed is not None:
                logger.debug("Mooncake EC acknowledged load %d early: %s", completed.number, completed.transfer_id)

    def _release_store_get(self, identifier: str) -> None:
        """Remove GET bookkeeping and return its admission byte budget."""
        self._store_get_bytes -= self._store_get_sizes.pop(identifier)
        del self._store_get_states[identifier]
        self._store_get_waiters.pop(identifier, None)

    def prepare_wait_loads(self, requests: Any) -> AscendECMooncakeConnectorMetadata | None:
        """Queue only live-request EC loads, without allocating tokens or KV.

        Use the same upstream admission and generation bookkeeping as a normal
        schedule. Bound each pass and keep at most one auxiliary RPC in flight.
        """
        examined = 0
        for request in requests:
            if request.status.name not in ("WAITING", "RUNNING", "PREEMPTED") or not request.mm_features:
                continue
            self.ensure_cache_available(request, request.num_computed_tokens - request.num_output_placeholders)
            examined += 1
            if examined >= MAX_PREFETCH_REQUESTS:
                break
        loads = [record.spec for record in self._transfers.take_loads_to_dispatch()]
        if not loads:
            return None
        assert self._load_ack_transfers is not None and self._load_ack_mailbox is not None
        assert all(spec is not None for spec in loads)
        return AscendECMooncakeConnectorMetadata(
            loads=loads,
            load_ack_address=self._load_ack_mailbox.address,
            load_generations={spec.transfer_id: self._load_ack_transfers.register_load(spec) for spec in loads},
        )

    def ensure_cache_available(self, request: Any, num_computed_tokens: int) -> bool:
        """Admit uncached images and gate requests until their GETs resolve."""
        upstream_ready = super().ensure_cache_available(request, num_computed_tokens)
        if request.request_id in self._pool_full_requests:
            return False
        if not self._store_get_enabled or not self._is_producer:
            return upstream_ready or self._can_prefill_text_prefix(request, num_computed_tokens)

        store_ready = True
        for index, feature in enumerate(request.mm_features):
            if feature.mm_position.offset + feature.mm_position.length <= num_computed_tokens:
                continue
            identifier = feature.identifier
            if feature.modality != "image" or identifier in self._local_cache:
                continue
            state = self._store_get_states.get(identifier)
            if state in (_StoreGetState.PENDING, _StoreGetState.ABANDONED):
                # An abandoned GET is still in flight. A new waiter reuses it
                # without a second dispatch or releasing its byte budget.
                self._store_get_states[identifier] = _StoreGetState.PENDING
                self._store_get_waiters[identifier].add(request.request_id)
                store_ready = False
                continue
            if state is not None:
                self._store_get_waiters[identifier].add(request.request_id)
                continue

            spec = self._encoder_output_spec(request, index)
            if self._store_get_bytes + spec.nbytes > self._store_get_max_bytes:
                # Bypassed items retain the existing synchronous Store path.
                continue
            self._store_get_states[identifier] = _StoreGetState.PENDING
            self._store_get_sizes[identifier] = spec.nbytes
            self._store_get_waiters[identifier] = {request.request_id}
            self._store_get_bytes += spec.nbytes
            self._store_get_to_dispatch[identifier] = spec
            store_ready = False
        return upstream_ready and store_ready

    def _note_awaiting_push(self, mm_hash: str, transfer_id: str, request_id: str, now: float) -> None:
        super()._note_awaiting_push(mm_hash, transfer_id, request_id, now)
        key = (transfer_id, mm_hash)
        deadline = self._pool_full_transfers.get(key)
        if deadline is None:
            return
        if deadline <= now:
            self._pool_full_transfers.pop(key)
            return
        record = self._transfers.get(transfer_id)
        if record is None or record.mm_hash != mm_hash:
            return
        if record.state is SchedulerTransferState.WAITING_EVENT:
            self._transfers.mark_unavailable(transfer_id, now)
            logger.warning(
                "EC Mooncake receiver pool rejected transfer_id=%s for mm_hash=%s, failing request_id=%s",
                transfer_id,
                mm_hash,
                request_id,
            )
        if record.state is SchedulerTransferState.UNAVAILABLE:
            self._pool_full_requests.add(request_id)

    def _can_prefill_text_prefix(self, request: Any, num_computed_tokens: int) -> bool:
        if not self._text_prefix_window or num_computed_tokens >= request.num_prompt_tokens:
            return False
        # Upstream has already queued all available loads. A forward can
        # carry them while computing text as long as no input position needs
        # an embedding in this window. Crossing an image still requires ACK.
        end = num_computed_tokens + self._text_prefix_window
        return all(
            feature.mm_position.offset >= end
            or feature.mm_position.offset + feature.mm_position.length <= num_computed_tokens
            for feature in request.mm_features
        )

    def update_state_after_alloc(self, request: Any, index: int) -> None:
        """Mark terminal results for worker consumption after cache allocation."""
        super().update_state_after_alloc(request, index)
        identifier = request.mm_features[index].identifier
        state = self._store_get_states.get(identifier)
        if state in (
            _StoreGetState.HIT,
            _StoreGetState.MISS,
            _StoreGetState.FAILED,
        ):
            self._store_get_to_consume.add(identifier)
            if state is not _StoreGetState.HIT:
                self._store_get_to_recompute.add(identifier)
            self._release_store_get(identifier)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> AscendECMooncakeConnectorMetadata:
        """Transfer queued GET commands to the worker for this scheduler step."""
        base = super().build_connector_meta(scheduler_output)
        metadata = AscendECMooncakeConnectorMetadata(
            **vars(base),
            store_get_requests=self._store_get_to_dispatch,
            store_get_consume=self._store_get_to_consume,
            store_get_recompute=self._store_get_to_recompute,
            store_get_discard=self._store_get_to_discard,
        )
        if self._load_ack_mailbox is not None and self._load_ack_transfers is not None and base.loads:
            metadata.load_ack_address = self._load_ack_mailbox.address
            metadata.load_generations = {
                spec.transfer_id: self._load_ack_transfers.register_load(spec) for spec in base.loads
            }
        self._store_get_to_dispatch = {}
        self._store_get_to_consume = set()
        self._store_get_to_recompute = set()
        self._store_get_to_discard = set()
        return metadata

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        """Apply worker outcomes and discard completed GETs with no waiters."""
        super().update_connector_output(connector_output)
        metadata = connector_output.ec_connector_worker_meta
        if not isinstance(metadata, AscendECMooncakeWorkerMetadata):
            return
        if self._load_ack_transfers is not None:
            now = time.monotonic()
            for generation in metadata.failed_load_generations:
                self._load_ack_transfers.apply_result(generation, failed=True, now=now)
            for generation in metadata.loaded_generations:
                self._load_ack_transfers.apply_result(generation, failed=False, now=now)
            for generation in metadata.reclaimed_generations:
                self._load_ack_transfers.reclaim_generation(generation, now)
        if metadata.pool_full_transfers:
            deadline = time.monotonic() + _RESERVATION_TTL_SECONDS
            for key in metadata.pool_full_transfers:
                self._pool_full_transfers[key] = deadline
                self._pool_full_transfers.move_to_end(key)
            while len(self._pool_full_transfers) > MAX_POOL_FULL_TRANSFERS:
                self._pool_full_transfers.popitem(last=False)
        outcomes = (
            (metadata.store_get_hits, _StoreGetState.HIT),
            (metadata.store_get_misses, _StoreGetState.MISS),
            (metadata.store_get_failures, _StoreGetState.FAILED),
        )
        for identifiers, state in outcomes:
            for identifier in identifiers:
                current = self._store_get_states.get(identifier)
                if current is _StoreGetState.PENDING:
                    self._store_get_states[identifier] = state
                elif current is _StoreGetState.ABANDONED:
                    self._store_get_to_discard.add(identifier)
                    self._release_store_get(identifier)

    def request_finished(self, request: Any) -> tuple[bool, dict[str, Any] | None]:
        """Detach a request while retaining ownership of any running GET."""
        result = super().request_finished(request)
        self._pool_full_requests.discard(request.request_id)
        for feature in request.mm_features:
            identifier = feature.identifier
            state = self._store_get_states.get(identifier)
            if state is None:
                continue
            waiters = self._store_get_waiters[identifier]
            waiters.discard(request.request_id)
            if waiters:
                continue
            if identifier in self._store_get_to_dispatch:
                del self._store_get_to_dispatch[identifier]
                self._release_store_get(identifier)
            elif state in (_StoreGetState.PENDING, _StoreGetState.ABANDONED):
                self._store_get_states[identifier] = _StoreGetState.ABANDONED
            else:
                self._store_get_to_discard.add(identifier)
                self._release_store_get(identifier)
        return result

    def has_pending_push_work(self) -> bool:
        """Keep scheduling while upstream pushes or asynchronous GETs need work."""
        # Terminal GET states may be gone before their commands reach the worker.
        return (
            super().has_pending_push_work()
            or bool(self._store_get_to_dispatch)
            or bool(self._store_get_to_consume)
            or bool(self._store_get_to_discard)
            or any(
                state in (_StoreGetState.PENDING, _StoreGetState.ABANDONED) for state in self._store_get_states.values()
            )
        )

    def close(self) -> None:
        if self._load_ack_mailbox is not None:
            self._load_ack_mailbox.close()
        super().close()
