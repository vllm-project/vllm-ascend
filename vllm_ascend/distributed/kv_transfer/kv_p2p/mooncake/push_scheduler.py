# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Layerwise proxy dispatch and scheduler metadata service for Mooncake Push."""

import threading
import time
from collections.abc import Mapping
from functools import cached_property
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import msgspec
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.request import RequestStatus

from vllm_ascend.core.single_type_kv_cache_manager import HiSparsePushWindowManager
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    GET_META_MSG,
    MooncakeBaseConnectorScheduler,
    MooncakeMetadataThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_bootstrap import (
    GET_PREFILL_WORKERS,
    PrefillDiscovery,
    PrefillSnapshot,
    register_prefill_workers,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import MooncakeMetaserverClient
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


class MooncakePushMetadataThread(MooncakeMetadataThread):
    """D metadata service with startup confirmation and engine validation."""

    def start(self) -> None:
        super().start()
        if not self.ready_event.wait(timeout=10):
            self.shutdown()
            raise TimeoutError("Timed out starting Push scheduler metadata thread")
        if self.error is not None:
            raise RuntimeError("Mooncake scheduler metadata thread failed") from self.error

    def _handle_message(self, message: tuple) -> bytes | None:
        if message != (GET_META_MSG, self.engine_id):
            return msgspec.msgpack.encode({"error": "Expected metadata query for this engine"})
        return super()._handle_message(message)


class MooncakePrefillBootstrapThread(MooncakePushMetadataThread):
    """Use the core's worker handshake as the only registration path."""

    def __init__(self, *args: Any, dp_rank: int, **kwargs: Any) -> None:
        self.dp_rank = dp_rank
        self._registration: tuple[PrefillSnapshot, bytes] | None = None
        super().__init__(*args, **kwargs)

    def update_metadata(self, metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata]) -> None:
        # The base constructor calls this once before binding. A wake-up may
        # deliver a second snapshot to an already running service.
        try:
            stages = self._merge_metadata_by_pp_rank(metadata)
            workers = register_prefill_workers(stages, metadata.values())
            if self._registration is not None and self._registration[0].workers == workers:
                return
            snapshot = PrefillSnapshot(
                engine_id=self.engine_id,
                generation=uuid4().hex,
                dp_rank=self.dp_rank,
                pp_size=self.pp_size,
                pcp_size=self.pcp_size,
                tp_size=self.tp_size,
                dcp_size=self.dcp_size,
                workers=workers,
            )
            self._registration = (snapshot, msgspec.msgpack.encode(snapshot))
        except Exception:
            # Never serve a previous rank set after a failed re-registration.
            self._registration = None
            raise

    def _handle_message(self, message: tuple) -> bytes:
        registration = self._registration
        if len(message) != 2 or message[0] != GET_PREFILL_WORKERS or registration is None:
            return msgspec.msgpack.encode({"error": "Prefill discovery unavailable"})
        snapshot, payload = registration
        return msgspec.msgpack.encode(snapshot.generation) if message[1] == snapshot.generation else payload


class MooncakePushConnectorScheduler(MooncakeBaseConnectorScheduler):
    """Publish D allocations through the layerwise proxy; track P sends."""

    delay_free = True

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: "KVCacheConfig") -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._window_alignment, self._retained_window_groups = self._resolve_retained_window_groups()
        self._metadata_thread: MooncakePushMetadataThread | None = None
        self._reqs_pending_recv: dict[str, tuple[Request, BlockIds, int]] = {}
        self._reqs_need_send_layerwise: dict[str, tuple[Request, BlockIds, int]] = {}
        self._reqs_sent_to_worker: set[str] = set()
        self._reqs_need_send: dict[str, float] = {}
        self._reqs_pending_send: dict[str, float] = {}
        self._reqs_aborted: dict[str, dict[str, Any]] = {}
        self._remote_worker_addresses: tuple[tuple[int, int, int, str], ...] = ()
        self._publish_prefill = False
        self.prefill_discovery: PrefillDiscovery | None = None
        if self.kv_transfer_config.is_kv_producer:
            enabled = self.kv_transfer_config.get_from_extra_config("use_layerwise_bootstrap", False)
            if not isinstance(enabled, bool):
                raise ValueError("use_layerwise_bootstrap must be a boolean")
            self._publish_prefill = enabled
        else:
            address = self.kv_transfer_config.get_from_extra_config("prefill_bootstrap_address", None)
            if address is not None:
                self.prefill_discovery = PrefillDiscovery(address)
        self.metaserver_client = MooncakeMetaserverClient() if self.kv_transfer_config.is_kv_consumer else None

    def on_new_request(self, request: "Request") -> None:
        super().on_new_request(request)
        params = request.kv_transfer_params
        if (
            self.prefill_discovery is not None
            and params
            and params.get("do_remote_prefill")
            and not params.get("do_virtual")
        ):
            # Only warm discovery. The D-first allocation callback remains authoritative.
            self.prefill_discovery.warm()

    def shutdown(self) -> None:
        if self.prefill_discovery is not None:
            self.prefill_discovery.shutdown()
            self.prefill_discovery = None
        try:
            if self.metaserver_client is not None:
                self.metaserver_client.shutdown()
        finally:
            self.metaserver_client = None
            if self._metadata_thread is not None:
                try:
                    self._metadata_thread.shutdown()
                finally:
                    self._metadata_thread = None

    def on_new_request(self, request: "Request") -> None:
        super().on_new_request(request)
        params = request.kv_transfer_params
        if not params or not params.get("do_remote_decode"):
            return
        start = params.get("retained_window_start")
        if start is None:
            return
        if type(start) is not int or not 0 <= start <= request.num_prompt_tokens:
            raise ValueError("Invalid Push retained Window start")
        if get_layerwise_reuse_backing_bytes(self.kv_cache_config) is not None:
            # AscendStore caps the pool probe and local APC together. A request
            # cap would disable the reads needed to restore displaced layers.
            return
        # Core's request cap bounds local reuse and suppresses external prefix
        # reads. Recompute from the safe endpoint without selecting a different
        # scheduler for the whole prefill engine.
        limit = request.prefix_cache_hit_limit
        request.prefix_cache_hit_limit = start if limit is None else min(start, limit)

    def _resolve_retained_window_groups(self) -> tuple[int, tuple[tuple[int, int], ...]]:
        """Identify HiSparse Window groups expanded across a coarser prefix alignment."""
        cache_config = getattr(self.vllm_config, "cache_config", None)
        if not (
            self.kv_transfer_config.is_kv_consumer
            and getattr(cache_config, "enable_prefix_caching", False)
            and self.vllm_config.attention_config.hisparse_config is not None
        ):
            return 0, ()
        from vllm_ascend.hisparse.layout import get_hisparse_prefix_alignment

        alignment = get_hisparse_prefix_alignment(self.kv_cache_groups, self.dcp_size)
        retained = tuple(
            (index, group.block_size)
            for index, group in enumerate(self.kv_cache_groups)
            if group.prefix_cacheable
            and isinstance(params := group.manager_config.params, SlidingWindowManager.Params)
            and group.block_size * (self.dcp_size if group.dcp_sharded else 1)
            < alignment
            <= params.extra_retained_tokens
        )
        return (alignment, retained) if retained else (0, ())

    @cached_property
    def _can_filter_window_pages(self) -> bool:
        """The sender can omit pages only when we can reproduce Core's cache mask."""
        return self.kv_cache_config.cache_hit_alignment_tokens == self._window_alignment and all(
            getattr(self.kv_cache_groups[g], "manager_cls", None) in (SlidingWindowManager, HiSparsePushWindowManager)
            for g, _ in self._retained_window_groups
        )

    def _retained_window_transfer_start(self, block_ids: BlockIds, local: int, end: int) -> int:
        """Fallback for layouts without a native replay mask: transfer every allocated page."""
        start = end
        for group, size in self._retained_window_groups:
            ids = block_ids[group]
            stop = cdiv(end, size)
            if len(ids) < stop:
                raise ValueError("Truncated Push Window destination table")
            for index in range(local // size, stop):
                if ids[index]:
                    start = min(start, index * size)
                    break
            else:
                raise ValueError(f"No Push Window destination for group {group}")
        return start

    def _plan_window_transfer(
        self, request: "Request", transfer_ids: BlockIds, local: int, external: int
    ) -> tuple[int, int]:
        """Select only the pages D can publish or read, without changing its allocation."""
        alignment = self._window_alignment
        lookahead = self.vllm_config.num_hash_lookahead_tokens
        checkpoint = max(request.num_prompt_tokens - max(1, lookahead), 0) // alignment * alignment
        end = local + external
        if end != request.num_prompt_tokens - 1 or not self._can_filter_window_pages:
            return self._retained_window_transfer_start(transfer_ids, local, end), checkpoint

        boundaries = replay_boundaries(request.num_prompt_tokens, lookahead)
        if request.shared_prefix_boundary:
            boundaries = (*boundaries, request.shared_prefix_boundary)
        limit = checkpoint
        for group_id, size in self._retained_window_groups:
            group = self.kv_cache_groups[group_id]
            ids = transfer_ids[group_id]
            first = max(local // size, (end - group.sliding_window_reach) // size)
            stop = cdiv(end, size)
            if len(ids) < stop:
                raise ValueError("Truncated Push Window destination table")
            mask = HiSparsePushWindowManager.reachable_block_mask(
                start_block=first,
                end_block=end // size,
                alignment_tokens=alignment,
                block_size=size,
                manager_config=group.manager_config,
                retention_interval=self.kv_cache_config.prefix_cache_retention_interval,
                reachable_boundaries=boundaries,
            )
            # P can resume at a checkpoint: its hit already backs the preceding
            # sliding_window - 1 tokens. Include the live tail for D's first step.
            history = group.manager_config.params.sliding_window - 1
            live = (end - history) // size
            history_pages = cdiv(history, size)
            for index in range(first, stop):
                if index < live and mask is not None and not mask[index - first]:
                    ids[index] = 0
                    continue
                if not ids[index]:
                    raise ValueError(f"Missing Push Window destination: group={group_id}, page={index}")
                # Earlier shared or periodic boundaries can also constrain P's hit.
                limit = min(limit, (index + history_pages) * size)
        return limit, checkpoint

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int) -> None:
        """Track P source allocations or queue D receives for worker metadata."""
        params = request.kv_transfer_params
        if self.kv_transfer_config.is_kv_producer:
            if not params or not params.get("do_remote_decode"):
                return
            if params["remote_num_external_tokens"] == 0:
                return
            self._reqs_need_send_layerwise[request.request_id] = (
                request,
                tuple(list(group) for group in blocks.get_block_ids()),
                num_external_tokens,
            )
        else:
            if not params or not params.get("do_remote_prefill"):
                return
            params.pop("retained_window_start", None)
            if num_external_tokens > 0:
                self._reqs_pending_recv[request.request_id] = (
                    request,
                    tuple(list(group) for group in blocks.get_block_ids()),
                    num_external_tokens,
                )
            params["do_remote_prefill"] = False
            if params.get("do_virtual", False):
                # Health probes complete locally without dispatching P through the proxy.
                return
            assert self.metaserver_client is not None
            # The proxy matches external IDs; workers retain the full D ID.
            external_request_id = request.request_id[:-9]
            # D may replay the last prompt token. Align the published table's
            # endpoint with the KV range requested from P, excluding that token.
            remote_blocks = self._get_transfer_block_ids(
                blocks.get_block_ids(), params["num_computed_tokens"] + num_external_tokens
            )
            window_params = {}
            if num_external_tokens > 0 and self._retained_window_groups:
                # Push normally sends only the SWA suffix. Plan with absolute
                # indices first so earlier checkpoints are not clipped away.
                full_blocks = blocks.get_block_ids()
                end = params["num_computed_tokens"] + num_external_tokens
                for group_id, size in self._retained_window_groups:
                    remote_blocks[group_id][:] = full_blocks[group_id][: cdiv(end, size)]
                try:
                    limit, checkpoint = self._plan_window_transfer(
                        request, remote_blocks, params["num_computed_tokens"], num_external_tokens
                    )
                except ValueError as exc:
                    self.metaserver_client.record_dispatch_failure(request.request_id, exc, not_dispatched=True)
                    return
                params["retained_window_start"] = limit
                window_params = dict(
                    retained_window_start=limit,
                    retained_window_groups=tuple(index for index, _ in self._retained_window_groups),
                    prefix_cache_checkpoint_tokens=checkpoint,
                )
            message = dict(
                request_id=external_request_id,
                remote_request_id=request.request_id,
                token_ids=[],
                do_remote_prefill=False,
                do_remote_decode=True,
                remote_block_ids=tuple(tuple(group) for group in remote_blocks),
                remote_block_size=self.group_block_size,
                remote_engine_id=self.engine_id,
                remote_host=self.side_channel_host,
                remote_port=self.side_channel_port,
                remote_tp_size=self.tp_size,
                remote_pp_size=self.pp_size,
                remote_pcp_size=self.pcp_size,
                remote_dcp_size=self.dcp_size,
                remote_num_computed_tokens=params["num_computed_tokens"],
                remote_num_external_tokens=num_external_tokens,
                remote_worker_addresses=self._remote_worker_addresses,
                **window_params,
            )
            self.metaserver_client.submit(request.request_id, params.get("metaserver"), message)

    def build_connector_meta(self, scheduler_output: "SchedulerOutput") -> MooncakeConnectorMetadata:
        meta = MooncakeConnectorMetadata()
        if self.kv_transfer_config.is_kv_producer:
            # TODO: propagate P preemption to workers and retire the old transfer
            # before core reuses its blocks; resumed requests need fresh progress.
            # Updating resumed block IDs alone does not provide that handshake.
            # Ordinary request cancellation is handled by request_finished below.
            # The current deployment assumes P requests are not preempted.
            cached_reqs = scheduler_output.scheduled_cached_reqs
            num_computed_tokens = dict(zip(cached_reqs.req_ids, cached_reqs.num_computed_tokens))
            for req in scheduler_output.scheduled_new_reqs:
                num_computed_tokens[req.req_id] = req.num_computed_tokens
            for req_id, new_blocks in zip(cached_reqs.req_ids, cached_reqs.new_block_ids):
                if req_id not in self._reqs_need_send_layerwise:
                    continue
                request, block_ids, num_external_tokens = self._reqs_need_send_layerwise[req_id]
                if new_blocks is not None:
                    block_ids = tuple(old + new for old, new in zip(block_ids, new_blocks, strict=True))
                    self._reqs_need_send_layerwise[req_id] = request, block_ids, num_external_tokens
            for req_id, num_scheduled_tokens in scheduler_output.num_scheduled_tokens.items():
                if req_id not in self._reqs_need_send_layerwise or req_id in self._reqs_need_send:
                    continue
                request, block_ids, num_external_tokens = self._reqs_need_send_layerwise[req_id]
                local_num_computed_tokens = num_computed_tokens[req_id]
                if local_num_computed_tokens >= request.num_prompt_tokens:
                    continue
                local_blocks = self._get_transfer_block_ids(block_ids, request.num_prompt_tokens)
                if request.kv_transfer_params.get("retained_window_start") is not None:
                    # Keep absolute indices for chunked Window sends. Other groups
                    # still use the normal speculative-tail clipping.
                    for index, group in enumerate(self.kv_cache_groups):
                        if isinstance(group.manager_config.params, SlidingWindowManager.Params):
                            local_blocks[index][:] = block_ids[index]
                meta.add_new_push_send_req(
                    request_id=req_id,
                    # Match D's transfer table: the final Mamba block must be
                    # the prompt state, not a speculative lookahead block.
                    local_block_ids=local_blocks,
                    num_prompt_tokens=request.num_prompt_tokens,
                    num_computed_tokens=local_num_computed_tokens,
                    num_scheduled_tokens=min(
                        num_scheduled_tokens, request.num_prompt_tokens - local_num_computed_tokens
                    ),
                    kv_transfer_params=request.kv_transfer_params,
                    num_external_tokens=num_external_tokens,
                )
                self._reqs_sent_to_worker.add(req_id)
            # These notifications must also be delivered in connector-only steps.
            meta.requests_to_send = self._reqs_pending_send
            self._reqs_pending_send = {}
            meta.push_aborted_requests = self._reqs_aborted
            self._reqs_aborted = {}
            # P layer hooks need request state before forward, including steps
            # that only drain outstanding transfers or process cancellations.
            if self._reqs_need_send_layerwise or meta.requests_to_send or meta.push_aborted_requests:
                scheduler_output.has_sync_kv_loads = True

        else:
            # Poll without waiting, including connector-only steps. Workers
            # decide when failed receives are safe to release.
            if self.metaserver_client is not None:
                meta.push_failed_requests = self.metaserver_client.get_failed_requests()
            for req_id, (req, block_ids, num_external_tokens) in self._reqs_pending_recv.items():
                assert req.kv_transfer_params is not None
                meta.add_new_push_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    num_external_tokens=num_external_tokens,
                    kv_transfer_params=req.kv_transfer_params,
                )
            self._reqs_pending_recv.clear()
        return meta

    def request_finished(self, request: "Request", block_ids: BlockIds) -> tuple[bool, dict[str, Any] | None]:
        if not self.kv_transfer_config.is_kv_producer:
            params = request.kv_transfer_params
            if params is not None and params.get("do_virtual", False):
                self._reqs_pending_recv.pop(request.request_id, None)
                params["do_remote_prefill"] = False
            # Core pins cancelled D receives until finished_recving.
            return False, None
        req_id = request.request_id
        params = request.kv_transfer_params
        if not params or not params.get("do_remote_decode"):
            return False, None
        normal_finish = request.status in (RequestStatus.FINISHED_LENGTH_CAPPED, RequestStatus.FINISHED_STOPPED)
        if not normal_finish:
            # Notify workers even if cancellation precedes the first dispatch.
            self._reqs_aborted[req_id] = dict(
                remote_request_id=params["remote_request_id"],
                remote_engine_id=params["remote_engine_id"],
                remote_worker_addresses=tuple(tuple(address) for address in params["remote_worker_addresses"]),
            )
        if req_id not in self._reqs_need_send_layerwise:
            return False, None
        if req_id not in self._reqs_sent_to_worker:
            self._reqs_need_send_layerwise.pop(req_id)
            return False, None
        self._reqs_pending_send[req_id] = time.monotonic()
        if normal_finish and not self.delay_free:
            # The worker drained WRITEs before returning this output. Notify it
            # to retire the send state without requesting another free.
            self._reqs_sent_to_worker.remove(req_id)
            self._reqs_need_send_layerwise.pop(req_id)
            return False, None
        # Cancellation can precede the worker's step barrier.
        self._reqs_need_send[req_id] = self._reqs_pending_send[req_id]
        return True, None

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        if not self.kv_transfer_config.is_kv_producer:
            return
        finished_sending: set[str] = set()
        for req_id in connector_output.finished_sending or ():
            if req_id in self._reqs_need_send:
                finished_sending.add(req_id)
                self._reqs_need_send.pop(req_id)
                self._reqs_sent_to_worker.discard(req_id)
                self._reqs_need_send_layerwise.pop(req_id)
                self._reqs_pending_send.pop(req_id, None)
                self._reqs_aborted.pop(req_id, None)
        if self.delay_free:
            connector_output.finished_sending = finished_sending or None

    def set_xfer_handshake_metadata_from_workers(
        self, metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata]
    ) -> None:
        """Publish only complete registrations for the configured role."""
        if self.kv_transfer_config.is_kv_producer and not self._publish_prefill:
            return
        if isinstance(self._metadata_thread, MooncakePrefillBootstrapThread):
            if self._metadata_thread.error is not None:
                raise RuntimeError("Mooncake prefill bootstrap failed") from self._metadata_thread.error
            self._metadata_thread.update_metadata(metadata)
            return
        use_kv_pp = self.ascend_config.kvpp_config.size > 1
        if use_kv_pp and self.dcp_size != 1:
            raise ValueError("Mooncake KVPP cannot be combined with DCP")
        thread_args = (
            self.side_channel_host,
            self.side_channel_port,
            self.engine_id,
            metadata,
            self.tp_size,
            self.pp_size,
            self.pcp_size,
            self.dcp_size,
            use_kv_pp,
            threading.Event(),
        )
        if self._publish_prefill:
            bootstrap = MooncakePrefillBootstrapThread(
                *thread_args, dp_rank=self.vllm_config.parallel_config.data_parallel_index
            )
            bootstrap.start()
            self._metadata_thread = bootstrap
            return
        thread = MooncakePushMetadataThread(*thread_args)
        if self._metadata_thread is not None:
            if self._metadata_thread.error is not None:
                raise RuntimeError("Mooncake scheduler metadata thread failed") from self._metadata_thread.error
            if self._metadata_thread.encoded_metadata != thread.encoded_metadata:
                raise RuntimeError("Replacing active D worker metadata is not supported")
            return
        try:
            thread.start()
        except Exception:
            thread.shutdown()
            raise
        self._metadata_thread = thread
        groups: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
            thread.encoded_metadata, type=MooncakeTransferMetadataGroups
        )
        self._remote_worker_addresses = tuple(
            (pp_rank, pcp_rank, tp_rank, make_zmq_path("tcp", worker.local_ip, worker.handshake_port))
            for pp_rank, pp in groups.metadata_by_pp_rank.items()
            for pcp_rank, pcp in pp.metadata_by_pcp_rank.items()
            for tp_rank, worker in pcp.metadata_by_tp_rank.items()
        )
