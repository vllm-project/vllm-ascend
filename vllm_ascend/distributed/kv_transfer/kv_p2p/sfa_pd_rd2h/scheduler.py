# mypy: ignore-errors
# SPDX-License-Identifier: Apache-2.0
"""Scheduler side of the decode-offload SFA Remote D2H connector.

D (``kv_consumer``): retain the normal vLLM main/indexer block ids allocated
for the request. Main ids address SparseKVOffloadManager's CPU pool and indexer
ids address rank-local HBM. The metaserver rendezvous carries only contact info
and ``do_remote_decode``; D resolves its destinations by request id.

P (``kv_producer``): build metadata for layer-wise READ_READY notifications.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import logger
from vllm.utils.math_utils import round_down
from vllm.utils.network_utils import get_ip
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.core.kv_cache_compat import get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    DSparkContextDescriptor,
    resident_mla_context_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
    BATCH_KV_TRANSFER_PARAMS,
    SfaPDConsumerMetadata,
    SfaPDProducerMetadata,
    get_external_request_id,
    infer_sfa_component_group_ids,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import (
    CopySfaTopkSlotAllocator,
    copy_sfa_pool_capacity,
    copy_sfa_prefill_dest_geometry,
)
from vllm_ascend.worker.dspark_utils import get_dspark_aux_layer_ids

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

METASERVER_MAX_RETRIES = 3
METASERVER_RETRY_DELAY_SECONDS = 1.0
METASERVER_MAX_RETRY_DELAY_SECONDS = 30.0
METASERVER_MAX_TOTAL_RETRIES = 5
METASERVER_CONNECT_TIMEOUT_SECONDS = 5.0
METASERVER_READ_TIMEOUT_SECONDS = 300.0
METASERVER_WRITE_TIMEOUT_SECONDS = 10.0
METASERVER_POOL_TIMEOUT_SECONDS = 5.0
DEFERRED_FINISHED_EXPIRY_SECONDS = 300.0


class _SendReqInfo:
    def __init__(
        self,
        local_block_ids: list[list[int]],
        local_transferred_tokens: int,
        local_computed_tokens: int,
        request: Request,
    ) -> None:
        self.local_block_ids = local_block_ids
        self.local_transferred_tokens = local_transferred_tokens
        self.local_computed_tokens = local_computed_tokens
        self.request = request

    def extend_local_block_ids(self, new_block_ids: list[list[int]]) -> None:
        for i, new_block_id in enumerate(new_block_ids):
            self.local_block_ids[i].extend(new_block_id)

    def update_computed_tokens(self, computed_tokens: int) -> None:
        self.local_computed_tokens = computed_tokens

    def update_transferred_tokens(self, transferred_tokens: int) -> None:
        self.local_transferred_tokens = transferred_tokens


class SFAPDRD2HProducerScheduler:
    """P-side scheduler for SFA PD (pull mode).

    D's metaserver rendezvous carries ``do_remote_decode=True`` plus D's ZMQ
    endpoint. P tracks its own local block ids and emits per-step metadata for
    the pull-mode sending thread; D looks up its destination blocks by req_id.
    """

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, engine_id: str):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.engine_id = engine_id
        self.block_size = [get_group_layout(group).block_size for group in kv_cache_config.kv_cache_groups]
        self._reqs_need_send_layerwise: dict[str, _SendReqInfo] = {}

    @staticmethod
    def _normalize_block_ids(block_ids: Any) -> list[list[int]]:
        if block_ids is None:
            return []
        if block_ids and isinstance(block_ids[0], int):
            return [list(block_ids)]
        if isinstance(block_ids, tuple):
            return [list(group) for group in block_ids]
        return [list(group) for group in block_ids]

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        return 0, False

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        # Prefill keeps its own blocks; it never restores remote KV.
        return ()

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        params = request.kv_transfer_params
        if params is None or not params.get("do_remote_decode"):
            return

        batch_params = params.get(BATCH_KV_TRANSFER_PARAMS)
        if batch_params is not None:
            external_request_id = get_external_request_id(request.request_id)
            params = batch_params.get(external_request_id)
            if params is None:
                raise RuntimeError(f"SFA PD batch metadata does not contain request {external_request_id!r}")
            # Each vLLM child request must retain only its own D-side endpoint
            # and cache state after a batched OpenAI completion is expanded.
            request.kv_transfer_params = params

        local_block_ids = self._normalize_block_ids(blocks.get_block_ids())
        remote_cache_tokens = params["remote_cached_tokens"]
        send_req_info = _SendReqInfo(
            local_block_ids=local_block_ids,
            local_transferred_tokens=remote_cache_tokens,
            local_computed_tokens=0,
            request=request,
        )
        self._reqs_need_send_layerwise[request.request_id] = send_req_info

        logger.debug(
            "SFAPD P register remote-decode req %s: local_block_ids=%s, "
            "remote_host=%s, remote_port=%s, remote_tp_size=%s, "
            "remote_cached_tokens=%s",
            request.request_id,
            local_block_ids,
            params.get("remote_host"),
            params.get("remote_port"),
            params.get("remote_tp_size"),
            remote_cache_tokens,
        )

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = SfaPDProducerMetadata()
        cached_reqs = scheduler_output.scheduled_cached_reqs
        new_reqs = scheduler_output.scheduled_new_reqs
        scheduled_spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens

        for req_id, new_blocks in zip(cached_reqs.req_ids, cached_reqs.new_block_ids):
            if req_id in self._reqs_need_send_layerwise and new_blocks is not None:
                normalized = self._normalize_block_ids(new_blocks)
                self._reqs_need_send_layerwise[req_id].extend_local_block_ids(normalized)
                logger.debug(
                    "SFAPD P extend remote-decode req %s: new_blocks=%s",
                    req_id,
                    normalized,
                )

        computed_tokens = dict(
            list(zip(cached_reqs.req_ids, cached_reqs.num_computed_tokens))
            + [(req.req_id, req.num_computed_tokens) for req in new_reqs]
        )
        min_block_size = min(self.block_size)
        for req_id, scheduled_tokens in scheduler_output.num_scheduled_tokens.items():
            send_req_info = self._reqs_need_send_layerwise.get(req_id)
            if send_req_info is None:
                continue

            send_req_info.update_transferred_tokens(round_down(send_req_info.local_computed_tokens, min_block_size))
            spec_decode_tokens = (
                len(scheduled_spec_decode_tokens[req_id]) if req_id in scheduled_spec_decode_tokens else 0
            )
            send_req_info.update_computed_tokens(computed_tokens.get(req_id, 0) + scheduled_tokens - spec_decode_tokens)
            request = send_req_info.request
            assert request.kv_transfer_params is not None
            chunk_finish = send_req_info.local_computed_tokens >= len(request.all_token_ids)
            meta.add_new_req(
                request_id=req_id,
                local_block_ids=send_req_info.local_block_ids,
                kv_transfer_params=request.kv_transfer_params,
                token_ids=[],
                chunk_finish=chunk_finish,
                remote_cache_tokens=request.kv_transfer_params.get("remote_cached_tokens"),
                prompt_len=len(request.all_token_ids),
                local_computed_tokens=send_req_info.local_computed_tokens,
                local_transed_tokens=send_req_info.local_transferred_tokens,
            )
            logger.debug(
                "SFAPD P add transfer task req %s: local_block_ids=%s, "
                "local_transed_tokens=%s, local_computed_tokens=%s, "
                "remote_cache_tokens=%s, prompt_len=%s, chunk_finish=%s, "
                "remote_host=%s, remote_port=%s",
                req_id,
                send_req_info.local_block_ids,
                send_req_info.local_transferred_tokens,
                send_req_info.local_computed_tokens,
                request.kv_transfer_params.get("remote_cached_tokens"),
                len(request.all_token_ids),
                chunk_finish,
                request.kv_transfer_params.get("remote_host"),
                request.kv_transfer_params.get("remote_port"),
            )
            if chunk_finish:
                self._reqs_need_send_layerwise.pop(req_id)
        return meta

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        # The final chunk normally removes this tracker in
        # build_connector_meta. Cancellation, preemption, and failures can
        # finish earlier, so clean it up here as well.
        self._reqs_need_send_layerwise.pop(request.request_id, None)
        return False, None


class SFAPDRD2HScheduler:
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.use_layerwise = use_layerwise
        self.engine_id = vllm_config.kv_transfer_config.engine_id

        if kv_cache_config is None:
            raise ValueError("SFAPDRD2HScheduler requires KVCacheConfig")
        self.block_size = [get_group_layout(group).block_size for group in kv_cache_config.kv_cache_groups]
        self.main_group_idx, self.indexer_group_idx = infer_sfa_component_group_ids(kv_cache_config)
        self._dspark_context_groups = self._find_dspark_context_groups()
        self._dspark_context_requests: dict[str, tuple[DSparkContextDescriptor, dict[int, tuple[int, ...]]]] = {}

        self.side_channel_host = get_ip()
        # Control-plane port = kv_port + data_parallel_rank * tp_size. This MUST
        # use the GLOBAL data_parallel_rank (unique across every D engine that
        # may share a host), never data_parallel_rank_local (per-host, SPMD-only):
        # the local rank restarts at 0 on each host, so single-host multi-DP
        # engines would all collide on kv_port + 0. With the global rank, both
        # single-host and multi-host DP get disjoint port ranges.
        self.side_channel_port = (
            vllm_config.kv_transfer_config.kv_port
            + vllm_config.parallel_config.data_parallel_rank * vllm_config.parallel_config.tensor_parallel_size
        )
        # Surface the DP topology behind the port so single-host / multi-host DP
        # deployments can be verified against the formula above.
        pc = vllm_config.parallel_config
        logger.info(
            "SFAPDRD2H D DP topology: host=%s, kv_port=%d, data_parallel_rank=%d "
            "(local=%s), data_parallel_size=%d (local=%s), tp_size=%d, "
            "TP control-plane ports=[%d..%d]",
            self.side_channel_host,
            vllm_config.kv_transfer_config.kv_port,
            pc.data_parallel_rank,
            getattr(pc, "data_parallel_rank_local", None),
            pc.data_parallel_size,
            getattr(pc, "data_parallel_size_local", None),
            pc.tensor_parallel_size,
            self.side_channel_port,
            self.side_channel_port + pc.tensor_parallel_size - 1,
        )

        # req_id -> (main_block_ids, indexer_block_ids): the per-request
        # destination blocks this D node pulls remote KV into. main_block_ids
        # index SparseKVOffloadManager's CPU pool; indexer_block_ids index
        # rank-local HBM. Both are vLLM-managed block ids captured at alloc
        # time, forwarded to the worker via build_connector_meta, and dropped
        # when the request finishes (vLLM owns the blocks themselves).
        self._request_trackers: dict[str, tuple[list[int], list[int]]] = {}
        # req_id -> (pool_slot, tail_tokens, tail_block_index, kv_tokens, dense)
        self._copy_sfa_bindings: dict[str, tuple[int, int, int, int, bool]] = {}
        self.main_block_size = self.block_size[self.main_group_idx]
        self._copy_sfa_hot_tokens = self._resolve_copy_sfa_hot_tokens()
        self._copy_sfa_slot_allocator = self._try_create_copy_sfa_slot_allocator(vllm_config)
        # req_ids awaiting their first build_connector_meta seed (so the worker
        # can build request_map for get_finished even while async-waiting KV).
        self._reqs_need_recv: set[str] = set()
        self._dspark_pending_recv: set[str] = set()
        self._d2h_pending_releases: dict[str, int] = {}
        self._deferred_finished_req_ids: set[str] = set()
        self._deferred_finished_timestamps: dict[str, float] = {}
        self._deferred_finished_expiry_seconds = self._resolve_deferred_finished_expiry_seconds(vllm_config)
        self._failed_recv_req_ids: set[str] = set()
        self._pending_worker_failed_req_ids: set[str] = set()
        self._pending_aborted_recv_req_ids: set[str] = set()
        self.executor = ThreadPoolExecutor(32)
        self._metaserver_futures = {}
        self._metaserver_retry_timers = {}
        self._metaserver_delivered_requests: set[str] = set()
        self._cancelled_metaserver_requests: set[str] = set()
        self._metaserver_lock = threading.Lock()
        self._shutdown_event = threading.Event()

    def _find_dspark_context_groups(self) -> tuple[int, ...]:
        """Find resident draft MLA groups without changing attention semantics."""
        speculative_config = getattr(self.vllm_config, "speculative_config", None)
        if speculative_config is None or speculative_config.method != "dspark":
            return ()
        group_ids = getattr(self.kv_cache_config, "dspark_context_group_ids", None)
        if group_ids is None:
            group_ids = resident_mla_context_group_ids(self.kv_cache_config.kv_cache_groups)
        if not group_ids:
            raise RuntimeError("DSpark sparse offload requires loader-created resident MLA cache groups")
        if len(set(group_ids)) != len(group_ids) or any(
            type(group_id) is not int or not 0 <= group_id < len(self.kv_cache_config.kv_cache_groups)
            for group_id in group_ids
        ):
            raise RuntimeError("DSpark resident MLA group ownership is invalid")
        return tuple(group_ids)

    # ------------------------------------------------------------------
    # D side (kv_consumer)
    # ------------------------------------------------------------------
    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        # Pull the entire prompt KV from the remote P node into D's CPU pool
        # (main MLA) / HBM (indexer). Async relative to engine execution.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_prefill"):
            self._sweep_expired_deferred_requests()
            self._reclaim_failed_metaserver_requests(defer_unseeded=True)
            if getattr(self, "_dspark_context_groups", ()):
                contexts = self._dspark_context_requests
                # Remote-prefill waiters do not count against RUNNING. Bound
                # resident draft-context admission to the worker receiver,
                # rather than the larger copy-SFA scratch-slot arena.
                if (
                    request.request_id not in contexts
                    and len(contexts) >= self.vllm_config.scheduler_config.max_num_seqs
                ):
                    return None, False
            allocator = getattr(self, "_copy_sfa_slot_allocator", None)
            if allocator is not None and not allocator.can_bind(request.request_id):
                # Async KV receivers are waiting, not RUNNING, so max_num_seqs
                # does not bound the number of stable top-k rows they own.
                # None defers this request without local recomputation or an
                # allocation/rendezvous until an existing owner finishes.
                return None, False
            assert num_computed_tokens % min(self.block_size) == 0
            count = max(len(request.prompt_token_ids) - num_computed_tokens, 0)
            return count, count > 0
        return 0, False

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        params = request.kv_transfer_params
        if params is None or not params.get("do_remote_prefill"):
            return ()
        # The pull restores the request's main MLA and indexer blocks and, with
        # DSpark, its resident draft-context blocks.
        return tuple(
            sorted(
                {
                    self.main_group_idx,
                    self.indexer_group_idx,
                    *getattr(self, "_dspark_context_groups", ()),
                }
            )
        )

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        params = request.kv_transfer_params
        if params is None or not params.get("do_remote_prefill"):
            return

        block_ids_by_group = SFAPDRD2HProducerScheduler._normalize_block_ids(blocks.get_block_ids())
        required_group = max(self.main_group_idx, self.indexer_group_idx)
        if len(block_ids_by_group) <= required_group:
            raise RuntimeError(
                "SFAPD D allocation did not provide all SFA KV cache groups: "
                f"required={required_group + 1}, got={len(block_ids_by_group)}"
            )
        main_block_ids = list(block_ids_by_group[self.main_group_idx])
        indexer_block_ids = list(block_ids_by_group[self.indexer_group_idx])
        self._request_trackers[request.request_id] = (main_block_ids, indexer_block_ids)
        dspark_context_descriptor = None
        dspark_draft_block_ids_by_group = None
        if getattr(self, "_dspark_context_groups", ()):
            aux_layer_ids = get_dspark_aux_layer_ids(self.vllm_config)
            prompt_tokens = len(getattr(request, "prompt_token_ids", None) or ())
            hidden_size = self.vllm_config.model_config.get_hidden_size()
            if not aux_layer_ids or prompt_tokens <= 0:
                raise RuntimeError("DSpark remote prefill requires prompt tokens and configured auxiliary boundaries")
            dspark_context_descriptor = DSparkContextDescriptor(
                request_id=get_external_request_id(request.request_id),
                generation=uuid.uuid4().hex,
                prompt_tokens=prompt_tokens,
                aux_layer_ids=aux_layer_ids,
                hidden_size=hidden_size,
            )
            dspark_draft_block_ids_by_group = {
                group_id: tuple(block_ids_by_group[group_id]) for group_id in self._dspark_context_groups
            }
            self._dspark_context_requests[request.request_id] = (
                dspark_context_descriptor,
                dspark_draft_block_ids_by_group,
            )
            self._dspark_pending_recv.add(request.request_id)
        self._reqs_need_recv.add(request.request_id)
        allocator = getattr(self, "_copy_sfa_slot_allocator", None)
        if allocator is not None:
            kv_tokens = request.num_computed_tokens + num_external_tokens
            if kv_tokens <= 0:
                prompt_token_ids = getattr(request, "prompt_token_ids", None) or []
                kv_tokens = len(prompt_token_ids)
            block_size = getattr(self, "main_block_size", None) or min(self.block_size)
            dense, tail_tokens, tail_block_index = copy_sfa_prefill_dest_geometry(
                kv_tokens, block_size, getattr(self, "_copy_sfa_hot_tokens", 0)
            )
            pool_slot = allocator.bind(request.request_id)
            self._copy_sfa_bindings[request.request_id] = (
                pool_slot,
                tail_tokens,
                tail_block_index,
                kv_tokens,
                dense,
            )

        # Notify P via the metaserver rendezvous that D is ready to pull this
        # request. D does NOT send its block ids to P — D keeps them (passed to
        # the D worker via connector_meta) and looks
        # them up by req_id when P's READ_READY arrives. Only contact info +
        # the do_remote_decode "go" flag go to P. (Sending block ids to P was a
        # push-model leftover; in pull mode P only needs P's own source blocks.)
        kv_transfer_params = dict(
            request_id=get_external_request_id(request.request_id),
            do_remote_prefill=False,
            do_remote_decode=True,
            remote_engine_id=self.engine_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            remote_tp_size=self.vllm_config.parallel_config.tensor_parallel_size,
            remote_pcp_size=self.vllm_config.parallel_config.prefill_context_parallel_size,
            remote_dcp_size=self.vllm_config.parallel_config.decode_context_parallel_size,
            remote_cached_tokens=request.num_computed_tokens,
        )
        if dspark_context_descriptor is not None:
            kv_transfer_params["dspark_context_generation"] = dspark_context_descriptor.generation
        # Allocation is complete once the rendezvous request is submitted.
        # Keep the vLLM remote-prefill state independent of the legacy proxy's
        # HTTP result; old proxies return 500 for extra prompt-list children
        # even though the first child has already dispatched the whole batch.
        params["do_remote_prefill"] = False
        metaserver = params.get("metaserver")
        if metaserver is not None and not params.get("do_virtual", False):
            with self._metaserver_lock:
                self._cancelled_metaserver_requests.discard(request.request_id)
                delivered = getattr(self, "_metaserver_delivered_requests", None)
                if delivered is not None:
                    delivered.discard(request.request_id)
                failed = getattr(self, "_failed_recv_req_ids", None)
                if failed is not None:
                    failed.discard(request.request_id)
            self._submit_metaserver_request(
                request_id=request.request_id,
                url=metaserver,
                message=kv_transfer_params,
            )
        logger.debug(
            "SFAPDRD2H D advertised req %s: indexer_hbm_ids=%s, "
            "main_cpu_ids=%s, remote_host=%s, remote_port=%s, metaserver=%s",
            request.request_id,
            indexer_block_ids,
            main_block_ids,
            self.side_channel_host,
            self.side_channel_port,
            metaserver,
        )

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        self._sweep_expired_deferred_requests()
        meta = SfaPDConsumerMetadata()
        context_requests = getattr(self, "_dspark_context_requests", {})
        for req_id in list(self._reqs_need_recv):
            tracker = self._request_trackers.get(req_id)
            if tracker is None:
                continue
            main_block_ids, indexer_block_ids = tracker
            binding = getattr(self, "_copy_sfa_bindings", {}).get(req_id)
            if binding is None:
                descriptor, draft_ids = context_requests.get(req_id, (None, {}))
                meta.add_request(
                    req_id,
                    main_block_ids,
                    indexer_block_ids,
                    dspark_context_descriptor=descriptor,
                    dspark_draft_group_ids=self._dspark_context_groups if descriptor is not None else (),
                    dspark_draft_block_ids_by_group=draft_ids if descriptor is not None else None,
                )
            else:
                pool_slot, tail_tokens, tail_block_index, kv_tokens, dense = binding
                meta.add_request(
                    req_id,
                    main_block_ids,
                    indexer_block_ids,
                    pool_slot=pool_slot,
                    tail_tokens=tail_tokens,
                    tail_block_index=tail_block_index,
                    kv_tokens=kv_tokens,
                    dense=dense,
                    dspark_context_descriptor=context_requests.get(req_id, (None, {}))[0],
                    dspark_draft_group_ids=(self._dspark_context_groups if req_id in context_requests else ()),
                    dspark_draft_block_ids_by_group=context_requests.get(req_id, (None, None))[1],
                )
        self._reclaim_failed_metaserver_requests(defer_unseeded=False)
        pending_failed = getattr(self, "_pending_worker_failed_req_ids", None)
        if pending_failed:
            meta.failed_recv_req_ids.update(pending_failed)
            pending_failed.clear()
        pending_aborted = getattr(self, "_pending_aborted_recv_req_ids", None)
        if pending_aborted:
            meta.aborted_recv_req_ids.update(pending_aborted)
            pending_aborted.clear()
        for req_id, pool_slot in getattr(self, "_d2h_pending_releases", {}).items():
            meta.add_d2h_release(req_id, pool_slot)
        self._reqs_need_recv.clear()
        return meta

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if request.request_id in self._dspark_pending_recv:
            if self._is_undelivered_metaserver_request(request.request_id):
                # Rendezvous never reached P (already failed or waiting on a
                # retry timer with no in-flight HTTP call). Cancel retries and
                # release connector slots immediately so aborted requests cannot
                # saturate max_num_seqs or the slot allocator.
                self._cleanup_finished_request(request.request_id)
                self._record_pending_aborted_recv(request.request_id)
                return False, None
            # Let the existing rendezvous and reads drain naturally. vLLM
            # retains the KV blocks; retain the connector's destinations too.
            self._deferred_finished_req_ids.add(request.request_id)
            timestamps = getattr(self, "_deferred_finished_timestamps", None)
            if timestamps is None:
                timestamps = self._deferred_finished_timestamps = {}
            timestamps.setdefault(request.request_id, time.monotonic())
            return True, None
        allocator = getattr(self, "_copy_sfa_slot_allocator", None)
        binding = getattr(self, "_copy_sfa_bindings", {}).get(request.request_id)
        # The delayed-free reservation applies only when the offload config
        # is enabled (manager-less deployments keep the immediate-free
        # lifecycle). Read the config instead of querying the manager
        # singleton: the scheduler runs before/away from the manager's
        # module-global init window, and a None fallback here would flip
        # requests to immediate-free mid-flight (observed as late
        # finished_recving asserting on an already-removed request).
        try:
            from vllm_ascend.ascend_config import get_ascend_config

            offload_enabled = get_ascend_config().sparse_kv_offload_config.enabled
        except RuntimeError:
            offload_enabled = False
        if offload_enabled and allocator is not None and binding is not None:
            # Cancel any idle metaserver retry timer for an aborted request
            # even while its Copy-SFA row awaits delayed D2H release.
            self._cancel_idle_metaserver_retry(request.request_id)
            # Terminal requests keep both their vLLM blocks and the
            # request-owned Copy-SFA row until every worker has retired any
            # D2H batch that can still reference the row. Entries are
            # released by update_connector_output() on finished_sending.
            if not hasattr(self, "_d2h_pending_releases"):
                self._d2h_pending_releases = {}
            self._d2h_pending_releases[request.request_id] = binding[0]
            return True, None
        self._cleanup_finished_request(request.request_id)
        return False, None

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        for req_id in connector_output.finished_sending or ():
            if req_id in getattr(self, "_d2h_pending_releases", {}):
                # The worker retired every D2H batch referencing the row and
                # released it; now drop the binding and free the allocator.
                self._d2h_pending_releases.pop(req_id, None)  # attr guaranteed by membership check above
                self._cleanup_finished_request(req_id)
        completed = set(connector_output.finished_recving or ())
        # A dspark request that finished after its transport join took the
        # delayed-D2H reservation branch instead of the deferred one; its
        # rows retire with the transport, so drain them here too.
        for request_id in completed:
            pending = getattr(self, "_d2h_pending_releases", None)
            if pending and request_id in pending:
                pending.pop(request_id, None)
                self._cleanup_finished_request(request_id)
        self._dspark_pending_recv.difference_update(completed)
        for request_id in completed & self._deferred_finished_req_ids:
            # The dspark drain path releases the slot allocator without the
            # finished_sending handshake; drop the delayed D2H release entry
            # too, or it is resent forever and re-reserves the reused slot.
            getattr(self, "_d2h_pending_releases", {}).pop(request_id, None)
            self._cleanup_finished_request(request_id)

    def _cleanup_finished_request(self, request_id: str) -> None:
        # vLLM owns the block lifecycle; the connector only drops its lookup.
        self._request_trackers.pop(request_id, None)
        getattr(self, "_dspark_context_requests", {}).pop(request_id, None)
        self._reqs_need_recv.discard(request_id)
        getattr(self, "_dspark_pending_recv", set()).discard(request_id)
        getattr(self, "_deferred_finished_req_ids", set()).discard(request_id)
        getattr(self, "_deferred_finished_timestamps", {}).pop(request_id, None)
        getattr(self, "_d2h_pending_releases", {}).pop(request_id, None)
        copy_sfa_bindings = getattr(self, "_copy_sfa_bindings", None)
        if copy_sfa_bindings is not None:
            copy_sfa_bindings.pop(request_id, None)
        allocator = getattr(self, "_copy_sfa_slot_allocator", None)
        if allocator is not None:
            allocator.release(request_id)
        lock = getattr(self, "_metaserver_lock", None)
        if lock is None:
            return
        with lock:
            self._cancelled_metaserver_requests.add(request_id)
            future = self._metaserver_futures.pop(request_id, None)
            timer = self._metaserver_retry_timers.pop(request_id, None)
            delivered = getattr(self, "_metaserver_delivered_requests", None)
            if delivered is not None:
                delivered.discard(request_id)
            failed = getattr(self, "_failed_recv_req_ids", None)
            if failed is not None:
                failed.discard(request_id)
        if future is not None:
            future.cancel()
        if timer is not None:
            timer.cancel()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_deferred_finished_expiry_seconds(vllm_config: VllmConfig) -> float:
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
        raw = extra.get("deferred_finished_expiry_s")
        if raw is None:
            return DEFERRED_FINISHED_EXPIRY_SECONDS
        expiry_s = float(raw)
        if expiry_s <= 0 or not math.isfinite(expiry_s):
            raise ValueError(f"kv_connector_extra_config.deferred_finished_expiry_s must be positive, got {raw!r}")
        return expiry_s

    def _record_pending_worker_failed(self, request_id: str) -> None:
        pending = getattr(self, "_pending_worker_failed_req_ids", None)
        if pending is None:
            pending = self._pending_worker_failed_req_ids = set()
        pending.add(request_id)

    def _record_pending_aborted_recv(self, request_id: str) -> None:
        pending = getattr(self, "_pending_aborted_recv_req_ids", None)
        if pending is None:
            pending = self._pending_aborted_recv_req_ids = set()
        pending.add(request_id)

    def _is_undelivered_metaserver_request(self, request_id: str) -> bool:
        lock = getattr(self, "_metaserver_lock", None)
        if lock is None:
            return False
        with lock:
            has_inflight_future = request_id in getattr(self, "_metaserver_futures", {})
            has_retry_timer = request_id in getattr(self, "_metaserver_retry_timers", {})
            delivered = request_id in getattr(self, "_metaserver_delivered_requests", ())
            failed = request_id in getattr(self, "_failed_recv_req_ids", ())
        return failed or (has_retry_timer and not has_inflight_future and not delivered)

    def _cancel_idle_metaserver_retry(self, request_id: str) -> None:
        lock = getattr(self, "_metaserver_lock", None)
        if lock is None:
            return
        timer = None
        with lock:
            if request_id not in getattr(self, "_metaserver_futures", {}):
                timer = getattr(self, "_metaserver_retry_timers", {}).pop(request_id, None)
                if timer is not None:
                    self._cancelled_metaserver_requests.add(request_id)
        if timer is not None:
            timer.cancel()

    def _sweep_expired_deferred_requests(self) -> None:
        timestamps = getattr(self, "_deferred_finished_timestamps", None)
        if not timestamps:
            return
        expiry_s = getattr(self, "_deferred_finished_expiry_seconds", DEFERRED_FINISHED_EXPIRY_SECONDS)
        if expiry_s is None or expiry_s <= 0:
            return
        now = time.monotonic()
        expired = [req_id for req_id, ts in list(timestamps.items()) if now - ts >= expiry_s]
        for req_id in expired:
            elapsed = now - timestamps.get(req_id, now)
            logger.warning(
                "Expiring abandoned deferred SFA PD request %s after %.1fs (expiry=%.1fs); releasing connector slots",
                req_id,
                elapsed,
                expiry_s,
            )
            self._cleanup_finished_request(req_id)
            self._record_pending_aborted_recv(req_id)

    def _reclaim_failed_metaserver_requests(self, *, defer_unseeded: bool) -> None:
        lock = getattr(self, "_metaserver_lock", None)
        failed_set = getattr(self, "_failed_recv_req_ids", None)
        if lock is None or not failed_set:
            return
        deferred = getattr(self, "_deferred_finished_req_ids", ())
        unseeded = getattr(self, "_reqs_need_recv", ()) if defer_unseeded else ()
        to_reclaim: list[str] = []
        with lock:
            for req_id in list(failed_set):
                if req_id in unseeded and req_id not in deferred:
                    continue
                failed_set.discard(req_id)
                to_reclaim.append(req_id)
        for req_id in to_reclaim:
            was_aborted = req_id in deferred
            self._cleanup_finished_request(req_id)
            if was_aborted:
                self._record_pending_aborted_recv(req_id)
            else:
                self._record_pending_worker_failed(req_id)

    @staticmethod
    def _resolve_copy_sfa_hot_tokens() -> int:
        try:
            from vllm_ascend.ascend_config import get_ascend_config

            if not get_ascend_config().sparse_kv_offload_config.use_fused_copy_sfa:
                return 0
            return int(get_ascend_config().sparse_kv_offload_config.topk_buffer_size)
        except Exception:
            return 0

    @staticmethod
    def _try_create_copy_sfa_slot_allocator(vllm_config: VllmConfig) -> CopySfaTopkSlotAllocator | None:
        try:
            from vllm_ascend.ascend_config import get_ascend_config

            if not get_ascend_config().sparse_kv_offload_config.use_fused_copy_sfa:
                return None
            max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        except Exception:
            return None
        return CopySfaTopkSlotAllocator(copy_sfa_pool_capacity(max_num_seqs))

    def _access_metaserver(self, url: str, message: dict[str, Any]):
        # The metaserver proxy may hold the HTTP response open until remote
        # prefill completes, so bound the read timeout to the request lifetime
        # while keeping connect/write/pool timeouts tight.
        timeout = httpx.Timeout(
            connect=METASERVER_CONNECT_TIMEOUT_SECONDS,
            read=METASERVER_READ_TIMEOUT_SECONDS,
            write=METASERVER_WRITE_TIMEOUT_SECONDS,
            pool=METASERVER_POOL_TIMEOUT_SECONDS,
        )
        with httpx.Client(
            limits=httpx.Limits(max_connections=100000),
            timeout=timeout,
        ) as client:
            retry = 0
            while retry < METASERVER_MAX_RETRIES:
                retry += 1
                try:
                    response = client.post(url, json=message)
                    if response.is_error:
                        if response.status_code == 500:
                            logger.warning(
                                "Metaserver returned HTTP %d for request %s; "
                                "treating it as delivered for legacy-proxy compatibility",
                                response.status_code,
                                message.get("request_id"),
                            )
                            return
                        logger.error(
                            "Metaserver returned HTTP %d for request %s (url=%s)",
                            response.status_code,
                            message.get("request_id"),
                            url,
                        )
                        response.raise_for_status()
                        raise httpx.HTTPStatusError(
                            f"Metaserver returned HTTP {response.status_code}",
                            request=getattr(response, "request", None),
                            response=response,
                        )
                    return
                except httpx.ReadTimeout as error:
                    logger.error(
                        "Metaserver read timed out: url=%s, request_id=%s, error=%s",
                        url,
                        message.get("request_id"),
                        error,
                    )
                    raise
                except httpx.RequestError as error:
                    logger.error(
                        "Metaserver transport failed: url=%s, retry=%d, error=%s: %s",
                        url,
                        retry,
                        type(error).__name__,
                        error,
                    )
                    if retry == METASERVER_MAX_RETRIES:
                        raise

    @staticmethod
    def _is_terminal_metaserver_error(error: BaseException) -> bool:
        if isinstance(error, httpx.ReadTimeout):
            return True
        if isinstance(error, httpx.HTTPStatusError):
            status_code = getattr(getattr(error, "response", None), "status_code", None)
            if status_code is not None and 400 <= status_code < 500:
                return True
        return False

    def _submit_metaserver_request(
        self,
        *,
        request_id: str,
        url: str,
        message: dict[str, Any],
        retry_round: int = 0,
    ) -> None:
        if self._shutdown_event.is_set():
            return
        future = None
        with self._metaserver_lock:
            if self._shutdown_event.is_set() or request_id in self._cancelled_metaserver_requests:
                return
            self._metaserver_retry_timers.pop(request_id, None)
            if request_id not in self._metaserver_futures:
                future = self.executor.submit(
                    self._access_metaserver,
                    url=url,
                    message=message,
                )
                self._metaserver_futures[request_id] = future
        if future is not None:
            future.add_done_callback(
                partial(
                    self._on_metaserver_done,
                    request_id=request_id,
                    url=url,
                    message=message,
                    retry_round=retry_round,
                )
            )

    def _on_metaserver_done(
        self,
        future,
        *,
        request_id: str,
        url: str,
        message: dict[str, Any],
        retry_round: int = 0,
    ):
        with self._metaserver_lock:
            self._metaserver_futures.pop(request_id, None)
        if future.cancelled() or self._shutdown_event.is_set():
            return
        with self._metaserver_lock:
            if request_id in self._cancelled_metaserver_requests:
                return
        error = future.exception()
        if error is None:
            with self._metaserver_lock:
                delivered = getattr(self, "_metaserver_delivered_requests", None)
                if delivered is not None:
                    delivered.add(request_id)
            return

        next_retry_round = retry_round + 1
        is_aborted = request_id in getattr(self, "_deferred_finished_req_ids", ())
        if is_aborted or self._is_terminal_metaserver_error(error) or next_retry_round > METASERVER_MAX_TOTAL_RETRIES:
            logger.error(
                "Metaserver delivery permanently failed for request %s after %d round(s): %s",
                request_id,
                next_retry_round,
                error,
            )
            with self._metaserver_lock:
                if not self._shutdown_event.is_set() and request_id not in self._cancelled_metaserver_requests:
                    failed = getattr(self, "_failed_recv_req_ids", None)
                    if failed is None:
                        failed = self._failed_recv_req_ids = set()
                    failed.add(request_id)
            return

        delay = min(
            METASERVER_RETRY_DELAY_SECONDS * (2**retry_round),
            METASERVER_MAX_RETRY_DELAY_SECONDS,
        )
        logger.error(
            "Access metaserver failed for request %s (retry %d/%d); retrying in %.1f seconds: %s",
            request_id,
            next_retry_round,
            METASERVER_MAX_TOTAL_RETRIES,
            delay,
            error,
        )
        timer = threading.Timer(
            delay,
            self._submit_metaserver_request,
            kwargs={
                "request_id": request_id,
                "url": url,
                "message": message,
                "retry_round": next_retry_round,
            },
        )
        timer.daemon = True
        with self._metaserver_lock:
            if self._shutdown_event.is_set() or request_id in self._cancelled_metaserver_requests:
                return
            self._metaserver_retry_timers[request_id] = timer
        timer.start()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._metaserver_lock:
            futures = list(self._metaserver_futures.values())
            timers = list(self._metaserver_retry_timers.values())
            self._metaserver_futures.clear()
            self._metaserver_retry_timers.clear()
        for future in futures:
            future.cancel()
        for timer in timers:
            timer.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)
