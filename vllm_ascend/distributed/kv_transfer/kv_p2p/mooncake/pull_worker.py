# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Worker-side implementation entry point for Mooncake pull transfers."""

import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, suppress
from typing import Any, TypeVar

import msgspec
import numpy as np
import numpy.typing as npt
import torch
import zmq
from cachetools import LRUCache
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendSFAIndexerCacheSpec,
    PartialKVHandoffDescriptor,
    is_circular_kv_cache_spec,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
    MooncakeTransferAddressMixin,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakePPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    REMOTE_ENGINE_CACHE_MAX_SIZE,
    align_swa_blocks,
    coalesce_adjacent_page_components,
    ensure_zmq_recv,
    ensure_zmq_send,
    get_spec_dcp_rank,
    get_spec_dcp_size,
    worker_rank_to_dcp_rank,
    zmq_ctx,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    batch_transfer_sync_read,
    invalidate_cached_metadata,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    as_uint64_transfer_array,
    concat_uint64_chunks,
)


class MooncakePullRecvingThread(threading.Thread, MooncakeTransferAddressMixin):
    """D-side execution thread for Mooncake pull requests.

    The queue/result lifecycle is intentionally implemented separately from
    the transfer algorithm. Metadata lookup, block mapping, and Mooncake READ
    submission belong in the selected queue-processing strategy.
    """

    partial_kv_handoff: PartialKVHandoffDescriptor | None = None
    _partial_transferable_groups: frozenset[int] = frozenset()
    _partial_rebuild_groups: frozenset[int] = frozenset()
    _partial_transferable_layers: frozenset[str] = frozenset()
    _allow_missing_rebuild_layers: bool = False

    def __init__(
        self,
        engine: Any,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        kv_cache_specs: list[KVCacheSpec],
        layer_name_to_group_index: dict[str, int],
        layer_name_to_spec_index: dict[str, int],
        local_metadata: MooncakeTransferMetadata,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        pp_size: int,
        dp_rank: int,
        dp_size: int,
        pcp_rank: int,
        pcp_size: int,
        dcp_rank: int,
        dcp_size: int,
        device: Any,
        ready_event: threading.Event,
        partial_kv_handoff: PartialKVHandoffDescriptor | None = None,
    ) -> None:
        super().__init__(daemon=True, name="MooncakePullRecvingThread")
        self.engine = engine
        self.vllm_config = vllm_config
        self.pull_transfer_mode = self._get_pull_transfer_mode(vllm_config)
        self._process_next = (
            self._process_next_request if self.pull_transfer_mode == "request" else self._process_next_batch
        )
        self.model_config = vllm_config.model_config
        self.kv_cache_config = kv_cache_config
        self.kv_cache_specs = kv_cache_specs
        self.layer_name_to_group_index = layer_name_to_group_index
        self.layer_name_to_spec_index = layer_name_to_spec_index
        self.local_metadata = local_metadata
        self.nhd_layers = local_metadata.nhd_layers

        self.block_size = local_metadata.block_size
        self.layer_names = local_metadata.layer_names
        self.layer_block_sizes = local_metadata.layer_block_sizes
        self.group_indices = local_metadata.group_indices
        self.spec_indices = [layer_name_to_spec_index[layer_name] for layer_name in self.layer_names]
        self.kv_caches_base_addr = local_metadata.kv_caches_base_addr
        self.block_strides = local_metadata.block_strides
        self.block_lens = local_metadata.block_lens
        self.block_shapes = local_metadata.block_shapes
        self.block_size_scales = local_metadata.block_size_scales

        self.use_mla = self.model_config.is_deepseek_mla
        hf_text_config = self.model_config.hf_text_config
        self.num_key_value_heads = getattr(hf_text_config, "num_key_value_heads", 0)
        speculative_config = vllm_config.speculative_config
        self.num_speculative_tokens = speculative_config.num_speculative_tokens if speculative_config is not None else 0

        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.pcp_rank = pcp_rank
        self.pcp_size = pcp_size
        self.dcp_rank = dcp_rank
        self.dcp_size = dcp_size
        self.device = device
        self.ready_event = ready_event
        self.executor = ThreadPoolExecutor(
            max_workers=MooncakeBaseConnectorWorker._get_transfer_max_workers(vllm_config),
            initializer=torch.npu.set_device,
            initargs=(self.device,),
        )
        self.can_report_invalid_block_ids = len(kv_cache_config.kv_cache_groups) == 1
        self.encoder = msgspec.msgpack.Encoder()
        self.decoder: msgspec.msgpack.Decoder[MooncakeTransferMetadataGroups] = msgspec.msgpack.Decoder(
            MooncakeTransferMetadataGroups
        )
        # Dense DP may reset dp_rank while retaining the original data_parallel_index.
        dp_index = getattr(getattr(vllm_config, "parallel_config", None), "data_parallel_index", None)
        self._dp_index: int = dp_rank if dp_index is None else dp_index
        self._replica_selection_counters: LRUCache[str, int] = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
        self.remote_metadata_lock = threading.Lock()
        self.remote_metadata: LRUCache[str, MooncakeTransferMetadataGroups] = LRUCache(
            maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE
        )
        # Candidate producer TP ranks cached independently for each engine:
        # engine_id -> remote_pp_rank -> (local_layer_index, remote_layer_index)
        # -> candidate_groups. Each outer candidate group represents one
        # remote head/TP piece required by this local worker. With remote DCP=1,
        # ranks inside a group are interchangeable replicas and one is selected;
        # with remote DCP>1, they are the DCP shards that jointly provide it.
        self.remote_tp_rank_groups: LRUCache[str, dict[int, dict[tuple[int, int], list[list[int]]]]] = LRUCache(
            maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE
        )
        # engine_id -> remote_pp_rank
        # -> [(local_layer_index, remote_layer_index), ...]
        self.remote_layer_index_pairs: LRUCache[str, dict[int, list[tuple[int, int]]]] = LRUCache(
            maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE
        )
        self.request_queue: queue.Queue[tuple[str, dict[str, ReqMeta]]] = queue.Queue()
        self.finished_requests: queue.SimpleQueue[tuple[str, bool]] = queue.SimpleQueue()
        self.invalid_block_ids: set[int] = set()
        self.invalid_block_ids_lock = threading.Lock()
        self.partial_kv_handoff = partial_kv_handoff
        self._partial_transferable_groups: frozenset[int] = (
            frozenset(partial_kv_handoff.transferable_group_ids) if partial_kv_handoff is not None else frozenset()
        )
        self._partial_rebuild_groups: frozenset[int] = (
            frozenset(partial_kv_handoff.rebuild_group_ids) if partial_kv_handoff is not None else frozenset()
        )
        self._partial_transferable_layers: frozenset[str] = (
            frozenset(partial_kv_handoff.transferable_layer_names) if partial_kv_handoff is not None else frozenset()
        )
        self._allow_missing_rebuild_layers = False
        assert self.local_metadata is not None

    @contextmanager
    def _allow_missing_rebuild_layers_ctx(self, enabled: bool) -> Iterator[None]:
        prev = self._allow_missing_rebuild_layers
        self._allow_missing_rebuild_layers = enabled
        try:
            yield
        finally:
            self._allow_missing_rebuild_layers = prev

    def _is_transferable_local_layer(self, local_layer_index: int) -> bool:
        """Return whether a local layer belongs to the partial-KV transferable set."""
        return (
            self.group_indices[local_layer_index] in self._partial_transferable_groups
            and self.layer_names[local_layer_index] in self._partial_transferable_layers
        )

    def _validate_matched_local_layers(
        self,
        layer_pairs_by_pp_rank: dict[int, list[tuple[int, int]]],
        *,
        allow_missing_rebuild_layers: bool = False,
    ) -> None:
        """Ensure producer metadata covers every layer required by this pull."""
        matched_local_layer_indices = {
            local_layer_index for layer_pairs in layer_pairs_by_pp_rank.values() for local_layer_index, _ in layer_pairs
        }
        missing_local_layer_indices = set(range(len(self.layer_names))) - matched_local_layer_indices
        if not missing_local_layer_indices:
            return

        if allow_missing_rebuild_layers and self.partial_kv_handoff is not None:
            disallowed_missing = [
                layer_index
                for layer_index in sorted(missing_local_layer_indices)
                if self.group_indices[layer_index] not in self._partial_rebuild_groups
            ]
            if not disallowed_missing:
                return
            missing_transferable_layers = [self.layer_names[layer_index] for layer_index in disallowed_missing]
            raise ValueError(
                "Mooncake producer metadata is missing transferable layers required by this worker: "
                f"{missing_transferable_layers}"
            )

        missing_local_layers = [self.layer_names[layer_index] for layer_index in sorted(missing_local_layer_indices)]
        raise ValueError(
            f"Mooncake producer metadata is missing layers required by this worker: {missing_local_layers}"
        )

    def add_not_transfer_request(self, request_id: str) -> None:
        """Complete a health probe without reading producer KV cache."""
        self.finished_requests.put((request_id, False))

    @staticmethod
    def _get_pull_transfer_mode(vllm_config: VllmConfig) -> str:
        assert vllm_config.kv_transfer_config is not None
        mode = vllm_config.kv_transfer_config.get_from_extra_config("pull_transfer_mode", "request")
        if mode not in ("batch", "request"):
            raise ValueError(f"Mooncake pull_transfer_mode must be 'batch' or 'request', got {mode!r}")
        return mode

    def add_requests(
        self,
        remote_engine_id: str,
        requests: dict[str, ReqMeta],
    ) -> None:
        """Queue requests for one remote engine."""
        if requests:
            self.request_queue.put((remote_engine_id, requests))

    def get_and_clear_finished_requests(self) -> KVConnectorTransferResults:
        """Drain completion and failure together for each finished request."""
        results = KVConnectorTransferResults()
        while True:
            try:
                request_id, failed = self.finished_requests.get_nowait()
            except queue.Empty:
                return results
            results.finished_recving.add(request_id)
            if failed:
                results.failed_recving.add(request_id)

    def get_and_clear_invalid_block_ids(self) -> set[int]:
        """Drain local block IDs affected by failed pull attempts."""
        with self.invalid_block_ids_lock:
            invalid_block_ids = self.invalid_block_ids
            self.invalid_block_ids = set()
        return invalid_block_ids

    def run(self) -> None:
        """Consume queued requests and invoke the transfer implementation."""
        torch.npu.set_device(self.device)
        self.ready_event.set()
        while True:
            self._process_next()

    def _allocate_selection_index_offset(self, remote_engine_id: str, count: int) -> int:
        """Reserve consecutive replica indices on the receiving thread across queue items."""
        # Stagger co-DP workers by rank to reduce intra-request collisions on a single producer replica.
        # TODO: With asymmetric dual-DCP (e.g. remote_dcp=2, local_dcp=4), workers sharing the same
        # remote stripe parity (e.g. dcp_rank 0 and 2) can still map to the same replica under linear
        # rank staggering; revisit with stripe-aware grouping if asymmetric dual-DCP becomes common.
        initial_offset = self._dp_index + self.tp_rank + self.pcp_rank + getattr(self, "pp_rank", 0)
        start = self._replica_selection_counters.get(remote_engine_id, initial_offset)
        self._replica_selection_counters[remote_engine_id] = start + count
        return start

    def _process_next_request(self) -> None:
        """Process one queue item with independent request completion."""
        remote_engine_id, requests = self.request_queue.get()
        try:
            try:
                endpoints = {(request.remote_host, request.remote_port) for request in requests.values()}
                remote_host, remote_port = self._get_remote_endpoint(endpoints)
                allow_missing_rebuild = bool(requests) and all(request.partial_kv for request in requests.values())
                with self._allow_missing_rebuild_layers_ctx(allow_missing_rebuild):
                    remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
                start = self._allocate_selection_index_offset(remote_engine_id, len(requests))
            except Exception:
                # No READs have been submitted, so all requests can finish immediately.
                logger.exception("Mooncake request metadata lookup failed for remote engine %s", remote_engine_id)
                for request_id, request in requests.items():
                    self._finish_request(request_id, request, True)
                return

            for selection_index, (request_id, request) in enumerate(requests.items(), start=start):
                try:
                    futures, error = self._submit_transfer_group(
                        remote_engine_id, remote_metadata, {request_id: request}, selection_index
                    )
                    # Partial submission failures must drain already submitted READs too.
                    self._track_request(request_id, request, futures, error)
                except Exception:
                    # Retain this request's unknown in-flight blocks, but continue the group.
                    logger.exception(
                        "Unexpected Mooncake processing failure for request %s from remote engine %s",
                        request_id,
                        remote_engine_id,
                    )
        except Exception:
            # Retain unknown in-flight blocks rather than publish unsafe completion.
            logger.exception("Unexpected Mooncake request processing failure for remote engine %s", remote_engine_id)
        finally:
            self.request_queue.task_done()

    def _process_next_batch(self) -> None:
        """Process one queue item with a batch completion barrier."""
        remote_engine_id, requests = self.request_queue.get()
        try:
            failed_request_ids: set[str] = set()
            future_to_task: dict[Future[None], tuple[int, int, int, set[str]]] = {}
            try:
                endpoints = {(request.remote_host, request.remote_port) for request in requests.values()}
                remote_host, remote_port = self._get_remote_endpoint(endpoints)
                allow_missing_rebuild = bool(requests) and all(request.partial_kv for request in requests.values())
                with self._allow_missing_rebuild_layers_ctx(allow_missing_rebuild):
                    remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
                start = self._allocate_selection_index_offset(remote_engine_id, len(requests))
                future_to_task, submission_error = self._submit_transfer_group(
                    remote_engine_id, remote_metadata, requests, start
                )
                for future in as_completed(future_to_task):
                    remote_pp_rank, remote_pcp_rank, remote_tp_rank, request_ids = future_to_task[future]
                    try:
                        future.result()
                    except Exception:
                        logger.exception(
                            "Mooncake transfer task failed for remote PP rank %s, PCP rank %s, TP rank %s, requests=%s",
                            remote_pp_rank,
                            remote_pcp_rank,
                            remote_tp_rank,
                            sorted(request_ids),
                        )
                        failed_request_ids.update(request_ids)

                if submission_error is not None:
                    raise submission_error
            except Exception:
                failed_request_ids = set(requests)
                # An aggregation/bookkeeping exception can interrupt as_completed.
                # Drain all known READs before the finally block publishes failures.
                for future in future_to_task:
                    if not future.done():
                        with suppress(Exception):
                            future.result()
                logger.exception(
                    "Mooncake batch pull failed for remote engine %s, marking batch requests failed: %s",
                    remote_engine_id,
                    sorted(failed_request_ids),
                )
            finally:
                for request_id, request in requests.items():
                    self._finish_request(request_id, request, request_id in failed_request_ids)
        except Exception:
            # Retain unknown in-flight blocks rather than publish unsafe completion.
            logger.exception("Unexpected Mooncake batch processing failure for remote engine %s", remote_engine_id)
        finally:
            self.request_queue.task_done()

    def _finish_request(self, request_id: str, request: ReqMeta, failed: bool) -> None:
        """Publish completion only after all submitted reads have stopped."""
        if failed:
            self._mark_request_failed(request)
        self.finished_requests.put((request_id, failed))

    def _track_request(
        self,
        request_id: str,
        request: ReqMeta,
        future_to_task: dict[Future[None], tuple[int, int, int, set[str]]],
        submission_error: Exception | None,
    ) -> None:
        """Track completion without occupying a pool thread to wait for it."""
        # Track every future before adding callbacks: completed futures invoke
        # callbacks immediately. Even after a partial submission failure, wait
        # for every submitted READ before allowing the request's blocks to free.
        pending = set(future_to_task)
        failed = submission_error is not None
        if submission_error is not None:
            logger.error("Mooncake request %s submission failed: %s", request_id, submission_error)
        if not pending:
            self._finish_request(request_id, request, failed)
            return
        completion_lock = threading.Lock()
        registering = True
        finished = False

        def finish_if_ready() -> None:
            nonlocal finished
            # Called under completion_lock, including from the fallback path.
            if not registering and not pending and not finished:
                self._finish_request(request_id, request, failed)
                finished = True

        def on_done(future: Future[None]) -> None:
            nonlocal failed
            task_failed = False
            try:
                future.result()
            except Exception:
                task_failed = True
                logger.exception("Mooncake transfer task failed for request %s", request_id)
            with completion_lock:
                failed = failed or task_failed
                pending.discard(future)
                finish_if_ready()

        try:
            for future in future_to_task:
                future.add_done_callback(on_done)
        except Exception:
            with completion_lock:
                failed = True
            logger.exception("Mooncake callback registration failed for request %s; draining READs", request_id)
            # Some callbacks may already be attached (or running). Reuse their
            # idempotent completion path, waiting for every submitted READ.
            for future in future_to_task:
                on_done(future)
        finally:
            with completion_lock:
                registering = False
                finish_if_ready()

    def _mark_request_failed(self, request_metadata: ReqMeta) -> None:
        if not self.can_report_invalid_block_ids:
            return
        with self.invalid_block_ids_lock:
            for group_block_ids in request_metadata.local_block_ids:
                self.invalid_block_ids.update(group_block_ids)

    @staticmethod
    def _get_remote_endpoint(
        endpoints: set[tuple[str, int]],
    ) -> tuple[str, int]:
        if len(endpoints) != 1:
            raise ValueError(
                f"Requests for one remote engine must share one scheduler endpoint, got {sorted(endpoints)}"
            )
        return next(iter(endpoints))

    def _build_remote_transfer_layout(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
    ) -> tuple[
        dict[int, dict[tuple[int, int], list[list[int]]]],
        dict[int, list[tuple[int, int]]],
    ]:
        """Build per-PP layer matches and producer PCP/TP candidates.

        Candidate ranks are TP-major/PCP-minor flattened worker ranks. Groups
        use the same layout as ``remote_tp_rank_groups``:
        one outer entry per required remote head/TP piece and one inner list of
        replica candidates (DCP=1) or participating DCP shards (DCP>1).
        """
        if remote_metadata.use_kv_pp and (
            remote_metadata.dcp_size != 1
            or any(size > 1 for pp in remote_metadata.metadata_by_pp_rank.values() for size in pp.layer_dcp_sizes)
        ):
            raise ValueError("Mooncake producer cannot enable KV parallel and DCP together")
        groups_by_pp_rank: dict[int, dict[tuple[int, int], list[list[int]]]] = {}
        layer_pairs_by_pp_rank: dict[int, list[tuple[int, int]]] = {}
        matched_local_layer_indices: set[int] = set()
        # Local spec and remote sequence layout -> topology-derived candidate
        # groups before the per-layer KVPP owner filter.
        raw_tp_rank_groups_by_spec: dict[tuple[int, int, tuple[int, ...]], list[list[int]]] = {}

        for remote_pp_rank, pp_metadata in sorted(remote_metadata.metadata_by_pp_rank.items()):
            layer_index_pairs: list[tuple[int, int]] = []
            groups_by_layer_pair: dict[tuple[int, int], list[list[int]]] = {}
            remote_layer_index_by_name = {
                layer_name: layer_index for layer_index, layer_name in enumerate(pp_metadata.layer_names)
            }
            # remote_layer_index -> TP-major/PCP-minor flattened worker ranks
            # that physically own this layer.
            owner_worker_ranks_by_layer_index: list[set[int]] = [set() for _ in pp_metadata.layer_names]
            if remote_metadata.use_kv_pp:
                for remote_pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items():
                    for remote_tp_rank, tp_metadata in pcp_metadata.metadata_by_tp_rank.items():
                        worker_rank = remote_tp_rank * remote_metadata.pcp_size + remote_pcp_rank
                        for owned_remote_layer_index in tp_metadata.layer_indices:
                            owner_worker_ranks_by_layer_index[owned_remote_layer_index].add(worker_rank)

            for local_layer_index, layer_name in enumerate(self.layer_names):
                remote_layer_index = remote_layer_index_by_name.get(layer_name)
                if remote_layer_index is None:
                    continue

                layer_pair = (local_layer_index, remote_layer_index)
                layer_index_pairs.append(layer_pair)
                matched_local_layer_indices.add(local_layer_index)
                local_spec_index = self.spec_indices[local_layer_index]
                layout_key = (
                    local_spec_index,
                    pp_metadata.layer_dcp_sizes[remote_layer_index],
                    tuple(pp_metadata.block_size_scales[remote_layer_index]),
                )
                raw_tp_rank_groups = raw_tp_rank_groups_by_spec.get(layout_key)
                if raw_tp_rank_groups is None:
                    raw_tp_rank_groups = self._get_layer_remote_tp_rank_groups(
                        local_layer_index,
                        remote_layer_index,
                        self.kv_cache_specs[local_spec_index],
                        pp_metadata,
                        remote_metadata.pcp_size,
                        remote_metadata.tp_size,
                        remote_metadata.dcp_size,
                    )
                    raw_tp_rank_groups_by_spec[layout_key] = raw_tp_rank_groups

                remote_tp_rank_groups = raw_tp_rank_groups
                if remote_metadata.use_kv_pp:
                    owner_worker_ranks = owner_worker_ranks_by_layer_index[remote_layer_index]
                    remote_tp_rank_groups = [
                        [worker_rank for worker_rank in group if worker_rank in owner_worker_ranks]
                        for group in remote_tp_rank_groups
                    ]
                    if any(not group for group in remote_tp_rank_groups):
                        raise ValueError(
                            "Mooncake KV parallel metadata has no producer PCP/TP worker owning "
                            f"layer {layer_name!r} for every required TP group on PP rank {remote_pp_rank}"
                        )
                groups_by_layer_pair[layer_pair] = remote_tp_rank_groups

            layer_pairs_by_pp_rank[remote_pp_rank] = layer_index_pairs
            groups_by_pp_rank[remote_pp_rank] = groups_by_layer_pair

        self._validate_matched_local_layers(
            layer_pairs_by_pp_rank,
            allow_missing_rebuild_layers=self._allow_missing_rebuild_layers,
        )
        return groups_by_pp_rank, layer_pairs_by_pp_rank

    def _get_layer_remote_tp_rank_groups(
        self,
        local_layer_index: int,
        remote_layer_index: int,
        spec: KVCacheSpec,
        remote_metadata: MooncakePPTransferMetadata,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
    ) -> list[list[int]]:
        """Infer one matched layer's TP strategy and remote rank groups."""
        self._validate_nhd_tp(self.layer_names[local_layer_index], remote_metadata, remote_tp_size)
        if isinstance(spec, MambaSpec):
            if getattr(spec, "tp_replicated", False):
                # PLE keeps the complete state on every PCP/TP worker.
                return [list(range(remote_pcp_size * remote_tp_size))]
            return self._get_mamba_remote_tp_rank_groups(
                remote_pcp_size,
                remote_tp_size,
            )

        local_dcp_size, remote_dcp_size = self._get_attention_dcp_sizes(spec, remote_layer_index, remote_metadata)
        fixed_total_num_kv_heads = None
        if is_circular_kv_cache_spec(spec) or isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
            local_num_kv_heads = remote_num_kv_heads = 1
            fixed_total_num_kv_heads = 1
        elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            local_axis = self.layer_names[local_layer_index] in getattr(self, "nhd_layers", ())
            remote_axis = remote_metadata.layer_names[remote_layer_index] in getattr(remote_metadata, "nhd_layers", ())
            local_num_kv_heads = self.block_shapes[local_layer_index][0][local_axis]
            remote_num_kv_heads = remote_metadata.block_shapes[remote_layer_index][0][remote_axis]
        else:
            raise NotImplementedError(f"Mooncake pull has no TP grouping rule for KV cache spec {type(spec).__name__}")

        total_num_kv_heads = self._infer_total_num_kv_heads(
            local_num_kv_heads=local_num_kv_heads,
            remote_num_kv_heads=remote_num_kv_heads,
            local_pcp_size=self.pcp_size,
            remote_pcp_size=remote_pcp_size,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            fixed_total_num_kv_heads=fixed_total_num_kv_heads,
        )
        return self._get_attention_remote_tp_rank_groups(
            remote_tp_size=remote_tp_size,
            remote_pcp_size=remote_pcp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            total_num_kv_heads=total_num_kv_heads,
        )

    def _get_attention_dcp_sizes(
        self,
        spec: KVCacheSpec,
        remote_layer_index: int,
        remote_metadata: MooncakePPTransferMetadata,
    ) -> tuple[int, int]:
        """Resolve each endpoint's sequence layout from its cache spec."""
        return get_spec_dcp_size(spec, self.dcp_size), remote_metadata.layer_dcp_sizes[remote_layer_index]

    def _get_mamba_remote_tp_rank_groups(
        self,
        remote_pcp_size: int,
        remote_tp_size: int,
    ) -> list[list[int]]:
        """Each Mamba PCP/TP worker owns a required head shard, not a replica."""
        local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        local_size = self.pcp_size * self.tp_size
        remote_size = remote_pcp_size * remote_tp_size
        larger_size, smaller_size = max(local_size, remote_size), min(local_size, remote_size)
        if smaller_size <= 0 or larger_size % smaller_size:
            raise ValueError(
                "Mooncake Mamba head shard sizes must have an integer ratio, "
                f"got local={local_size}, remote={remote_size}"
            )
        ratio = larger_size // smaller_size
        if remote_size >= local_size:
            remote_ranks = range(local_rank * ratio, (local_rank + 1) * ratio)
        else:
            remote_ranks = range(local_rank // ratio, local_rank // ratio + 1)
        # Head shards follow transfer worker IDs: TP-major, PCP-minor.
        return [[rank] for rank in remote_ranks]

    def _infer_total_num_kv_heads(
        self,
        local_num_kv_heads: int,
        remote_num_kv_heads: int | None,
        local_pcp_size: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        local_dcp_size: int,
        remote_dcp_size: int,
        fixed_total_num_kv_heads: int | None,
    ) -> int:
        """Infer and validate the total KV heads for one transfer spec."""
        if fixed_total_num_kv_heads is not None:
            return fixed_total_num_kv_heads
        if remote_num_kv_heads is None:
            raise ValueError("Remote KV head count is required when it cannot be inferred from the cache spec")
        assert max(self.tp_size, remote_tp_size) % min(self.tp_size, remote_tp_size) == 0
        assert max(local_num_kv_heads, remote_num_kv_heads) % min(local_num_kv_heads, remote_num_kv_heads) == 0
        local_dcp_tp_size = 1 if local_dcp_size == 1 else local_dcp_size // local_pcp_size
        remote_dcp_tp_size = 1 if remote_dcp_size == 1 else remote_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        inferred_total_heads: set[int] = set()
        if local_num_kv_heads > 1:
            inferred_total_heads.add(local_num_kv_heads * local_head_tp_size)
        if remote_num_kv_heads > 1:
            inferred_total_heads.add(remote_num_kv_heads * remote_head_tp_size)
        if local_dcp_tp_size > 1 and local_num_kv_heads == 1:
            inferred_total_heads.add(local_head_tp_size)
        if remote_dcp_tp_size > 1 and remote_num_kv_heads == 1:
            inferred_total_heads.add(remote_head_tp_size)

        if not inferred_total_heads:
            inferred_total_heads.add(min(local_head_tp_size, remote_head_tp_size))
        if len(inferred_total_heads) != 1:
            raise ValueError(f"Mooncake inferred inconsistent total KV head counts: {sorted(inferred_total_heads)}")

        return inferred_total_heads.pop()

    def _get_attention_remote_tp_rank_groups(
        self,
        remote_tp_size: int,
        remote_pcp_size: int,
        local_dcp_size: int,
        remote_dcp_size: int,
        total_num_kv_heads: int,
    ) -> list[list[int]]:
        """Build remote TP groups from an already inferred head topology.

        Each result entry covers one intersection between this local rank's
        head interval and a remote head shard. Its rank list contains either
        interchangeable replicas or all DCP ranks for that remote head shard.
        """
        local_dcp_tp_size = 1 if local_dcp_size == 1 else local_dcp_size // self.pcp_size
        remote_dcp_tp_size = 1 if remote_dcp_size == 1 else remote_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        local_head_tp_rank = self.tp_rank // local_dcp_tp_size
        local_head_interval = self._get_head_interval(local_head_tp_rank, local_head_tp_size, total_num_kv_heads)

        ranks_by_head_piece: dict[tuple[int, int], list[int]] = {}
        num_remote_dcp_groups = remote_pcp_size * remote_tp_size // remote_dcp_size
        for remote_dcp_group_rank in range(num_remote_dcp_groups):
            remote_rank_start = remote_dcp_group_rank * remote_dcp_size
            remote_tp_rank = remote_rank_start // remote_pcp_size
            remote_head_tp_rank = remote_tp_rank // remote_dcp_tp_size
            remote_head_interval = self._get_head_interval(remote_head_tp_rank, remote_head_tp_size, total_num_kv_heads)
            head_start = max(local_head_interval[0], remote_head_interval[0])
            head_end = min(local_head_interval[1], remote_head_interval[1])
            if head_start >= head_end:
                continue
            group_workers = range(remote_rank_start, remote_rank_start + remote_dcp_size)
            ranks_by_head_piece.setdefault((head_start, head_end), []).extend(
                sorted(group_workers, key=lambda rank: worker_rank_to_dcp_rank(rank, remote_pcp_size, remote_dcp_size))
            )

        if not ranks_by_head_piece:
            raise ValueError(
                "MooncakeConnector found no remote TP group for local rank "
                f"{self.pcp_rank}/{self.tp_rank}, local_pcp/tp={self.pcp_size}/{self.tp_size}, "
                f"remote_pcp/tp={remote_pcp_size}/{remote_tp_size}, "
                f"total_heads={total_num_kv_heads}, local_dcp={local_dcp_size}, remote_dcp={remote_dcp_size}"
            )
        return [ranks for _, ranks in sorted(ranks_by_head_piece.items())]

    @staticmethod
    def _get_head_interval(
        tp_rank: int,
        tp_size: int,
        total_num_kv_heads: int,
    ) -> tuple[int, int]:
        if total_num_kv_heads >= tp_size:
            heads_per_rank = total_num_kv_heads // tp_size
            start = tp_rank * heads_per_rank
            return start, start + heads_per_rank

        replication_size = tp_size // total_num_kv_heads
        head_index = tp_rank // replication_size
        return head_index, head_index + 1

    def _submit_transfer_group(
        self,
        remote_engine_id: str,
        remote_metadata: MooncakeTransferMetadataGroups,
        requests: dict[str, ReqMeta],
        selection_index_offset: int = 0,
    ) -> tuple[dict[Future[None], tuple[int, int, int, set[str]]], Exception | None]:
        """Submit buckets, retaining submitted futures if a later submission fails."""
        # Cache block mappings for this producer-engine batch:
        # request_id -> (local_spec_index, normalized_remote_tp_rank_groups) ->
        # [(selected_remote_tp_rank, local_kernel_block_ids,
        #   remote_kernel_block_ids), ...].
        # Layers with the same spec and candidate topology share their block
        # mapping across PP ranks. Candidate groups are part of the key because
        # KVPP layers using the same spec can have different owner TP ranks.
        transfer_block_ids_by_spec: dict[
            str,
            dict[
                tuple[int, int, tuple[tuple[int, ...], ...], int, tuple[int, ...]],
                list[tuple[int, list[int], list[int]]],
            ],
        ] = {}
        # future -> (remote_pp_rank, remote_pcp_rank, remote_tp_rank,
        # affected_request_ids). A failed replica/TP task marks only the
        # requests represented in that bucket.
        future_to_task: dict[Future[None], tuple[int, int, int, set[str]]] = {}
        submission_error: Exception | None = None
        try:
            tp_rank_groups_by_pp_rank = self.remote_tp_rank_groups[remote_engine_id]
            layer_pairs_by_pp_rank = self.remote_layer_index_pairs[remote_engine_id]
            for remote_pp_rank, layer_pairs in layer_pairs_by_pp_rank.items():
                pp_metadata = remote_metadata.metadata_by_pp_rank[remote_pp_rank]
                transfer_block_buckets, request_ids_by_remote_rank = self._build_transfer_block_buckets(
                    pp_metadata,
                    layer_pairs,
                    tp_rank_groups_by_pp_rank[remote_pp_rank],
                    remote_metadata.pcp_size,
                    remote_metadata.dcp_size,
                    requests,
                    transfer_block_ids_by_spec,
                    selection_index_offset=selection_index_offset,
                )
                for (remote_pcp_rank, remote_tp_rank), transfer_entries_by_spec in transfer_block_buckets.items():
                    request_ids = request_ids_by_remote_rank[(remote_pcp_rank, remote_tp_rank)]
                    future = self.executor.submit(
                        self._execute_tp_transfer_bucket,
                        remote_pp_rank,
                        remote_pcp_rank,
                        remote_tp_rank,
                        remote_metadata.pcp_size,
                        remote_metadata.tp_size,
                        remote_metadata.dcp_size,
                        pp_metadata,
                        transfer_entries_by_spec,
                        metadata_snapshot=remote_metadata,
                    )
                    future_to_task[future] = (
                        remote_pp_rank,
                        remote_pcp_rank,
                        remote_tp_rank,
                        request_ids,
                    )
        except Exception as exc:
            submission_error = exc

        return future_to_task, submission_error

    def _build_transfer_block_buckets(
        self,
        remote_metadata: MooncakePPTransferMetadata,
        layer_pairs: list[tuple[int, int]],
        tp_rank_groups_by_layer: dict[tuple[int, int], list[list[int]]],
        remote_pcp_size: int,
        remote_dcp_size: int,
        requests: dict[str, ReqMeta],
        transfer_block_ids_by_spec: dict[
            str,
            dict[
                tuple[int, int, tuple[tuple[int, ...], ...], int, tuple[int, ...]],
                list[tuple[int, list[int], list[int]]],
            ],
        ],
        selection_index_offset: int = 0,
    ) -> tuple[
        dict[tuple[int, int], dict[int, dict[tuple[int, int], list[tuple[str, list[int], list[int]]]]]],
        dict[tuple[int, int], set[str]],
    ]:
        """Bucket one PP rank's requests by PCP replica, TP, spec, and layer."""
        # (remote_pcp_rank, remote_tp_rank) -> local_spec_index ->
        # (local_layer_index, remote_layer_index) ->
        # [(request_id, local_kernel_block_ids, remote_kernel_block_ids), ...]
        transfer_block_buckets: dict[
            tuple[int, int],
            dict[
                int,
                dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
            ],
        ] = {}
        # (remote_pcp_rank, remote_tp_rank) -> requests with at least one
        # transfer entry in the bucket.
        request_ids_by_remote_rank: dict[tuple[int, int], set[str]] = {}
        for selection_index, (request_id, request_metadata) in enumerate(
            requests.items(), start=selection_index_offset
        ):
            if request_metadata.partial_kv:
                if self.partial_kv_handoff is None:
                    raise ValueError(
                        f"Mooncake received partial-KV request {request_id!r} without a handoff descriptor"
                    )
                partial_kv_end: int | None = request_metadata.num_computed_tokens + request_metadata.num_external_tokens
            else:
                partial_kv_end = None
            request_block_ids_by_spec = transfer_block_ids_by_spec.setdefault(request_id, {})
            for local_layer_index, remote_layer_index in layer_pairs:
                if request_metadata.partial_kv and not self._is_transferable_local_layer(local_layer_index):
                    continue
                spec_index = self.spec_indices[local_layer_index]
                spec = self.kv_cache_specs[spec_index]
                layer_pair = (local_layer_index, remote_layer_index)
                remote_tp_rank_groups = tp_rank_groups_by_layer[layer_pair]
                local_dcp_size, layer_remote_dcp_size = self._get_attention_dcp_sizes(
                    spec, remote_layer_index, remote_metadata
                )
                cache_key = (
                    spec_index,
                    layer_remote_dcp_size,
                    tuple(tuple(group) for group in remote_tp_rank_groups),
                    remote_metadata.group_indices[remote_layer_index],
                    # Request mappings can span PP ranks with different layouts.
                    (
                        self.group_indices[local_layer_index],
                        local_dcp_size,
                        layer_remote_dcp_size,
                        remote_metadata.layer_block_sizes[remote_layer_index],
                        remote_metadata.block_size_scales[remote_layer_index][0],
                        remote_metadata.cp_kv_cache_interleave_size,
                        remote_metadata.indexer_replication_sizes[remote_layer_index],
                    ),
                )
                transfer_block_ids = request_block_ids_by_spec.get(cache_key)
                if transfer_block_ids is None:
                    group_index = self.group_indices[local_layer_index]
                    if not isinstance(spec, MambaSpec):
                        local_kernel_block_size = (
                            self.layer_block_sizes[local_layer_index] // self.block_size_scales[local_layer_index][0]
                        )
                        remote_kernel_block_size = (
                            remote_metadata.layer_block_sizes[remote_layer_index]
                            // remote_metadata.block_size_scales[remote_layer_index][0]
                        )
                        assert local_kernel_block_size == remote_kernel_block_size, (
                            "MooncakeConnector does not support different local and remote kernel block size %s | %s.",
                            local_kernel_block_size,
                            remote_kernel_block_size,
                        )
                    group_is_host_resident = bool(self.kv_cache_config.kv_cache_groups[group_index].host_resident)
                    local_group_num_blocks = (
                        getattr(self.kv_cache_config, "hisparse_host_num_blocks", None)
                        if group_is_host_resident
                        else getattr(self.local_metadata, "num_blocks", None)
                    )
                    if local_group_num_blocks is None:
                        local_group_num_blocks = getattr(self.local_metadata, "num_blocks", None)
                    remote_group_num_blocks = getattr(remote_metadata, "num_blocks", None)
                    compute_kwargs: dict[str, Any] = {
                        "num_external_tokens": request_metadata.num_external_tokens,
                        "local_num_blocks": local_group_num_blocks,
                        "remote_num_blocks": remote_group_num_blocks,
                    }
                    if partial_kv_end is not None:
                        compute_kwargs["partial_kv_end"] = partial_kv_end
                    remote_group_index = remote_metadata.group_indices[remote_layer_index]
                    if remote_group_index >= len(request_metadata.remote_block_ids):
                        raise ValueError(
                            f"Mooncake request {request_id!r} missing remote_block_ids for remote group "
                            f"{remote_group_index} (have {len(request_metadata.remote_block_ids)} groups)"
                        )
                    transfer_block_ids = self._compute_group_block_ids(
                        request_id,
                        remote_tp_rank_groups,
                        layer_remote_dcp_size,
                        spec_index,
                        self.layer_block_sizes[local_layer_index],
                        remote_metadata.layer_block_sizes[remote_layer_index],
                        request_metadata.local_block_ids[group_index],
                        request_metadata.local_full_block_ids[group_index],
                        request_metadata.remote_block_ids[remote_group_index],
                        request_metadata.local_num_prompt_tokens,
                        request_metadata.remote_num_prompt_tokens,
                        request_metadata.num_computed_tokens,
                        self.block_size_scales[local_layer_index][0],
                        remote_metadata.block_size_scales[remote_layer_index][0],
                        spec,
                        selection_index,
                        remote_metadata.cp_kv_cache_interleave_size,
                        local_dcp_size,
                        remote_metadata.indexer_replication_sizes[remote_layer_index],
                        include_last_prompt_token=group_is_host_resident,
                        **compute_kwargs,
                    )
                    request_block_ids_by_spec[cache_key] = transfer_block_ids

                for remote_worker_rank, local_block_ids, remote_block_ids in transfer_block_ids:
                    remote_tp_rank, remote_pcp_rank = divmod(
                        remote_worker_rank,
                        remote_pcp_size,
                    )
                    remote_rank = (remote_pcp_rank, remote_tp_rank)
                    request_ids_by_remote_rank.setdefault(remote_rank, set()).add(request_id)
                    transfer_entries_by_spec = transfer_block_buckets.setdefault(remote_rank, {})
                    transfer_entries_by_layer = transfer_entries_by_spec.setdefault(spec_index, {})
                    transfer_entries_by_layer.setdefault(layer_pair, []).append(
                        (request_id, local_block_ids, remote_block_ids)
                    )
        return transfer_block_buckets, request_ids_by_remote_rank

    @staticmethod
    def _expand_block_ids(block_ids: list[int], scale: int) -> list[int]:
        """Expand logical block IDs into contiguous kernel block IDs."""
        if scale == 1:
            return block_ids
        return [block_id * scale + offset for block_id in block_ids for offset in range(scale)]

    def _select_remote_tp_rank(self, candidate_tp_ranks: list[int], selection_index: int) -> int:
        """Select a replicated producer TP rank using round-robin."""
        return candidate_tp_ranks[selection_index % len(candidate_tp_ranks)]

    def _compute_group_block_ids(
        self,
        request_id: str,
        remote_tp_rank_groups: list[list[int]],
        remote_dcp_size: int,
        spec_index: int,
        local_block_size: int,
        remote_block_size: int,
        local_group_block_ids: list[int],
        local_full_group_block_ids: list[int],
        remote_group_block_ids: list[int],
        local_num_prompt_tokens: int,
        remote_num_prompt_tokens: int,
        num_computed_tokens: int,
        local_block_size_scale: int,
        remote_block_size_scale: int,
        spec: KVCacheSpec,
        selection_index: int,
        remote_interleave_size: int,
        local_dcp_size: int | None = None,
        remote_indexer_replication_size: int = 1,
        *,
        include_last_prompt_token: bool = False,
        partial_kv_end: int | None = None,
        num_external_tokens: int | None = None,
        local_num_blocks: int | None = None,
        remote_num_blocks: int | None = None,
    ) -> list[tuple[int, list[int], list[int]]]:
        """Pair remote TP ranks with local and remote kernel block IDs."""
        if local_dcp_size is None:
            local_dcp_size = get_spec_dcp_size(spec, self.dcp_size)
        local_dcp_rank = get_spec_dcp_rank(spec, self.dcp_rank, self.tp_rank) if local_dcp_size > 1 else 0
        is_replicated_sfa_indexer = isinstance(spec, AscendSFAIndexerCacheSpec) and (
            spec.sfa_dcp_replicated_indexer_size > 1 or remote_indexer_replication_size > 1
        )
        full_attention = isinstance(spec, (FullAttentionSpec, MLAAttentionSpec))
        is_dcp_transfer = (
            (local_dcp_size > 1 or remote_dcp_size > 1) and full_attention and not is_replicated_sfa_indexer
        )
        if is_circular_kv_cache_spec(spec):
            if len(local_group_block_ids) != 1 or len(remote_group_block_ids) != 1:
                raise ValueError(
                    "Mooncake circular cache requires exactly one block per request: "
                    f"request={request_id!r}, local={local_group_block_ids}, "
                    f"remote={remote_group_block_ids}"
                )
            local_bid = local_group_block_ids[0]
            remote_bid = remote_group_block_ids[0]
            if (
                type(local_bid) is not int
                or local_bid <= 0
                or (local_num_blocks is not None and local_bid >= local_num_blocks)
                or type(remote_bid) is not int
                or remote_bid <= 0
                or (remote_num_blocks is not None and remote_bid >= remote_num_blocks)
            ):
                raise ValueError(
                    "Mooncake circular cache requires in-range positive integer logical block IDs: "
                    f"request={request_id!r}, local={local_group_block_ids} (cap={local_num_blocks}), "
                    f"remote={remote_group_block_ids} (cap={remote_num_blocks})"
                )
            local_kernel_block_ids = self._expand_block_ids(
                local_group_block_ids,
                local_block_size_scale,
            )
            remote_kernel_block_ids = self._expand_block_ids(
                remote_group_block_ids,
                remote_block_size_scale,
            )
            if len(local_kernel_block_ids) != len(remote_kernel_block_ids):
                raise ValueError(
                    "Mooncake circular cache requires equal P/D physical block counts: "
                    f"request={request_id!r}, local={len(local_kernel_block_ids)}, "
                    f"remote={len(remote_kernel_block_ids)}"
                )
        elif isinstance(spec, SlidingWindowSpec):
            local_unhashed_start_idx = len(local_full_group_block_ids) - len(local_group_block_ids)
            # P publishes a window-sized suffix. Recover its logical position
            # before intersecting it with D's unhashed suffix; prefix hits and
            # different windows in a uniform group need not start together.
            remote_end_idx = (remote_num_prompt_tokens + remote_block_size - 1) // remote_block_size
            remote_start_idx = max(0, remote_end_idx - len(remote_group_block_ids))
            # Non-prefix-cacheable SWA groups (e.g. bounded-replay SWA) do not
            # retain global-prefix hits locally; only hashed prefix pages owned
            # by this SWA group count as locally resident history.
            swa_prefix_cacheable = bool(getattr(spec, "prefix_cacheable", True)) and bool(
                getattr(spec, "participates_in_prefix_caching", True)
            )
            local_swa_resident_tokens = (
                min(num_computed_tokens, local_unhashed_start_idx * local_block_size) if swa_prefix_cacheable else 0
            )
            swa_start_token = local_swa_resident_tokens if num_external_tokens is not None else num_computed_tokens
            max_transfer_end = (
                local_num_prompt_tokens if include_last_prompt_token else max(local_num_prompt_tokens - 1, 0)
            )
            if num_external_tokens is not None:
                required_end = min(num_computed_tokens + num_external_tokens, max_transfer_end)
                if remote_num_prompt_tokens < required_end:
                    raise ValueError(
                        "Mooncake SWA remote_num_prompt_tokens does not cover the requested transfer range: "
                        f"request={request_id!r}, remote_num_prompt_tokens={remote_num_prompt_tokens}, "
                        f"required_end={required_end}"
                    )
            else:
                required_end = min(max_transfer_end, remote_num_prompt_tokens)
            # Validate every candidate SWA logical page (type and negotiated pool
            # capacity) unconditionally BEFORE expansion or alignment—even when
            # the required live window is empty (e.g. a 1-token prompt).
            for r_idx, r_bid in enumerate(remote_group_block_ids):
                if (
                    type(r_bid) is not int
                    or r_bid < 0
                    or (remote_num_blocks is not None and r_bid >= remote_num_blocks)
                ):
                    raise ValueError(
                        "Mooncake SWA remote block table contains an invalid or out-of-range logical page: "
                        f"request={request_id!r}, remote_offset={r_idx}, block_id={r_bid!r}, "
                        f"cap={remote_num_blocks}"
                    )
            for l_idx, l_bid in enumerate(local_group_block_ids):
                if type(l_bid) is not int or l_bid < 0 or (local_num_blocks is not None and l_bid >= local_num_blocks):
                    raise ValueError(
                        "Mooncake SWA local block table contains an invalid or out-of-range logical page: "
                        f"request={request_id!r}, local_offset={l_idx}, block_id={l_bid!r}, "
                        f"cap={local_num_blocks}"
                    )
            if num_external_tokens is not None and required_end > swa_start_token:
                window_history = max(spec.sliding_window - 1, 0) + getattr(spec, "extra_retained_tokens", 0)
                needed_start_token = max(local_swa_resident_tokens, required_end - window_history)
                # Every logical page intersecting the live SWA window
                # [needed_start_token, required_end) must exist and be non-null
                # in-range on both sides BEFORE expansion or alignment.
                first_req_remote_page = needed_start_token // remote_block_size
                end_req_remote_page = (required_end + remote_block_size - 1) // remote_block_size
                for r_page in range(first_req_remote_page, end_req_remote_page):
                    r_off = r_page - remote_start_idx
                    req_r_bid = remote_group_block_ids[r_off] if 0 <= r_off < len(remote_group_block_ids) else None
                    if (
                        type(req_r_bid) is not int
                        or req_r_bid <= 0
                        or (remote_num_blocks is not None and req_r_bid >= remote_num_blocks)
                    ):
                        raise ValueError(
                            "Mooncake SWA remote block table does not cover the required live window "
                            f"with in-range non-null pages: request={request_id!r}, "
                            f"needed=[{needed_start_token}, {required_end}), missing_remote_page={r_page}, "
                            f"block_id={req_r_bid!r}, cap={remote_num_blocks}"
                        )
                first_req_local_page = needed_start_token // local_block_size
                end_req_local_page = (required_end + local_block_size - 1) // local_block_size
                for l_page in range(first_req_local_page, end_req_local_page):
                    req_l_bid = local_full_group_block_ids[l_page] if l_page < len(local_full_group_block_ids) else None
                    if (
                        type(req_l_bid) is not int
                        or req_l_bid <= 0
                        or (local_num_blocks is not None and req_l_bid >= local_num_blocks)
                    ):
                        raise ValueError(
                            "Mooncake SWA local block table does not cover the required live window "
                            f"with in-range non-null pages: request={request_id!r}, "
                            f"needed=[{needed_start_token}, {required_end}), missing_local_page={l_page}, "
                            f"block_id={req_l_bid!r}, cap={local_num_blocks}"
                        )
            else:
                needed_start_token = swa_start_token
            if local_block_size == remote_block_size:
                start_idx = max(local_unhashed_start_idx, remote_start_idx)
                if num_external_tokens is not None and required_end > swa_start_token:
                    # Skip leading NULL_BLOCK padding pages strictly below the live window.
                    start_idx = max(start_idx, needed_start_token // local_block_size)
                local_swa_slice = local_group_block_ids[start_idx - local_unhashed_start_idx :]
                remote_swa_slice = remote_group_block_ids[start_idx - remote_start_idx :]
                if num_external_tokens is not None:
                    for pair_idx, (l_bid, r_bid) in enumerate(zip(local_swa_slice, remote_swa_slice)):
                        if l_bid <= 0 or r_bid <= 0:
                            raise ValueError(
                                "Mooncake SWA equal-page transfer slice contains a null logical page: "
                                f"request={request_id!r}, slice_offset={pair_idx}, "
                                f"local_block={l_bid!r}, remote_block={r_bid!r}"
                            )
                local_kernel_block_ids = self._expand_block_ids(local_swa_slice, local_block_size_scale)
                remote_kernel_block_ids = self._expand_block_ids(remote_swa_slice, remote_block_size_scale)
            else:
                local_ids, remote_ids = align_swa_blocks(
                    local_group_block_ids,
                    remote_group_block_ids,
                    local_unhashed_start_idx,
                    remote_start_idx,
                    local_block_size,
                    remote_block_size,
                    local_block_size_scale,
                    remote_block_size_scale,
                    swa_start_token,
                    remote_num_prompt_tokens,
                )
                local_kernel_block_ids, remote_kernel_block_ids = local_ids.tolist(), remote_ids.tolist()
            if num_external_tokens is not None and required_end > swa_start_token:
                kernel_block_size = local_block_size // local_block_size_scale
                if required_end > needed_start_token:
                    required_kblocks = (
                        required_end + kernel_block_size - 1
                    ) // kernel_block_size - needed_start_token // kernel_block_size
                    if (
                        len(local_kernel_block_ids) < required_kblocks
                        or len(remote_kernel_block_ids) < required_kblocks
                    ):
                        raise ValueError(
                            "Mooncake SWA aligned kernel blocks do not cover the required live window: "
                            f"request={request_id!r}, required_blocks={required_kblocks}, "
                            f"local={len(local_kernel_block_ids)}, remote={len(remote_kernel_block_ids)}"
                        )
        elif full_attention:
            if is_dcp_transfer:
                local_kernel_block_size = local_block_size // local_block_size_scale
                remote_kernel_block_size = remote_block_size // remote_block_size_scale
                if local_kernel_block_size != remote_kernel_block_size:
                    raise ValueError(
                        "Mooncake DCP requires the same P/D kernel block size: "
                        f"local={local_kernel_block_size}, remote={remote_kernel_block_size}"
                    )

                kernel_block_size = local_kernel_block_size
                # An effective-DCP1 cache is contiguous, regardless of the
                # service's configured interleave (e.g. replicated KV heads).
                local_interleave = (
                    self.vllm_config.parallel_config.cp_kv_cache_interleave_size
                    if local_dcp_size > 1
                    else local_block_size
                )
                remote_interleave = remote_interleave_size if remote_dcp_size > 1 else remote_block_size
                for side, page_size, interleave in (
                    ("local", local_block_size, local_interleave),
                    ("remote", remote_block_size, remote_interleave),
                ):
                    if interleave <= 0 or interleave % kernel_block_size:
                        raise ValueError(
                            f"Mooncake {side} DCP interleave must be a positive multiple of the kernel block size: "
                            f"interleave={interleave}, kernel_block_size={kernel_block_size}"
                        )
                    if page_size % interleave:
                        raise ValueError(
                            f"Mooncake DCP interleave must divide the {side} scheduler page size: "
                            f"interleave={interleave}, page_size={page_size}"
                        )

                # A hacky optimization: skip the last prompt token by default
                # since Decode replays it in disaggregated P/D, avoiding the
                # tail block transfer when it holds only that token. However,
                # this optimization is disallowed in two cases:
                # 1) Prefill already truncated the last token (need_truncate=True,
                #    remote_num_prompt_tokens < local_num_prompt_tokens), so
                #    all remote tokens are required.
                # 2) Decode consumers like HiSparse Host Source must restore all
                #    blocks, including the tail block (include_last_prompt_token=True).
                max_transfer_end = (
                    local_num_prompt_tokens if include_last_prompt_token else max(local_num_prompt_tokens - 1, 0)
                )
                if partial_kv_end is None and num_external_tokens is not None:
                    required_end = min(num_computed_tokens + num_external_tokens, max_transfer_end)
                    if remote_num_prompt_tokens < required_end:
                        raise ValueError(
                            "Mooncake DCP remote_num_prompt_tokens does not cover the requested transfer range: "
                            f"request={request_id!r}, remote_num_prompt_tokens={remote_num_prompt_tokens}, "
                            f"required_end={required_end}"
                        )
                end_token = (
                    partial_kv_end
                    if partial_kv_end is not None
                    else min(
                        max_transfer_end,
                        remote_num_prompt_tokens,
                    )
                )
                if end_token <= num_computed_tokens:
                    return []
                start_token = num_computed_tokens // kernel_block_size * kernel_block_size
                # Visit only stripes owned by this D rank. Within each stripe,
                # one entry covers a whole kernel block, including prefix/tail
                # boundary blocks. Both page tables use absolute local positions.
                first_stripe = start_token // local_interleave
                first_stripe += (local_dcp_rank - first_stripe) % local_dcp_size
                end_stripe = (end_token + local_interleave - 1) // local_interleave
                block_ids_by_remote_dcp_rank: dict[int, tuple[list[int], list[int]]] = {}
                for stripe in range(first_stripe, end_stripe, local_dcp_size):
                    stripe_start = stripe * local_interleave
                    for token_start in range(
                        max(start_token, stripe_start),
                        min(end_token, stripe_start + local_interleave),
                        kernel_block_size,
                    ):
                        local_token = stripe // local_dcp_size * local_interleave + token_start - stripe_start
                        remote_stripe, remote_stripe_offset = divmod(token_start, remote_interleave)
                        remote_dcp_rank = remote_stripe % remote_dcp_size
                        remote_token = remote_stripe // remote_dcp_size * remote_interleave + remote_stripe_offset
                        local_page, local_offset = divmod(local_token, local_block_size)
                        remote_page, remote_offset = divmod(remote_token, remote_block_size)
                        if local_page >= len(local_full_group_block_ids) or remote_page >= len(remote_group_block_ids):
                            raise ValueError(
                                "Mooncake DCP block tables do not cover the requested transfer token range"
                            )
                        local_block_id = local_full_group_block_ids[local_page]
                        remote_block_id = remote_group_block_ids[remote_page]
                        if (
                            type(local_block_id) is not int
                            or local_block_id <= 0
                            or (local_num_blocks is not None and local_block_id >= local_num_blocks)
                            or type(remote_block_id) is not int
                            or remote_block_id <= 0
                            or (remote_num_blocks is not None and remote_block_id >= remote_num_blocks)
                        ):
                            raise ValueError(
                                "Mooncake DCP block tables contain an invalid, null, or out-of-range logical page "
                                f"in the transfer range: request={request_id!r}, local_page={local_page}, "
                                f"local_block={local_block_id!r} (cap={local_num_blocks}), "
                                f"remote_page={remote_page}, remote_block={remote_block_id!r} (cap={remote_num_blocks})"
                            )
                        local_ids, remote_ids = block_ids_by_remote_dcp_rank.setdefault(remote_dcp_rank, ([], []))
                        local_ids.append(local_block_id * local_block_size_scale + local_offset // kernel_block_size)
                        remote_ids.append(
                            remote_block_id * remote_block_size_scale + remote_offset // kernel_block_size
                        )

                transfer_block_ids: list[tuple[int, list[int], list[int]]] = []
                for candidate_tp_ranks in remote_tp_rank_groups:
                    if remote_dcp_size == 1:
                        remote_tp_ranks = [self._select_remote_tp_rank(candidate_tp_ranks, selection_index)]
                    else:
                        if len(candidate_tp_ranks) % remote_dcp_size != 0:
                            raise ValueError(
                                "Mooncake DCP candidate rank count must be a multiple of remote DCP size: "
                                f"ranks={candidate_tp_ranks}, remote_dcp={remote_dcp_size}"
                            )
                        num_remote_replicas = len(candidate_tp_ranks) // remote_dcp_size
                        replica_start = selection_index % num_remote_replicas * remote_dcp_size
                        remote_tp_ranks = candidate_tp_ranks[replica_start : replica_start + remote_dcp_size]
                    transfer_block_ids.extend(
                        (remote_tp_ranks[rank], local_ids, remote_ids)
                        for rank, (local_ids, remote_ids) in block_ids_by_remote_dcp_rank.items()
                    )
                return transfer_block_ids
            kernel_block_size = local_block_size // local_block_size_scale
            remote_start_block_idx = num_computed_tokens // kernel_block_size
            if partial_kv_end is not None:
                local_kernel_block_ids, remote_kernel_block_ids = self._slice_partial_kv_blocks(
                    request_id=request_id,
                    local_full_group_block_ids=local_full_group_block_ids,
                    remote_group_block_ids=remote_group_block_ids,
                    local_block_size_scale=local_block_size_scale,
                    remote_block_size_scale=remote_block_size_scale,
                    kernel_block_size=kernel_block_size,
                    num_computed_tokens=num_computed_tokens,
                    partial_kv_end=partial_kv_end,
                    local_num_blocks=local_num_blocks,
                    remote_num_blocks=remote_num_blocks,
                )
            else:
                # Validate coverage and contributing logical pages BEFORE expansion.
                total_local_kblocks = len(local_group_block_ids) * local_block_size_scale
                total_remote_kblocks = max(
                    0, len(remote_group_block_ids) * remote_block_size_scale - remote_start_block_idx
                )
                max_transfer_end = (
                    local_num_prompt_tokens if include_last_prompt_token else max(local_num_prompt_tokens - 1, 0)
                )
                if num_external_tokens is not None:
                    required_end = min(num_computed_tokens + num_external_tokens, max_transfer_end)
                    if remote_num_prompt_tokens < required_end:
                        raise ValueError(
                            "Mooncake full-KV remote_num_prompt_tokens does not cover the requested transfer range: "
                            f"request={request_id!r}, remote_num_prompt_tokens={remote_num_prompt_tokens}, "
                            f"required_end={required_end}"
                        )
                else:
                    required_end = min(max_transfer_end, remote_num_prompt_tokens)
                if required_end > num_computed_tokens:
                    required_kernel_blocks = (
                        required_end + kernel_block_size - 1
                    ) // kernel_block_size - remote_start_block_idx
                    if total_local_kblocks < required_kernel_blocks or total_remote_kblocks < required_kernel_blocks:
                        raise ValueError(
                            "Mooncake full-KV block tables do not cover the requested transfer range: "
                            f"request={request_id!r}, required_blocks={required_kernel_blocks}, "
                            f"local={total_local_kblocks}, remote={total_remote_kblocks}, "
                            f"start_token={num_computed_tokens}, end_token={required_end}, "
                            f"kernel_block_size={kernel_block_size}"
                        )
                transferred_kernel_blocks = min(total_local_kblocks, total_remote_kblocks)
                if transferred_kernel_blocks > 0:
                    num_local_pages = (transferred_kernel_blocks + local_block_size_scale - 1) // local_block_size_scale
                    for l_idx in range(num_local_pages):
                        local_bid = local_group_block_ids[l_idx]
                        if (
                            type(local_bid) is not int
                            or local_bid <= 0
                            or (local_num_blocks is not None and local_bid >= local_num_blocks)
                        ):
                            raise ValueError(
                                "Mooncake full-KV local block table contains an invalid, null, or out-of-range "
                                f"logical page: request={request_id!r}, local_page_offset={l_idx}, "
                                f"block_id={local_bid!r}, cap={local_num_blocks}"
                            )
                    first_remote_page = remote_start_block_idx // remote_block_size_scale
                    end_remote_page = (
                        remote_start_block_idx + transferred_kernel_blocks + remote_block_size_scale - 1
                    ) // remote_block_size_scale
                    for r_idx in range(first_remote_page, end_remote_page):
                        remote_bid = remote_group_block_ids[r_idx]
                        if (
                            type(remote_bid) is not int
                            or remote_bid <= 0
                            or (remote_num_blocks is not None and remote_bid >= remote_num_blocks)
                        ):
                            raise ValueError(
                                "Mooncake full-KV remote block table contains an invalid, null, or out-of-range "
                                f"logical page: request={request_id!r}, remote_page={r_idx}, "
                                f"block_id={remote_bid!r}, cap={remote_num_blocks}"
                            )
                local_kernel_block_ids = self._expand_block_ids(local_group_block_ids, local_block_size_scale)
                remote_kernel_block_ids = self._expand_block_ids(remote_group_block_ids, remote_block_size_scale)[
                    remote_start_block_idx:
                ]
        elif isinstance(spec, MambaSpec):
            local_bid = local_group_block_ids[-spec.num_speculative_blocks - 1]
            remote_bid = remote_group_block_ids[-1]
            if (
                type(local_bid) is not int
                or local_bid <= 0
                or (local_num_blocks is not None and local_bid >= local_num_blocks)
                or type(remote_bid) is not int
                or remote_bid <= 0
                or (remote_num_blocks is not None and remote_bid >= remote_num_blocks)
            ):
                raise ValueError(
                    "Mooncake Mamba state requires in-range positive integer logical block IDs: "
                    f"request={request_id!r}, local={local_bid!r} (cap={local_num_blocks}), "
                    f"remote={remote_bid!r} (cap={remote_num_blocks})"
                )
            local_kernel_block_ids = [local_bid]
            remote_kernel_block_ids = [remote_bid]
        else:
            raise NotImplementedError(f"Mooncake block ID expansion does not support {type(spec).__name__}")

        num_kernel_blocks = min(len(local_kernel_block_ids), len(remote_kernel_block_ids))
        local_kernel_block_ids = local_kernel_block_ids[:num_kernel_blocks]
        remote_kernel_block_ids = remote_kernel_block_ids[:num_kernel_blocks]
        return [
            (
                candidate_tp_ranks[0]
                if len(candidate_tp_ranks) == 1
                else self._select_remote_tp_rank(candidate_tp_ranks, selection_index),
                local_kernel_block_ids,
                remote_kernel_block_ids,
            )
            for candidate_tp_ranks in remote_tp_rank_groups
        ]

    def _slice_partial_kv_blocks(
        self,
        *,
        request_id: str,
        local_full_group_block_ids: list[int],
        remote_group_block_ids: list[int],
        local_block_size_scale: int,
        remote_block_size_scale: int,
        kernel_block_size: int,
        num_computed_tokens: int,
        partial_kv_end: int,
        local_num_blocks: int | None = None,
        remote_num_blocks: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Align and slice local/remote kernel blocks for a partial-KV range."""
        if num_computed_tokens % kernel_block_size != 0 or partial_kv_end % kernel_block_size != 0:
            raise ValueError(
                "Mooncake partial-KV token boundaries must align to kernel_block_size: "
                f"request={request_id!r}, start={num_computed_tokens}, end={partial_kv_end}, "
                f"kernel_block_size={kernel_block_size}"
            )
        start_block_idx = num_computed_tokens // kernel_block_size
        end_block_idx = partial_kv_end // kernel_block_size
        total_local_kblocks = len(local_full_group_block_ids) * local_block_size_scale
        total_remote_kblocks = len(remote_group_block_ids) * remote_block_size_scale
        if end_block_idx > total_local_kblocks or end_block_idx > total_remote_kblocks:
            raise ValueError(
                "Mooncake partial-KV block tables do not cover the requested token range: "
                f"request={request_id!r}, end_block_idx={end_block_idx}, "
                f"local={total_local_kblocks}, remote={total_remote_kblocks}"
            )
        if end_block_idx > start_block_idx:
            first_local_page = start_block_idx // local_block_size_scale
            end_local_page = (end_block_idx + local_block_size_scale - 1) // local_block_size_scale
            for l_idx in range(first_local_page, end_local_page):
                local_bid = local_full_group_block_ids[l_idx]
                if (
                    type(local_bid) is not int
                    or local_bid <= 0
                    or (local_num_blocks is not None and local_bid >= local_num_blocks)
                ):
                    raise ValueError(
                        "Mooncake partial-KV local block table contains an invalid, null, or out-of-range "
                        f"logical page: request={request_id!r}, local_page={l_idx}, "
                        f"block_id={local_bid!r}, cap={local_num_blocks}"
                    )
            first_remote_page = start_block_idx // remote_block_size_scale
            end_remote_page = (end_block_idx + remote_block_size_scale - 1) // remote_block_size_scale
            for r_idx in range(first_remote_page, end_remote_page):
                remote_bid = remote_group_block_ids[r_idx]
                if (
                    type(remote_bid) is not int
                    or remote_bid <= 0
                    or (remote_num_blocks is not None and remote_bid >= remote_num_blocks)
                ):
                    raise ValueError(
                        "Mooncake partial-KV remote block table contains an invalid, null, or out-of-range "
                        f"logical page: request={request_id!r}, remote_page={r_idx}, "
                        f"block_id={remote_bid!r}, cap={remote_num_blocks}"
                    )
        local_full_kernel_ids = self._expand_block_ids(local_full_group_block_ids, local_block_size_scale)
        remote_full_kernel_ids = self._expand_block_ids(remote_group_block_ids, remote_block_size_scale)
        return (
            local_full_kernel_ids[start_block_idx:end_block_idx],
            remote_full_kernel_ids[start_block_idx:end_block_idx],
        )

    @staticmethod
    def _prepare_block_transfer_ranges(
        local_block_ids: list[int], remote_block_ids: list[int], coalesce: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return local/remote start block IDs and block counts for each transfer range."""
        local_ids = np.asarray(local_block_ids, dtype=np.uint64)
        remote_ids = np.asarray(remote_block_ids, dtype=np.uint64)
        if not coalesce or not local_ids.size:
            return local_ids, remote_ids, np.ones(local_ids.size, dtype=np.uint64)
        breaks = np.flatnonzero((np.diff(local_ids) != 1) | (np.diff(remote_ids) != 1)) + 1
        starts = np.concatenate(([0], breaks))
        lengths = np.diff(np.concatenate((starts, [local_ids.size]))).astype(np.uint64)
        return local_ids[starts], remote_ids[starts], lengths

    @staticmethod
    def _append_block_transfer_addresses(
        block_transfer_ranges: tuple[np.ndarray, np.ndarray, np.ndarray],
        local_base_addr: int,
        remote_base_addr: int,
        local_block_stride: int,
        remote_block_stride: int,
        transfer_len: int,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
        local_inner_offset: int = 0,
        remote_inner_offset: int = 0,
        address_components_cache: dict[tuple[str, tuple[str, bool] | None, int], Any] | None = None,
        request_cache_key: tuple[str, bool] | None = None,
    ) -> None:
        """Append addresses from block transfer ranges prepared for one request."""
        local_starts, remote_starts, block_counts = block_transfer_ranges
        if transfer_len <= 0 or not local_starts.size:
            return
        if local_starts.size == 1:
            src_list.append(
                np.array(
                    [local_base_addr + int(local_starts[0]) * local_block_stride + local_inner_offset],
                    dtype=np.uint64,
                )
            )
            dst_list.append(
                np.array(
                    [remote_base_addr + int(remote_starts[0]) * remote_block_stride + remote_inner_offset],
                    dtype=np.uint64,
                )
            )
            length_list.append(np.array([transfer_len * int(block_counts[0])], dtype=np.uint64))
            return
        if address_components_cache is None:
            address_components_cache = {}
        # Byte offsets and lengths are shared across layers with matching layouts.
        # Keep bases and head offsets outside the cache; cached arrays stay read-only.
        local_key = ("local", request_cache_key, local_block_stride)
        local_offsets = address_components_cache.get(local_key)
        if local_offsets is None:
            local_offsets = local_starts * np.uint64(local_block_stride)
            address_components_cache[local_key] = local_offsets
        remote_key = ("remote", request_cache_key, remote_block_stride)
        remote_offsets = address_components_cache.get(remote_key)
        if remote_offsets is None:
            remote_offsets = remote_starts * np.uint64(remote_block_stride)
            address_components_cache[remote_key] = remote_offsets
        src_addrs = local_offsets + np.uint64(local_base_addr + local_inner_offset)
        dst_addrs = remote_offsets + np.uint64(remote_base_addr + remote_inner_offset)
        length_key = ("lengths", request_cache_key, transfer_len)
        lengths = address_components_cache.get(length_key)
        if lengths is None:
            lengths = block_counts * np.uint64(transfer_len)
            address_components_cache[length_key] = lengths
        src_list.append(src_addrs)
        dst_list.append(dst_addrs)
        length_list.append(lengths)

    def _append_spec_transfer_addresses(
        self,
        spec_index: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
    ) -> Callable[[], None] | None:
        """Append all layers and requests belonging to one local spec."""
        spec = self.kv_cache_specs[spec_index]
        if isinstance(spec, MambaSpec):
            mamba_src: list[int] = []
            mamba_dst: list[int] = []
            mamba_lengths: list[int] = []
            self._append_mamba_transfer_addresses(
                spec,
                remote_pcp_rank,
                remote_tp_rank,
                remote_tp_size,
                transfer_entries_by_layer,
                remote_metadata,
                mamba_src,
                mamba_dst,
                mamba_lengths,
            )
            if mamba_src:
                src_list.append(as_uint64_transfer_array(mamba_src))
                dst_list.append(as_uint64_transfer_array(mamba_dst))
                length_list.append(as_uint64_transfer_array(mamba_lengths))
            return None

        block_ids_by_request: dict[str, tuple[list[int], list[int]]] = {}
        for (local_layer_index, _), transfer_entries in transfer_entries_by_layer.items():
            for request_id, local_block_ids, remote_block_ids in transfer_entries:
                if len(local_block_ids) != len(remote_block_ids):
                    raise ValueError(
                        f"Mooncake block ID count mismatch for request {request_id!r}, "
                        f"layer {self.layer_names[local_layer_index]!r}: "
                        f"local={len(local_block_ids)}, remote={len(remote_block_ids)}"
                    )
                block_ids = (local_block_ids, remote_block_ids)
                previous_block_ids = block_ids_by_request.setdefault(request_id, block_ids)
                if previous_block_ids != block_ids:
                    raise ValueError(f"Mooncake block IDs differ within spec {spec_index} for request {request_id!r}")

        if not any(local_block_ids for local_block_ids, _ in block_ids_by_request.values()):
            return None

        # Scope all derived arrays/lists to this spec and remote transfer bucket.
        address_components_cache: dict[tuple[str, tuple[str, bool] | None, int], Any] = {}
        block_transfer_ranges_by_request: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def get_block_transfer_ranges(request_id: str, coalesce: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Some layouts only need single blocks (padding or partial heads).
            # Build each required representation once and reuse it across layers.
            key = (request_id, coalesce)
            if key not in block_transfer_ranges_by_request:
                local_ids, remote_ids = block_ids_by_request[request_id]
                block_transfer_ranges_by_request[key] = self._prepare_block_transfer_ranges(
                    local_ids, remote_ids, coalesce
                )
            return block_transfer_ranges_by_request[key]

        remote_tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        first_local, first_remote = next(iter(transfer_entries_by_layer))
        nhd = self._validate_nhd_tp(self.layer_names[first_local], remote_metadata, remote_tp_size)
        if nhd and (
            self.layer_names[first_local] not in self.nhd_layers
            or remote_metadata.layer_names[first_remote] not in remote_metadata.nhd_layers
        ):
            raise ValueError("Ordinary Mooncake NHD transfer requires matching P/D layouts")
        transfer_whole_block = is_circular_kv_cache_spec(spec) or isinstance(
            spec,
            (MLAAttentionSpec, SlidingWindowMLASpec, AscendSFAIndexerCacheSpec),
        )
        if transfer_whole_block or nhd:
            for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
                local_base_addrs = self.kv_caches_base_addr[local_layer_index]
                remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
                if len(local_base_addrs) != len(remote_base_addrs):
                    raise ValueError(
                        f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                        f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                    )
                for cache_index, (local_base_addr, remote_base_addr) in enumerate(
                    zip(local_base_addrs, remote_base_addrs)
                ):
                    if is_circular_kv_cache_spec(spec) or nhd:
                        local_shape = self.block_shapes[local_layer_index][cache_index]
                        remote_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                        if local_shape != remote_shape:
                            raise ValueError(
                                f"Mooncake circular cache layout mismatch for layer "
                                f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                                f"local={local_shape}, remote={remote_shape}"
                            )
                    local_block_stride = self.block_strides[local_layer_index][cache_index]
                    remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                    local_block_len = self.block_lens[local_layer_index][cache_index]
                    remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                    if local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake whole-block length mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                            f"local={local_block_len}, remote={remote_block_len}"
                        )
                    coalesce = local_block_stride == remote_block_stride == local_block_len
                    for request_id, _, _ in transfer_entries:
                        self._append_block_transfer_addresses(
                            block_transfer_ranges=get_block_transfer_ranges(request_id, coalesce),
                            local_base_addr=local_base_addr,
                            remote_base_addr=remote_base_addr,
                            local_block_stride=local_block_stride,
                            remote_block_stride=remote_block_stride,
                            transfer_len=local_block_len,
                            src_list=src_list,
                            dst_list=dst_list,
                            length_list=length_list,
                            address_components_cache=address_components_cache,
                            request_cache_key=(request_id, coalesce),
                        )
            return None

        if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            raise NotImplementedError(f"Mooncake transfer address calculation does not support {type(spec).__name__}")

        first_local_layer_index, first_remote_layer_index = next(iter(transfer_entries_by_layer))
        local_num_heads = self.block_shapes[first_local_layer_index][0][0]
        remote_num_heads = remote_metadata.block_shapes[first_remote_layer_index][0][0]
        local_attention_dcp_size, remote_attention_dcp_size = self._get_attention_dcp_sizes(
            spec, first_remote_layer_index, remote_metadata
        )
        total_num_kv_heads = self._infer_total_num_kv_heads(
            local_num_kv_heads=local_num_heads,
            remote_num_kv_heads=remote_num_heads,
            local_pcp_size=self.pcp_size,
            remote_pcp_size=remote_pcp_size,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_attention_dcp_size,
            remote_dcp_size=remote_attention_dcp_size,
            fixed_total_num_kv_heads=None,
        )
        local_dcp_tp_size = 1 if local_attention_dcp_size == 1 else local_attention_dcp_size // self.pcp_size
        remote_dcp_tp_size = 1 if remote_attention_dcp_size == 1 else remote_attention_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        local_head_tp_rank = self.tp_rank // local_dcp_tp_size
        remote_head_tp_rank = remote_tp_rank // remote_dcp_tp_size
        local_head_start, local_head_end = self._get_head_interval(
            local_head_tp_rank, local_head_tp_size, total_num_kv_heads
        )
        remote_head_start, remote_head_end = self._get_head_interval(
            remote_head_tp_rank, remote_head_tp_size, total_num_kv_heads
        )
        transfer_head_start = max(local_head_start, remote_head_start)
        transfer_head_end = min(local_head_end, remote_head_end)
        if transfer_head_start >= transfer_head_end:
            raise ValueError(
                f"Mooncake found no head overlap for local TP {self.tp_rank} and remote TP {remote_tp_rank}"
            )
        if local_head_end - local_head_start != local_num_heads:
            raise ValueError(
                f"Mooncake local HND head shape does not match inferred topology for spec {spec_index}: "
                f"shape={local_num_heads}, interval={local_head_end - local_head_start}"
            )
        if remote_head_end - remote_head_start != remote_num_heads:
            raise ValueError(
                f"Mooncake remote HND head shape does not match inferred topology for spec {spec_index}: "
                f"shape={remote_num_heads}, interval={remote_head_end - remote_head_start}"
            )

        local_head_offset = transfer_head_start - local_head_start
        remote_head_offset = transfer_head_start - remote_head_start
        num_transfer_heads = transfer_head_end - transfer_head_start
        whole_heads = (
            local_head_offset == 0
            and remote_head_offset == 0
            and num_transfer_heads == local_num_heads == remote_num_heads
        )
        for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
            local_base_addrs = self.kv_caches_base_addr[local_layer_index]
            remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
            if len(local_base_addrs) != len(remote_base_addrs):
                raise ValueError(
                    f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                    f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                )
            if self.block_shapes[local_layer_index][0][0] != local_num_heads:
                raise ValueError(f"Mooncake local head count differs within spec {spec_index}")
            if remote_metadata.block_shapes[remote_layer_index][0][0] != remote_num_heads:
                raise ValueError(f"Mooncake remote head count differs within local spec {spec_index}")

            component_spans: list[tuple[int, int, int, int, int]] = []
            for cache_index, (local_base_addr, remote_base_addr) in enumerate(zip(local_base_addrs, remote_base_addrs)):
                local_block_shape = self.block_shapes[local_layer_index][cache_index]
                remote_block_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                if not local_block_shape or local_block_shape[0] != local_num_heads:
                    raise ValueError(
                        f"Mooncake local K/V head counts differ for layer {self.layer_names[local_layer_index]!r}"
                    )
                if not remote_block_shape or remote_block_shape[0] != remote_num_heads:
                    raise ValueError(
                        f"Mooncake remote K/V head counts differ for layer {self.layer_names[local_layer_index]!r}"
                    )

                local_block_stride = self.block_strides[local_layer_index][cache_index]
                remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                local_block_len = self.block_lens[local_layer_index][cache_index]
                remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                if local_block_len % local_num_heads or remote_block_len % remote_num_heads:
                    raise ValueError(
                        f"Mooncake HND block length is not divisible by head count for layer "
                        f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                    )
                local_head_len = local_block_len // local_num_heads
                remote_head_len = remote_block_len // remote_num_heads
                if local_head_len != remote_head_len:
                    raise ValueError(
                        f"Mooncake P/D head length mismatch for layer {self.layer_names[local_layer_index]!r}, "
                        f"cache {cache_index}: local={local_head_len}, remote={remote_head_len}"
                    )
                transfer_len = num_transfer_heads * local_head_len
                if whole_heads:
                    component_spans.append(
                        (local_base_addr, remote_base_addr, local_block_stride, remote_block_stride, transfer_len)
                    )
                    continue
                local_inner_offset = local_head_offset * local_head_len
                remote_inner_offset = remote_head_offset * remote_head_len
                coalesce = (
                    local_block_stride == local_block_len == transfer_len
                    and remote_block_stride == remote_block_len == transfer_len
                )
                for request_id, _, _ in transfer_entries:
                    self._append_block_transfer_addresses(
                        block_transfer_ranges=get_block_transfer_ranges(request_id, coalesce),
                        local_base_addr=local_base_addr,
                        remote_base_addr=remote_base_addr,
                        local_block_stride=local_block_stride,
                        remote_block_stride=remote_block_stride,
                        transfer_len=transfer_len,
                        local_inner_offset=local_inner_offset,
                        remote_inner_offset=remote_inner_offset,
                        src_list=src_list,
                        dst_list=dst_list,
                        length_list=length_list,
                        address_components_cache=address_components_cache,
                        request_cache_key=(request_id, coalesce),
                    )
            if whole_heads:
                for (
                    local_base_addr,
                    remote_base_addr,
                    local_block_stride,
                    remote_block_stride,
                    transfer_len,
                ) in coalesce_adjacent_page_components(component_spans):
                    coalesce = local_block_stride == remote_block_stride == transfer_len
                    for request_id, _, _ in transfer_entries:
                        self._append_block_transfer_addresses(
                            block_transfer_ranges=get_block_transfer_ranges(request_id, coalesce),
                            local_base_addr=local_base_addr,
                            remote_base_addr=remote_base_addr,
                            local_block_stride=local_block_stride,
                            remote_block_stride=remote_block_stride,
                            transfer_len=transfer_len,
                            src_list=src_list,
                            dst_list=dst_list,
                            length_list=length_list,
                            address_components_cache=address_components_cache,
                            request_cache_key=(request_id, coalesce),
                        )

        return None

    def _execute_tp_transfer_bucket(
        self,
        remote_pp_rank: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        remote_metadata: MooncakePPTransferMetadata,
        transfer_entries_by_spec: dict[
            int,
            dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        ],
        metadata_snapshot: MooncakeTransferMetadataGroups | None = None,
    ) -> None:
        """Calculate addresses and execute one remote PP/PCP/TP transfer bucket.

        ``transfer_entries_by_spec`` maps local spec index to layer-index pairs,
        then to ``(request_id, local_block_ids, remote_block_ids)`` records.
        """
        post_read_actions: list[Callable[[], None]] = []
        src_chunks: list[npt.NDArray[np.uint64]] = []
        dst_chunks: list[npt.NDArray[np.uint64]] = []
        length_chunks: list[npt.NDArray[np.uint64]] = []
        for spec_index, transfer_entries_by_layer in transfer_entries_by_spec.items():
            # Equal local specs can correspond to different remote group or
            # sequence layouts. Only share block/address caches within one layout.
            local_groups = getattr(self, "group_indices", ())
            remote_groups = getattr(remote_metadata, "group_indices", ())
            remote_dcp_sizes = getattr(remote_metadata, "layer_dcp_sizes", ())
            remote_block_sizes = getattr(remote_metadata, "layer_block_sizes", ())
            remote_scales = getattr(remote_metadata, "block_size_scales", ())
            remote_indexer_reps = getattr(remote_metadata, "indexer_replication_sizes", ())
            entries_by_layout: dict[
                tuple[int, int, int, int, int, int],
                dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
            ] = {}
            for layer_pair, entries in transfer_entries_by_layer.items():
                local_layer_index, remote_layer_index = layer_pair
                layout_key = (
                    local_groups[local_layer_index] if local_layer_index < len(local_groups) else spec_index,
                    remote_groups[remote_layer_index] if remote_layer_index < len(remote_groups) else spec_index,
                    (
                        remote_dcp_sizes[remote_layer_index]
                        if remote_layer_index < len(remote_dcp_sizes)
                        else remote_dcp_size
                    ),
                    remote_block_sizes[remote_layer_index] if remote_layer_index < len(remote_block_sizes) else 0,
                    (
                        remote_scales[remote_layer_index][0]
                        if remote_layer_index < len(remote_scales) and remote_scales[remote_layer_index]
                        else 1
                    ),
                    remote_indexer_reps[remote_layer_index] if remote_layer_index < len(remote_indexer_reps) else 0,
                )
                entries_by_layout.setdefault(layout_key, {})[layer_pair] = entries
            for grouped_entries in entries_by_layout.values():
                post_read_action = self._append_spec_transfer_addresses(
                    spec_index=spec_index,
                    remote_pcp_rank=remote_pcp_rank,
                    remote_tp_rank=remote_tp_rank,
                    remote_pcp_size=remote_pcp_size,
                    remote_tp_size=remote_tp_size,
                    remote_dcp_size=remote_dcp_size,
                    transfer_entries_by_layer=grouped_entries,
                    remote_metadata=remote_metadata,
                    src_list=src_chunks,
                    dst_list=dst_chunks,
                    length_list=length_chunks,
                )
                if post_read_action is not None:
                    post_read_actions.append(post_read_action)

        src_addrs = concat_uint64_chunks(src_chunks)
        if not src_addrs.size:
            return
        dst_addrs = concat_uint64_chunks(dst_chunks)
        lengths = concat_uint64_chunks(length_chunks)
        tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        session_id = f"{tp_metadata.local_ip}:{tp_metadata.te_rpc_port}"
        request_ids = sorted(
            {
                request_id
                for transfer_entries_by_layer in transfer_entries_by_spec.values()
                for transfer_entries in transfer_entries_by_layer.values()
                for request_id, _, _ in transfer_entries
            }
        )
        transfer_start_time = time.perf_counter()
        ret = batch_transfer_sync_read(self.engine, session_id, src_addrs, dst_addrs, lengths)
        if ret < 0:
            if self.vllm_config.parallel_config.enable_fault_tolerance and metadata_snapshot is not None:
                invalidate_cached_metadata(
                    self.remote_metadata,
                    metadata_snapshot.engine_id,
                    metadata_snapshot,
                    self.remote_metadata_lock,
                )
            raise RuntimeError(
                "Mooncake KV transfer failed for remote "
                f"PP/PCP/TP rank {remote_pp_rank}/{remote_pcp_rank}/{remote_tp_rank}, ret={ret}"
            )
        for action in post_read_actions:
            action()
        transfer_elapsed_ms = (time.perf_counter() - transfer_start_time) * 1000
        logger.info(
            "KV cache transfer for requests %s took %.2f ms (%d ranges, %d bytes). "
            "local_ip %s local_device_id %s remote_session_id %s",
            request_ids,
            transfer_elapsed_ms,
            int(lengths.size),
            int(lengths.sum()),
            self.local_metadata.local_ip,
            self.tp_rank,
            session_id,
        )

    @staticmethod
    def _validate_remote_metadata(
        metadata: MooncakeTransferMetadataGroups,
        expected_engine_id: str,
    ) -> None:
        if metadata.engine_id != expected_engine_id:
            raise ValueError(
                "Mooncake producer metadata engine ID mismatch: expected "
                f"{expected_engine_id!r}, got {metadata.engine_id!r}"
            )
        if not metadata.metadata_by_pp_rank:
            raise ValueError("Mooncake producer scheduler returned no PP metadata")
        expected_pp_ranks = set(range(metadata.pp_size))
        if set(metadata.metadata_by_pp_rank) != expected_pp_ranks:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete PP ranks: "
                f"expected {sorted(expected_pp_ranks)}, got {sorted(metadata.metadata_by_pp_rank)}"
            )
        if metadata.pcp_size <= 0:
            raise ValueError(f"Mooncake producer returned invalid PCP size {metadata.pcp_size}")

        empty_pcp_ranks = [
            (pp_rank, pcp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            for pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items()
            if not pcp_metadata.metadata_by_tp_rank
        ]
        if empty_pcp_ranks:
            raise ValueError(
                f"Mooncake producer scheduler returned no TP metadata for PP/PCP ranks {sorted(empty_pcp_ranks)}"
            )
        expected_pcp_ranks = set(range(metadata.pcp_size))
        invalid_pcp_layouts = {
            pp_rank: sorted(pp_metadata.metadata_by_pcp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            if set(pp_metadata.metadata_by_pcp_rank) != expected_pcp_ranks
        }
        if invalid_pcp_layouts:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete PCP ranks: "
                f"expected {sorted(expected_pcp_ranks)}, got {invalid_pcp_layouts}"
            )
        expected_tp_ranks = set(range(metadata.tp_size))
        invalid_tp_ranks = {
            tp_rank
            for pp_metadata in metadata.metadata_by_pp_rank.values()
            for pcp_metadata in pp_metadata.metadata_by_pcp_rank.values()
            for tp_rank in pcp_metadata.metadata_by_tp_rank
            if tp_rank < 0 or tp_rank >= metadata.tp_size
        }
        if invalid_tp_ranks:
            raise ValueError(f"Mooncake producer scheduler returned invalid TP ranks {sorted(invalid_tp_ranks)}")
        incomplete_tp_layouts = {
            (pp_rank, pcp_rank): sorted(pcp_metadata.metadata_by_tp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            for pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items()
            if set(pcp_metadata.metadata_by_tp_rank) != expected_tp_ranks
        }
        if incomplete_tp_layouts:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete TP ranks: "
                f"expected {sorted(expected_tp_ranks)}, got {incomplete_tp_layouts}"
            )

    def _get_remote_metadata(
        self,
        remote_engine_id: str,
        remote_host: str,
        remote_port: int,
    ) -> MooncakeTransferMetadataGroups:
        # Refresh all three LRUs together; re-fetch an incomplete layout.
        with self.remote_metadata_lock:
            cached_metadata = self.remote_metadata.get(remote_engine_id)
            cached_layer_pairs = (
                self.remote_layer_index_pairs.get(remote_engine_id)
                if cached_metadata is not None and self.remote_tp_rank_groups.get(remote_engine_id) is not None
                else None
            )
        if cached_metadata is not None and cached_layer_pairs is not None:
            if getattr(self, "partial_kv_handoff", None) is not None:
                self._validate_matched_local_layers(
                    cached_layer_pairs,
                    allow_missing_rebuild_layers=self._allow_missing_rebuild_layers,
                )
            return cached_metadata

        path = make_zmq_path("tcp", remote_host, remote_port)
        with zmq_ctx(zmq.REQ, path) as sock:  # type: ignore[attr-defined]
            sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
            sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
            ensure_zmq_send(
                sock,
                self.encoder.encode((b"get_meta_msg",)),
                path,
            )
            metadata_bytes = ensure_zmq_recv(sock, path)

        if not metadata_bytes:
            raise RuntimeError(
                f"Mooncake producer scheduler returned no transfer metadata for engine {remote_engine_id!r} from {path}"
            )

        transfer_metadata = self.decoder.decode(metadata_bytes)
        self._validate_remote_metadata(transfer_metadata, remote_engine_id)
        remote_tp_rank_groups, remote_layer_index_pairs = self._build_remote_transfer_layout(transfer_metadata)
        with self.remote_metadata_lock:
            self.remote_tp_rank_groups[remote_engine_id] = remote_tp_rank_groups
            self.remote_layer_index_pairs[remote_engine_id] = remote_layer_index_pairs
            self.remote_metadata[remote_engine_id] = transfer_metadata
        logger.debug(
            "Mooncake remote transfer layout for engine %s: TP candidates=%s, layer index pairs=%s",
            remote_engine_id,
            remote_tp_rank_groups,
            remote_layer_index_pairs,
        )
        return transfer_metadata


_ReceivingThreadT = TypeVar("_ReceivingThreadT", bound=MooncakePullRecvingThread)


class MooncakePullConnectorWorker(MooncakeBaseConnectorWorker):
    """Worker-side framework for Mooncake pull transfers."""

    supports_kv_both: bool = True
    receiving_thread_cls: type[MooncakePullRecvingThread] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._recving_thread: MooncakePullRecvingThread | None = None

    def _build_recving_thread(
        self, thread_cls: type[_ReceivingThreadT], ready_event: threading.Event, **kwargs: Any
    ) -> _ReceivingThreadT:
        metadata = self.xfer_handshake_metadata
        if not isinstance(metadata, MooncakeTransferMetadata):
            raise RuntimeError("Mooncake KV caches were registered without transfer metadata")
        if self.partial_kv_handoff is not None:
            kwargs.setdefault("partial_kv_handoff", self.partial_kv_handoff)
        return thread_cls(
            engine=self.engine,
            vllm_config=self.vllm_config,
            kv_cache_config=self.kv_cache_config,
            kv_cache_specs=self.kv_cache_specs,
            layer_name_to_group_index=self.layer_name_to_group_index,
            layer_name_to_spec_index=self.layer_name_to_spec_index,
            local_metadata=metadata,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            dp_rank=self.dp_rank,
            dp_size=self.dp_size,
            pcp_rank=self.pcp_rank,
            pcp_size=self.pcp_size,
            dcp_rank=self.dcp_rank,
            dcp_size=self.dcp_size,
            device=torch.npu.current_device(),
            ready_event=ready_event,
            **kwargs,
        )

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        thread_cls = self.receiving_thread_cls or MooncakePullRecvingThread
        return self._build_recving_thread(thread_cls, ready_event)

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
    ) -> None:
        """Register caches and start the D-side pull execution thread."""
        super().register_kv_caches(kv_caches)
        if self.kv_transfer_config.is_kv_consumer:
            ready_event = threading.Event()
            self._recving_thread = self._create_recving_thread(ready_event)
            self._recving_thread.start()
            if not ready_event.wait(timeout=10):
                raise RuntimeError("Timed out starting Mooncake pull receiving thread")
            if not self._recving_thread.is_alive():
                raise RuntimeError("Mooncake pull receiving thread failed to start")

    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        """Start the pull operations described by scheduler metadata."""
        if not metadata.requests:
            return
        if self.kv_transfer_config.is_kv_consumer:
            assert self._recving_thread is not None
            request_groups: dict[str, dict[str, ReqMeta]] = {}
            for request_id, request_metadata in metadata.requests.items():
                if request_metadata.do_virtual:
                    logger.debug("Mooncake virtual receive completed without transfer: %s", request_id)
                    self._recving_thread.add_not_transfer_request(request_id)
                    continue
                requests = request_groups.setdefault(request_metadata.remote_engine_id, {})
                requests[request_id] = request_metadata

            for remote_engine_id, requests in request_groups.items():
                self._recving_thread.add_requests(remote_engine_id, requests)

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Return completed receives, including their failure status."""
        return (
            self._recving_thread.get_and_clear_finished_requests()
            if self._recving_thread is not None
            else KVConnectorTransferResults()
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return local block IDs whose pull operations failed."""
        if self._recving_thread is None:
            return set()
        return self._recving_thread.get_and_clear_invalid_block_ids()


__all__ = [
    "MooncakePullConnectorWorker",
    "MooncakePullRecvingThread",
]


class _MemFabricPullWorker(_MemFabricTransport, MooncakePullConnectorWorker):
    supports_kv_both: bool = False
