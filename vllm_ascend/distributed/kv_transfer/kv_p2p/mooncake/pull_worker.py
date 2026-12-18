# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Worker-side implementation entry point for Mooncake pull transfers."""

import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property
from itertools import groupby
from typing import Any, NamedTuple, TypeVar

import msgspec
import numpy as np
import numpy.typing as npt
import torch
import zmq
from cachetools import LRUCache
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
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
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    is_circular_kv_cache_spec,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
    MooncakeTransferAddressMixin,
    resolve_kv_cache_layout,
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
    ensure_zmq_recv,
    ensure_zmq_send,
    get_spec_dcp_rank,
    get_spec_dcp_size,
    string_to_int64_hash,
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


class PullBlockMapping(NamedTuple):
    """Layers sharing a block mapping must use the same tables and sequence layout."""

    spec_index: int
    local_group: int
    remote_group: int
    local_dcp: int
    remote_dcp: int
    local_block_size: int
    remote_block_size: int
    local_scale: int
    remote_scale: int
    remote_interleave: int
    remote_indexer_replication: int


class _RankLayout(NamedTuple):
    """Head and sequence partition shared by layers, independent of page geometry."""

    local_dcp: int
    remote_dcp: int
    total_heads: int | None  # None for Mamba
    tp_replicated: bool = False


@dataclass(frozen=True)
class RemoteRankGroup:
    """One required head piece. Each replica lists workers in DCP shard order."""

    replicas: tuple[tuple[int, ...], ...]

    @classmethod
    def from_workers(cls, workers: list[int], dcp_size: int, offset: int = 0) -> "RemoteRankGroup":
        if dcp_size < 1 or not workers or len(workers) % dcp_size:
            raise ValueError(f"Incomplete Mooncake DCP replica: ranks={workers}, remote_dcp={dcp_size}")
        replicas = tuple(tuple(workers[i : i + dcp_size]) for i in range(0, len(workers), dcp_size))
        # Stagger local replicas without changing the order of sequence shards.
        start = offset % len(replicas)
        return cls(replicas[start:] + replicas[:start])

    def select(self, index: int) -> tuple[int, ...]:
        return self.replicas[index % len(self.replicas)]


PullEntries = list[tuple[str, list[int], list[int]]]
_AddressPlan = list[tuple[bool, npt.NDArray[np.uint64]]]


@dataclass(eq=False)
class PullLayerGroup:
    """Layers sharing a block mapping within one producer PP snapshot."""

    spec_index: int
    layer_pairs: list[tuple[int, int]]
    remote_pp_rank: int = 0
    rank_groups: tuple[RemoteRankGroup, ...] = ()
    # Plans are independent of requests. Each peer owns one fixed layout.
    address_plans: dict[tuple[int, int], _AddressPlan] = field(default_factory=dict, repr=False)


@dataclass
class MooncakePullMetadata:
    """One handshake snapshot. Each mapping fans out to PP stages and owners."""

    remote: MooncakeTransferMetadataGroups
    transfer_groups: dict[PullBlockMapping, list[PullLayerGroup]]
    has_replicas: bool

    @property
    def engine_id(self) -> str:
        return self.remote.engine_id


class _TransferBlock(NamedTuple):
    local_base: int
    remote_base: int
    local_stride: int
    remote_stride: int
    size: int

    def fills_block(self) -> bool:
        return self.local_stride == self.remote_stride == self.size


def _merge_contiguous_layers(rows: list[_TransferBlock]) -> list[_TransferBlock]:
    """Fuse consecutive subpages only if they are adjacent on both endpoints.

    With at least two blocks, adjacent views fitting inside a shared stride
    have overlapping storage spans. Never join separate contiguous allocations.
    """
    merged: list[_TransferBlock] = []
    for row in rows:
        if merged:
            prev = merged[-1]
            if (
                prev.local_stride == row.local_stride
                and prev.remote_stride == row.remote_stride
                and prev.size + row.size <= min(row.local_stride, row.remote_stride)
                and prev.local_base + prev.size == row.local_base
                and prev.remote_base + prev.size == row.remote_base
            ):
                merged[-1] = prev._replace(size=prev.size + row.size)
                continue
        merged.append(row)
    return merged


class MooncakePullRecvingThread(threading.Thread, MooncakeTransferAddressMixin):
    """D-side execution thread for Mooncake pull requests.

    The queue/result lifecycle is intentionally implemented separately from
    the transfer algorithm. Metadata lookup, block mapping, and Mooncake READ
    submission belong in the selected queue-processing strategy.
    """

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
        self.remote_metadata_lock = threading.Lock()
        self.remote_metadata: LRUCache[str, MooncakePullMetadata] = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
        self.request_queue: queue.Queue[tuple[str, dict[str, ReqMeta]]] = queue.Queue()
        self.finished_requests: queue.SimpleQueue[tuple[str, bool]] = queue.SimpleQueue()
        self.invalid_block_ids: set[int] = set()
        self.invalid_block_ids_lock = threading.Lock()
        assert self.local_metadata is not None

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

    def _process_next_request(self) -> None:
        """Process one queue item with independent request completion."""
        remote_engine_id, requests = self.request_queue.get()
        try:
            try:
                endpoints = {(request.remote_host, request.remote_port) for request in requests.values()}
                remote_host, remote_port = self._get_remote_endpoint(endpoints)
                remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
            except Exception:
                # No READs have been submitted, so all requests can finish immediately.
                logger.exception("Mooncake request metadata lookup failed for remote engine %s", remote_engine_id)
                for request_id, request in requests.items():
                    self._finish_request(request_id, request, True)
                return

            for request_id, request in requests.items():
                try:
                    futures, error = self._submit_transfer_group(remote_metadata, {request_id: request})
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
                remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
                future_to_task, submission_error = self._submit_transfer_group(remote_metadata, requests)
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

    def _build_remote_transfer_layout(self, remote_metadata: MooncakeTransferMetadataGroups) -> MooncakePullMetadata:
        """Match registered layers once, sharing block tables across PP stages and KVPP owners."""
        if remote_metadata.use_kv_pp and (
            remote_metadata.dcp_size != 1
            or any(size > 1 for pp in remote_metadata.metadata_by_pp_rank.values() for size in pp.layer_dcp_sizes)
        ):
            raise ValueError("Mooncake producer cannot enable KV parallel and DCP together")
        transfer_groups: dict[PullBlockMapping, list[PullLayerGroup]] = {}
        candidates_by_layout: dict[_RankLayout, list[list[int]]] = {}
        rank_groups: dict[tuple[_RankLayout, frozenset[int] | None], tuple[RemoteRankGroup, ...]] = {}
        mla_specs: dict[int, int] = {}
        local_indices = {name: i for i, name in enumerate(self.layer_names)}
        missing = set(local_indices)
        has_replicas = False
        for pp_rank, pp in sorted(remote_metadata.metadata_by_pp_rank.items()):
            # PP-local layer indices and addresses cannot be shared across stages.
            layer_groups: dict[tuple[PullBlockMapping, tuple[RemoteRankGroup, ...]], PullLayerGroup] = {}
            owners: dict[int, set[int]] = {}
            if remote_metadata.use_kv_pp:
                for pcp_rank, pcp in pp.metadata_by_pcp_rank.items():
                    for tp_rank, tp in pcp.metadata_by_tp_rank.items():
                        worker = tp_rank * remote_metadata.pcp_size + pcp_rank
                        for index in tp.layer_indices:
                            owners.setdefault(index, set()).add(worker)

            for remote, name in enumerate(pp.layer_names):
                local = local_indices.get(name)
                if local is None:
                    continue
                missing.discard(name)
                spec_index = self.spec_indices[local]
                spec = self.kv_cache_specs[spec_index]
                # Tensor widths and block scales do not affect head placement.
                layout = self._get_rank_layout(
                    local, remote, spec, pp, remote_metadata.pcp_size, remote_metadata.tp_size
                )
                owned = frozenset(owners.get(remote, set())) if remote_metadata.use_kv_pp else None
                ranks = rank_groups.get((layout, owned))
                if ranks is None:
                    candidates = candidates_by_layout.get(layout)
                    if candidates is None:
                        candidates = self._get_remote_tp_rank_groups(
                            layout, remote_metadata.pcp_size, remote_metadata.tp_size
                        )
                        candidates_by_layout[layout] = candidates
                    if owned is not None:
                        # KVPP has DCP=1. Filter before rotating so even sparse owner sets are balanced.
                        candidates = [[worker for worker in piece if worker in owned] for piece in candidates]
                        if not all(candidates):
                            raise ValueError(
                                "Mooncake KV parallel metadata has no producer PCP/TP worker owning "
                                f"layer {name!r} for every required TP group on PP rank {pp_rank}"
                            )
                    offset = self._local_replica_index(layout)
                    ranks = tuple(
                        RemoteRankGroup.from_workers(piece, layout.remote_dcp, offset) for piece in candidates
                    )
                    rank_groups[layout, owned] = ranks
                    has_replicas |= any(len(group.replicas) > 1 for group in ranks)

                group_index = self.group_indices[local]
                # Long KV and index tensors may differ in width but share one page table.
                if (
                    type(spec) is AscendMLAAttentionSpec
                    and not self.kv_cache_config.kv_cache_groups[group_index].host_resident
                ):
                    spec_index = mla_specs.setdefault(group_index, spec_index)
                key = PullBlockMapping(
                    spec_index,
                    group_index,
                    pp.group_indices[remote],
                    layout.local_dcp,
                    layout.remote_dcp,
                    self.layer_block_sizes[local],
                    pp.layer_block_sizes[remote],
                    self.block_size_scales[local][0],
                    pp.block_size_scales[remote][0],
                    pp.cp_kv_cache_interleave_size,
                    pp.indexer_replication_sizes[remote],
                )
                layer_group = layer_groups.get((key, ranks))
                if layer_group is None:
                    self._validate_block_mapping(key, remote_metadata)
                    layer_group = PullLayerGroup(spec_index, [], pp_rank, ranks)
                    layer_groups[key, ranks] = layer_group
                    transfer_groups.setdefault(key, []).append(layer_group)
                layer_group.layer_pairs.append((local, remote))

        if missing:
            raise ValueError(f"Mooncake producer metadata is missing layers required by this worker: {sorted(missing)}")
        return MooncakePullMetadata(remote_metadata, transfer_groups, has_replicas)

    def _validate_block_mapping(self, key: PullBlockMapping, metadata: MooncakeTransferMetadataGroups) -> None:
        if key.remote_scale <= 0 or key.local_scale <= 0:
            raise ValueError(f"Mooncake block size scales must be positive: {key.local_scale}, {key.remote_scale}")
        if not isinstance(self.kv_cache_specs[key.spec_index], MambaSpec):
            local_size = key.local_block_size // key.local_scale
            remote_size = key.remote_block_size // key.remote_scale
            assert local_size == remote_size, (
                "MooncakeConnector does not support different local and remote kernel block size "
                f"{local_size} | {remote_size}."
            )

    def _get_rank_layout(
        self,
        local: int,
        remote: int,
        spec: KVCacheSpec,
        pp: MooncakePPTransferMetadata,
        remote_pcp_size: int,
        remote_tp_size: int,
    ) -> _RankLayout:
        if isinstance(spec, MambaSpec):
            return _RankLayout(1, 1, None, getattr(spec, "tp_replicated", False))
        local_dcp, remote_dcp = self._get_attention_dcp_sizes(spec, remote, pp)
        if is_circular_kv_cache_spec(spec) or isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
            return _RankLayout(local_dcp, remote_dcp, 1)
        if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            raise NotImplementedError(f"Mooncake pull has no TP grouping rule for KV cache spec {type(spec).__name__}")

        local_heads = self.block_shapes[local][0][0]
        remote_heads = pp.block_shapes[remote][0][0]
        # A one-head cache alone cannot distinguish replicated GQA from one
        # distinct head per TP rank. Only use a hint compatible with both peers.
        hint = None
        if local_heads == remote_heads == 1:
            total = self._get_layer_kv_heads(local)
            local_width = self.tp_size // max(1, local_dcp // self.pcp_size)
            remote_width = remote_tp_size // max(1, remote_dcp // remote_pcp_size)
            if total and local_width % total == remote_width % total == 0:
                hint = total
        total_heads = self._infer_total_num_kv_heads(
            local_heads, remote_heads, self.pcp_size, remote_pcp_size, remote_tp_size, local_dcp, remote_dcp, hint
        )
        return _RankLayout(local_dcp, remote_dcp, total_heads)

    def _get_layer_kv_heads(self, local: int) -> int | None:
        """Only use a global count for a uniform model without draft layers."""
        compilation = getattr(self.vllm_config, "compilation_config", None)
        layer = getattr(compilation, "static_forward_context", {}).get(self.layer_names[local])
        count = getattr(layer, "total_num_kv_heads", None)
        if (
            count is None
            and len(self.kv_cache_specs) == 1
            and not getattr(self.vllm_config, "speculative_config", None)
        ):
            model = getattr(self.vllm_config, "model_config", None)
            config = getattr(model, "hf_text_config", None)
            if not getattr(model, "is_hybrid", False) and not getattr(config, "layer_types", None):
                count = self.num_key_value_heads
        return count if type(count) is int and count > 0 else None

    def _local_replica_index(self, layout: _RankLayout) -> int:
        if layout.total_heads is None:
            return self.tp_rank * self.pcp_size + self.pcp_rank if layout.tp_replicated else 0
        dcp_tp = max(1, layout.local_dcp // self.pcp_size)
        copies = max(1, self.tp_size // dcp_tp // layout.total_heads)
        index = self.tp_rank // dcp_tp % copies
        return index if layout.local_dcp > 1 else index * self.pcp_size + self.pcp_rank

    def _get_remote_tp_rank_groups(
        self, layout: _RankLayout, remote_pcp_size: int, remote_tp_size: int
    ) -> list[list[int]]:
        if layout.tp_replicated:
            return [list(range(remote_pcp_size * remote_tp_size))]
        if layout.total_heads is None:
            return self._get_mamba_remote_tp_rank_groups(remote_pcp_size, remote_tp_size)
        return self._get_attention_remote_tp_rank_groups(
            remote_tp_size=remote_tp_size,
            remote_pcp_size=remote_pcp_size,
            local_dcp_size=layout.local_dcp,
            remote_dcp_size=layout.remote_dcp,
            total_num_kv_heads=layout.total_heads,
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
        layout: MooncakePullMetadata,
        requests: dict[str, ReqMeta],
    ) -> tuple[dict[Future[None], tuple[int, int, int, set[str]]], Exception | None]:
        """Keep submitted futures if a later submission fails."""
        future_to_task: dict[Future[None], tuple[int, int, int, set[str]]] = {}
        try:
            buckets, requests_by_rank = self._build_transfer_block_buckets(layout, requests)
            for rank, bucket in buckets.items():
                request_ids = requests_by_rank[rank]
                future = self._submit_pull_bucket(layout, rank, bucket, request_ids, requests)
                future_to_task[future] = (*rank, request_ids)
        except Exception as exc:
            return future_to_task, exc
        return future_to_task, None

    def _submit_pull_bucket(
        self,
        layout: MooncakePullMetadata,
        rank: tuple[int, int, int],
        bucket: dict[PullLayerGroup, PullEntries],
        request_ids: set[str],
        requests: dict[str, ReqMeta],
    ) -> Future[None]:
        remote = layout.remote
        return self.executor.submit(
            self._execute_pull_bucket,
            *rank,
            remote.pcp_size,
            remote.tp_size,
            request_ids,
            remote.metadata_by_pp_rank[rank[0]],
            bucket,
            metadata_snapshot=layout,
        )

    @cached_property
    def _block_major(self) -> bool:
        layout = resolve_kv_cache_layout(self.kv_cache_config, self.vllm_config)
        return self.local_metadata.num_blocks > 1 and layout in ("BLHNC", "BLNHC")

    def _build_transfer_block_buckets(
        self, layout: MooncakePullMetadata, requests: dict[str, ReqMeta]
    ) -> tuple[
        dict[tuple[int, int, int], dict[PullLayerGroup, PullEntries]],
        dict[tuple[int, int, int], set[str]],
    ]:
        """Map logical sequence shards to a stable producer replica per request."""
        buckets: dict[tuple[int, int, int], dict[PullLayerGroup, PullEntries]] = {}
        requests_by_rank: dict[tuple[int, int, int], set[str]] = {}
        for request_id, request in requests.items():
            selection_index = string_to_int64_hash(request_id) if layout.has_replicas else 0
            for key, groups in layout.transfer_groups.items():
                blocks = self._compute_group_block_ids(
                    request_id,
                    key.remote_dcp,
                    key.local_block_size,
                    key.remote_block_size,
                    request.local_block_ids[key.local_group],
                    request.local_full_block_ids[key.local_group],
                    request.remote_block_ids[key.remote_group],
                    request.local_num_prompt_tokens,
                    request.remote_num_prompt_tokens,
                    request.num_computed_tokens,
                    key.local_scale,
                    key.remote_scale,
                    self.kv_cache_specs[key.spec_index],
                    key.remote_interleave,
                    key.local_dcp,
                    key.remote_indexer_replication,
                    include_last_prompt_token=self.kv_cache_config.kv_cache_groups[key.local_group].host_resident,
                )
                for group in groups:
                    for piece in group.rank_groups:
                        replica = piece.replicas[0] if len(piece.replicas) == 1 else piece.select(selection_index)
                        for shard, local_ids, remote_ids in blocks:
                            tp, pcp = divmod(replica[shard], layout.remote.pcp_size)
                            rank = (group.remote_pp_rank, pcp, tp)
                            requests_by_rank.setdefault(rank, set()).add(request_id)
                            bucket = buckets.setdefault(rank, {})
                            bucket.setdefault(group, []).append((request_id, local_ids, remote_ids))
        return buckets, requests_by_rank

    @staticmethod
    def _expand_block_ids(block_ids: list[int], scale: int) -> list[int]:
        """Expand logical block IDs into contiguous kernel block IDs."""
        if scale == 1:
            return block_ids
        return [block_id * scale + offset for block_id in block_ids for offset in range(scale)]

    def _compute_group_block_ids(
        self,
        request_id: str,
        remote_dcp_size: int,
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
        remote_interleave_size: int,
        local_dcp_size: int | None = None,
        remote_indexer_replication_size: int = 1,
        *,
        include_last_prompt_token: bool = False,
    ) -> list[tuple[int, list[int], list[int]]]:
        """Compute kernel block pairs by logical remote DCP shard, independent of physical owners."""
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
            remote_start_idx = max(0, cdiv(remote_num_prompt_tokens, remote_block_size) - len(remote_group_block_ids))
            if local_block_size == remote_block_size:
                start_idx = max(local_unhashed_start_idx, remote_start_idx)
                local_kernel_block_ids = self._expand_block_ids(
                    local_group_block_ids[start_idx - local_unhashed_start_idx :], local_block_size_scale
                )
                remote_kernel_block_ids = self._expand_block_ids(
                    remote_group_block_ids[start_idx - remote_start_idx :], remote_block_size_scale
                )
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
                    num_computed_tokens,
                    remote_num_prompt_tokens,
                )
                local_kernel_block_ids, remote_kernel_block_ids = local_ids.tolist(), remote_ids.tolist()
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
                end_token = min(
                    local_num_prompt_tokens if include_last_prompt_token else local_num_prompt_tokens - 1,
                    remote_num_prompt_tokens,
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
                        local_ids, remote_ids = block_ids_by_remote_dcp_rank.setdefault(remote_dcp_rank, ([], []))
                        local_ids.append(
                            local_full_group_block_ids[local_page] * local_block_size_scale
                            + local_offset // kernel_block_size
                        )
                        remote_ids.append(
                            remote_group_block_ids[remote_page] * remote_block_size_scale
                            + remote_offset // kernel_block_size
                        )

                return [(shard, local, remote) for shard, (local, remote) in block_ids_by_remote_dcp_rank.items()]
            local_kernel_block_ids = self._expand_block_ids(local_group_block_ids, local_block_size_scale)
            remote_kernel_block_ids = self._expand_block_ids(remote_group_block_ids, remote_block_size_scale)
            kernel_block_size = local_block_size // local_block_size_scale
            remote_start_block_idx = num_computed_tokens // kernel_block_size
            if remote_start_block_idx:
                remote_kernel_block_ids = remote_kernel_block_ids[remote_start_block_idx:]
        elif isinstance(spec, MambaSpec):
            local_kernel_block_ids = [local_group_block_ids[-spec.num_speculative_blocks - 1]]
            remote_kernel_block_ids = [remote_group_block_ids[-1]]
        else:
            raise NotImplementedError(f"Mooncake block ID expansion does not support {type(spec).__name__}")

        num_kernel_blocks = min(len(local_kernel_block_ids), len(remote_kernel_block_ids))
        if len(local_kernel_block_ids) > num_kernel_blocks:
            local_kernel_block_ids = local_kernel_block_ids[:num_kernel_blocks]
        if len(remote_kernel_block_ids) > num_kernel_blocks:
            remote_kernel_block_ids = remote_kernel_block_ids[:num_kernel_blocks]
        return [(0, local_kernel_block_ids, remote_kernel_block_ids)]

    @staticmethod
    def _prepare_block_transfer_ranges(
        local_block_ids: list[int], remote_block_ids: list[int], coalesce: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return local/remote start block IDs and block counts for each transfer range."""
        local_ids = np.asarray(local_block_ids, dtype=np.uint64)
        remote_ids = np.asarray(remote_block_ids, dtype=np.uint64)
        if not coalesce or local_ids.size <= 1:
            return local_ids, remote_ids, np.ones(local_ids.size, dtype=np.uint64)
        breaks = np.flatnonzero((np.diff(local_ids) != 1) | (np.diff(remote_ids) != 1)) + 1
        if not breaks.size:
            return local_ids[:1], remote_ids[:1], np.array([local_ids.size], dtype=np.uint64)
        if breaks.size == local_ids.size - 1:
            return local_ids, remote_ids, np.ones(local_ids.size, dtype=np.uint64)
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
    ) -> None:
        """Single-component reads used by HiSparse host pages."""
        local_starts, remote_starts, block_counts = block_transfer_ranges
        if transfer_len <= 0 or not local_starts.size:
            return
        src_list.append(local_starts * np.uint64(local_block_stride) + np.uint64(local_base_addr + local_inner_offset))
        dst_list.append(
            remote_starts * np.uint64(remote_block_stride) + np.uint64(remote_base_addr + remote_inner_offset)
        )
        length_list.append(block_counts * np.uint64(transfer_len))

    def _append_spec_transfer_addresses(
        self,
        group: PullLayerGroup,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        entries: PullEntries,
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
    ) -> Callable[[], None] | None:
        """Apply one endpoint's layer addresses to this group's request ranges."""
        spec_index = group.spec_index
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
                dict.fromkeys(group.layer_pairs, entries),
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

        for request_id, local_ids, remote_ids in entries:
            if len(local_ids) != len(remote_ids):
                raise ValueError(
                    f"Mooncake block ID count mismatch for request {request_id!r}, "
                    f"layer {self.layer_names[group.layer_pairs[0][0]]!r}: "
                    f"local={len(local_ids)}, remote={len(remote_ids)}"
                )
        if not entries or (len(entries) == 1 and not entries[0][1]):
            return None

        rank = (remote_pcp_rank, remote_tp_rank)
        plan = group.address_plans.get(rank)
        if plan is None:
            # Concurrent first reads can compute the same immutable plan.
            plan = self._build_address_plan(
                spec_index,
                remote_pcp_rank,
                remote_tp_rank,
                remote_pcp_size,
                remote_tp_size,
                group.layer_pairs,
                remote_metadata,
            )
            plan = group.address_plans.setdefault(rank, plan)

        ranges: dict[bool, tuple[np.ndarray, ...]] = {}
        for coalesce, columns in plan:
            local_base, remote_base, local_stride, remote_stride, size = columns
            if len(entries) == 1:
                _, local_ids, remote_ids = entries[0]
                # A window often occupies one page or straddles two pages.
                # Check the only possible boundary directly in that case.
                count = len(local_ids)
                if count == 1 or (
                    count == 2 and coalesce and local_ids[1] == local_ids[0] + 1 and remote_ids[1] == remote_ids[0] + 1
                ):
                    src_list.append((local_base + local_stride * local_ids[0]).ravel())
                    dst_list.append((remote_base + remote_stride * remote_ids[0]).ravel())
                    length_list.append(size.ravel() if count == 1 else (size * count).ravel())
                    continue
                if not coalesce or count == 2:
                    src_list.append((local_base + local_stride * np.asarray(local_ids, dtype=np.uint64)).ravel())
                    dst_list.append((remote_base + remote_stride * np.asarray(remote_ids, dtype=np.uint64)).ravel())
                    length_list.append(size.repeat(count))
                    continue

            if coalesce not in ranges:
                # Contiguous blocks from different requests must stay separate.
                parts = [self._prepare_block_transfer_ranges(local, remote, coalesce) for _, local, remote in entries]
                ranges[coalesce] = parts[0] if len(parts) == 1 else tuple(np.concatenate(col) for col in zip(*parts))
            local, remote, counts = ranges[coalesce]
            if not local.size:
                continue
            # [component, range] in C order preserves the original READ order.
            src = local_stride * local
            src += local_base
            dst = remote_stride * remote
            dst += remote_base
            src_list.append(src.ravel())
            dst_list.append(dst.ravel())
            length_list.append((size * counts).ravel())
        return None

    def _get_transfer_head_slice(
        self,
        spec_index: int,
        layer_pair: tuple[int, int],
        remote_metadata: MooncakePPTransferMetadata,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_tp_rank: int,
    ) -> tuple[int, int, int, int, int]:
        """Resolve each endpoint's head count and the intersecting TP slice."""
        spec = self.kv_cache_specs[spec_index]
        first_local_layer_index, first_remote_layer_index = layer_pair
        local_num_heads = self.block_shapes[first_local_layer_index][0][0]
        remote_num_heads = remote_metadata.block_shapes[first_remote_layer_index][0][0]
        layout = self._get_rank_layout(
            first_local_layer_index, first_remote_layer_index, spec, remote_metadata, remote_pcp_size, remote_tp_size
        )
        local_attention_dcp_size, remote_attention_dcp_size = layout.local_dcp, layout.remote_dcp
        total_num_kv_heads = layout.total_heads
        assert total_num_kv_heads is not None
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
        return local_num_heads, remote_num_heads, local_head_offset, remote_head_offset, num_transfer_heads

    def _build_address_plan(
        self,
        spec_index: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        layer_pairs: list[tuple[int, int]],
        remote_metadata: MooncakePPTransferMetadata,
    ) -> _AddressPlan:
        """Validate fixed geometry once per peer snapshot, outside the block loop."""
        spec = self.kv_cache_specs[spec_index]
        remote_tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        transfer_whole_block = is_circular_kv_cache_spec(spec) or isinstance(
            spec,
            (MLAAttentionSpec, SlidingWindowMLASpec, AscendSFAIndexerCacheSpec),
        )
        if not transfer_whole_block:
            if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
                raise NotImplementedError(
                    f"Mooncake transfer address calculation does not support {type(spec).__name__}"
                )

            local_num_heads, remote_num_heads, local_head_offset, remote_head_offset, num_transfer_heads = (
                self._get_transfer_head_slice(
                    spec_index, layer_pairs[0], remote_metadata, remote_pcp_size, remote_tp_size, remote_tp_rank
                )
            )

        rows: list[_TransferBlock] = []
        for local_layer_index, remote_layer_index in layer_pairs:
            local_base_addrs = self.kv_caches_base_addr[local_layer_index]
            remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
            if len(local_base_addrs) != len(remote_base_addrs):
                raise ValueError(
                    f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                    f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                )
            if not transfer_whole_block:
                if self.block_shapes[local_layer_index][0][0] != local_num_heads:
                    raise ValueError(f"Mooncake local head count differs within spec {spec_index}")
                if remote_metadata.block_shapes[remote_layer_index][0][0] != remote_num_heads:
                    raise ValueError(f"Mooncake remote head count differs within local spec {spec_index}")

            for cache_index, (local_base_addr, remote_base_addr) in enumerate(zip(local_base_addrs, remote_base_addrs)):
                local_block_stride = self.block_strides[local_layer_index][cache_index]
                remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                local_block_len = self.block_lens[local_layer_index][cache_index]
                remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                if transfer_whole_block:
                    if is_circular_kv_cache_spec(spec):
                        local_shape = self.block_shapes[local_layer_index][cache_index]
                        remote_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                        if local_shape != remote_shape:
                            raise ValueError(
                                f"Mooncake circular cache layout mismatch for layer "
                                f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                                f"local={local_shape}, remote={remote_shape}"
                            )
                    if local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake whole-block length mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                            f"local={local_block_len}, remote={remote_block_len}"
                        )
                    transfer_len = local_block_len
                else:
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
                    local_base_addr += local_head_offset * local_head_len
                    remote_base_addr += remote_head_offset * remote_head_len
                if transfer_len > 0:
                    rows.append(
                        _TransferBlock(
                            local_base_addr, remote_base_addr, local_block_stride, remote_block_stride, transfer_len
                        )
                    )

        full_heads = transfer_whole_block or local_num_heads == remote_num_heads == num_transfer_heads
        if full_heads and self._block_major and remote_metadata.num_blocks > 1:
            rows = _merge_contiguous_layers(sorted(rows, key=lambda row: row.local_base))

        # A range can span blocks only if it fills the entire stride at both ends.
        return [
            (full_heads and coalesce, np.asarray(list(group), dtype=np.uint64).T.copy()[:, :, None])
            for coalesce, group in groupby(rows, key=_TransferBlock.fills_block)
        ]

    def _execute_pull_bucket(
        self,
        remote_pp_rank: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        request_ids: set[str],
        remote_metadata: MooncakePPTransferMetadata,
        transfer_entries_by_group: dict[PullLayerGroup, PullEntries],
        metadata_snapshot: MooncakePullMetadata | None = None,
    ) -> None:
        """Calculate addresses and execute one remote PP/PCP/TP transfer bucket."""
        post_read_actions: list[Callable[[], None]] = []
        src_chunks: list[npt.NDArray[np.uint64]] = []
        dst_chunks: list[npt.NDArray[np.uint64]] = []
        length_chunks: list[npt.NDArray[np.uint64]] = []
        for group, entries in transfer_entries_by_group.items():
            post_read_action = self._append_spec_transfer_addresses(
                group=group,
                remote_pcp_rank=remote_pcp_rank,
                remote_tp_rank=remote_tp_rank,
                remote_pcp_size=remote_pcp_size,
                remote_tp_size=remote_tp_size,
                entries=entries,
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
            sorted(request_ids),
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
    ) -> MooncakePullMetadata:
        with self.remote_metadata_lock:
            cached_metadata = self.remote_metadata.get(remote_engine_id)
            if cached_metadata is not None:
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
        layout = self._build_remote_transfer_layout(transfer_metadata)
        with self.remote_metadata_lock:
            self.remote_metadata[remote_engine_id] = layout
        return layout


_ReceivingThreadT = TypeVar("_ReceivingThreadT", bound=MooncakePullRecvingThread)


class MooncakePullConnectorWorker(MooncakeBaseConnectorWorker):
    """Worker-side framework for Mooncake pull transfers."""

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
    pass
