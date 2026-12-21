# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ascend runtime for vLLM's backend-neutral UMBP connector.

The UMBP scheduler owns prefix matching and request lifetime. This adapter
maps its logical block plans to the existing AscendStore shared-pool objects,
so PD pooling and ordinary prefix reuse use the same MemCache namespace and
transport implementation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, replace
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockLoadBatch,
    BlockStoreBatch,
    BlockTransferPlan,
    KVLayoutDescriptor,
    RankTopology,
    TransferJobState,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.base import (
    IUMBPRuntime,
    UMBPSchedulerHandle,
    UMBPWorkerHandle,
)
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import has_hisparse_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
    LookupKeyClient,
    LookupKeyServer,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import (
    KVPoolWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
    validate_shared_pool,
)


@dataclass(frozen=True, slots=True)
class HiSparseUMBRuntimeConfig:
    """Configuration kept inside the Ascend HiSparse integration boundary."""

    vllm_config: VllmConfig
    kv_cache_config: KVCacheConfig
    options: dict[str, Any]
    rank_count: int = 1
    dp_index: int = 0

    def resolve_for_rank_count(self, rank_count: int) -> HiSparseUMBRuntimeConfig:
        if rank_count <= 0:
            raise ValueError("rank_count must be positive")
        return replace(self, rank_count=rank_count)


def _config_from_runtime(config: HiSparseUMBRuntimeConfig) -> VllmConfig:
    return config.vllm_config


def _parse_umbp_key(key: str) -> tuple[int, str]:
    try:
        group_part, digest = key.rsplit(":", 1)
        group_id = int(group_part.rsplit(":g", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid UMBP key: {key!r}") from exc
    if not digest:
        raise ValueError(f"UMBP key has an empty block digest: {key!r}")
    return group_id, digest


class _AscendSchedulerHandle(UMBPSchedulerHandle):
    def __init__(self, vllm_config, *, mixed_pages=False):
        self.mixed_pages = mixed_pages
        self.prefix = vllm_config.kv_transfer_config.kv_connector_extra_config.get("cache_prefix", "")
        self.client = LookupKeyClient(vllm_config)

    def lookup(self, keys: Sequence[str]) -> Sequence[bool | None]:
        if self.mixed_pages:
            return self.client.lookup_umbp_keys([_mixed_page_key(self.prefix, key) for key in keys], registered=True)
        entries = [_parse_umbp_key(key) for key in keys]
        return self.client.lookup_umbp_keys(entries)

    def clear(self) -> bool:
        # A shared pool is named by cache_prefix. Removing it while another
        # engine is using the same prefix would invalidate its leases.
        return False

    def close(self) -> None:
        self.client.close()


class _AscendWorkerHandle(UMBPWorkerHandle):
    def __init__(self, config: HiSparseUMBRuntimeConfig, namespace: str):
        self.vllm_config = _config_from_runtime(config)
        extra = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        extra.setdefault("backend", "memcache")
        if extra.get("backend", "memcache").lower() != "memcache":
            raise ValueError("Ascend UMBP requires the MemCache backend")
        extra.setdefault("store_tp_size", self.vllm_config.parallel_config.tensor_parallel_size)
        extra.setdefault("cache_prefix", namespace)
        validate_shared_pool(self.vllm_config, config.kv_cache_config)
        self.namespace = namespace
        self.pool = KVPoolWorker(
            self.vllm_config,
            False,
            config.kv_cache_config,
        )
        self.shared_pool = None
        self.lookup_server: LookupKeyServer | None = None
        self._registered = False

    def register_buffers(self, kv_caches: dict[str, Any]) -> None:
        if self._registered:
            return
        self.pool.register_kv_caches(kv_caches)
        self.shared_pool = self.pool.shared_pool
        if self.shared_pool is None:
            raise RuntimeError(
                "Ascend UMBP requires the AscendStore shared pool. Set store_tp_size in kv_connector_extra_config."
            )
        self._validate_layout()
        if getattr(self.vllm_config.parallel_config, "rank", 0) == 0:
            self.lookup_server = LookupKeyServer(self.pool, self.vllm_config)
        self._registered = True

    def _validate_layout(self) -> None:
        assert self.shared_pool is not None
        for group_id, layout, _ in self.shared_pool.prefix_layouts():
            expected = self.shared_pool.worker.grouped_block_size[group_id]
            if layout.chunk_size != expected:
                raise ValueError(
                    "Ascend UMBP currently requires one Store chunk per logical "
                    f"block for group {group_id}, got chunk={layout.chunk_size} "
                    f"block={expected}"
                )

    def _layout(self, group_id: int):
        assert self.shared_pool is not None
        layout = self.shared_pool.layouts.get(group_id)
        if layout is None:
            raise ValueError(f"UMBP group {group_id} has no shared prefix layout")
        return layout

    @staticmethod
    def _digest(plan: BlockTransferPlan) -> str:
        if plan.block_hash is not None:
            return plan.block_hash.hex()
        _, digest = _parse_umbp_key(plan.key)
        return digest

    def _pool_objects(self, plans: Sequence[BlockTransferPlan]):
        objects = {}
        for plan in plans:
            if plan.group_id is None:
                raise ValueError("Ascend UMBP plans require a cache group")
            layout = self._layout(plan.group_id)
            block_id = plan.block_id
            for item in layout.objects(0, block_id, self._digest(plan)):
                objects.setdefault(item.key, item)
        return tuple(objects.values())

    def _run(
        self,
        plans: Sequence[BlockTransferPlan],
        *,
        writing: bool,
    ) -> TransferJobState:
        original = tuple(plans)
        job_plans = plans if isinstance(plans, (BlockLoadBatch, BlockStoreBatch)) else original
        job = TransferJobState(job_plans)
        job.start()
        if not original:
            job.complete()
            return job

        session = None
        try:
            assert self.shared_pool is not None
            objects = self._pool_objects(original)
            logger.debug(
                "Ascend UMBP %s start plans=%d objects=%d",
                "store" if writing else "load",
                len(original),
                len(objects),
            )
            session = self.shared_pool.io.begin(objects, writing=writing)
            self.shared_pool.io.copy(session)
            self.shared_pool.io.finish(session)
            job.complete([plan.key for plan in original])
            logger.debug(
                "Ascend UMBP %s complete plans=%d objects=%d",
                "store" if writing else "load",
                len(original),
                len(objects),
            )
        except Exception as exc:
            if session is not None:
                self.shared_pool.io.abort(session)
            job.fail([plan.key for plan in original], str(exc))
            logger.exception("Ascend UMBP %s failed", "store" if writing else "load")
        return job

    def load_blocks(self, plans: Sequence[BlockTransferPlan]) -> TransferJobState | None:
        return self._run(plans, writing=False)

    def store_blocks(self, plans: Sequence[BlockTransferPlan]) -> TransferJobState | None:
        return self._run(plans, writing=True)

    def load(self, plans: Sequence[BlockTransferPlan]) -> TransferJobState:
        return self._run(plans, writing=False)

    def store(self, plans: Sequence[BlockTransferPlan]) -> TransferJobState:
        return self._run(plans, writing=True)

    @staticmethod
    def wait(job: TransferJobState) -> TransferJobState:
        return job

    @staticmethod
    def poll(job: TransferJobState) -> TransferJobState | None:
        return (
            job
            if job.status
            in {
                TransferJobStatus.COMPLETED,
                TransferJobStatus.FAILED,
                TransferJobStatus.CANCELLED,
            }
            else None
        )

    @staticmethod
    def publish(job: TransferJobState) -> None:
        if job.status != TransferJobStatus.COMPLETED:
            raise RuntimeError("cannot publish an incomplete Ascend UMBP job")

    @staticmethod
    def cancel(job: TransferJobState) -> TransferJobState:
        if job.status not in {
            TransferJobStatus.COMPLETED,
            TransferJobStatus.FAILED,
        }:
            job.cancel("preempted")
        return job

    @staticmethod
    def take_evicted_keys() -> Sequence[str]:
        return ()

    def close(self) -> None:
        if self.lookup_server is not None:
            self.lookup_server.close()
            self.lookup_server = None
        self.pool.shutdown()


def _mixed_page_key(prefix: str, key: str) -> str:
    return f"hisparse-page-v1:{len(prefix)}:{prefix}:{key}"


class _HiSparsePageHandle(_AscendWorkerHandle):
    """Execute UMBP plans with the PD bulk worker's registered Host Source and NPU Indexer views."""

    def __init__(self, config: HiSparseUMBRuntimeConfig):
        self.vllm_config = copy(config.vllm_config)
        transfer = copy(self.vllm_config.kv_transfer_config)
        self.vllm_config.kv_transfer_config = transfer
        options = dict(config.options)
        parallel = self.vllm_config.parallel_config
        store_tp = options.pop("store_tp_size", parallel.tensor_parallel_size)
        if store_tp != parallel.tensor_parallel_size:
            raise ValueError("HiSparse whole-page UMBP requires Store TP equal to local TP")
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise ValueError("HiSparse whole-page UMBP requires PCP=DCP=1")
        if options.setdefault("backend", "memcache").lower() != "memcache":
            raise ValueError("HiSparse whole-page UMBP requires MemCache")
        if (
            options.get("lazy_offload")
            or options.get("enable_partial_hash_hits")
            or not options.get("discard_partial_chunks", True)
        ):
            raise ValueError("HiSparse UMBP requires eager stores of complete blocks from live requests")
        mirror = self.vllm_config.attention_config.hisparse_config
        if transfer.kv_role != "kv_consumer" and (mirror is None or not mirror.eager_host_mirror):
            raise ValueError("HiSparse UMBP writes require eager_host_mirror for committed Host Source rows")
        if self.vllm_config.speculative_config is not None:
            raise ValueError("HiSparse UMBP does not yet fence deferred speculative Host mirror writes")
        self.prefix = options.get("cache_prefix", "")
        transfer.kv_connector_extra_config = options
        self.pool = KVPoolWorker(self.vllm_config, False, config.kv_cache_config)
        self.lookup_server = None
        self._registered = False

    def register_buffers(self, kv_caches: dict[str, Any]) -> None:
        if self._registered:
            return
        self.pool.register_kv_caches(kv_caches)
        if self.pool.tp_rank == 0:
            self.lookup_server = LookupKeyServer(self.pool, self.vllm_config)
        self._registered = True

    def _run(self, plans, *, writing: bool) -> TransferJobState:
        job = TransferJobState(plans)
        job.start()
        try:
            layout = self.pool._transfer_layout
            assert layout is not None
            db = self.pool.token_database
            groups = self.pool.kv_cache_config.prefix_cacheable_group_ids
            batches = defaultdict(list)
            for plan in plans:
                gid = plan.group_id
                if gid not in groups:
                    raise ValueError(f"HiSparse UMBP group {gid} has no transferable prefix pages")
                host = gid in layout.host_memory_group_ids
                capacity = layout.host_num_blocks if host else self.pool.num_blocks
                if not 0 < plan.block_id < capacity:
                    raise ValueError(f"Invalid HiSparse block {plan.block_id} for group {gid}")
                size = db.get_block_size(gid)
                addresses, sizes, _ = db.prepare_value(0, size, [], gid, block_id=plan.block_id)
                if not sizes or any(length <= 0 for length in sizes):
                    raise ValueError(f"Empty HiSparse page for group {gid}")
                location = MemoryLocation.HOST if host else MemoryLocation.DEVICE
                batches[location].append((_mixed_page_key(self.prefix, plan.key), addresses, sizes))
            if batches and writing:
                # The indexer and host mirror may be produced on different NPU streams.
                torch.npu.synchronize()
            for location, batch in batches.items():
                keys, addresses, sizes = map(list, zip(*batch))
                if writing:
                    result = self.pool.m_store.put(keys, addresses, sizes, memory_location=location)
                    ok = isinstance(result, list) and len(result) == len(keys) and all(result)
                else:
                    result = self.pool.m_store.get(keys, addresses, sizes, memory_location=location)
                    ok = result is not None and len(result) == len(keys) and all(code == 0 for code in result)
                if not ok:
                    raise RuntimeError(f"MemCache failed to transfer {location} pages: {result}")
            job.complete([p.key for p in plans])
        except Exception as exc:
            job.fail([p.key for p in plans], str(exc))
            logger.exception("HiSparse UMBP whole-page transfer failed")
        return job


class AscendUMBRuntime(IUMBPRuntime):
    """UMBP runtime backed by the vLLM-Ascend PD shared pool."""

    shares_pool_across_ranks = True

    def __init__(self, config: HiSparseUMBRuntimeConfig):
        self.config = config

    @classmethod
    def from_config(cls, config: HiSparseUMBRuntimeConfig) -> AscendUMBRuntime:
        _config_from_runtime(config)
        return cls(config)

    def create_scheduler_handle(
        self,
        namespace: str,
        topology: RankTopology,
        layout: KVLayoutDescriptor,
    ) -> UMBPSchedulerHandle:
        del namespace, topology, layout
        return _AscendSchedulerHandle(
            _config_from_runtime(self.config), mixed_pages=has_hisparse_cache_layout(self.config.kv_cache_config)
        )

    def create_worker_handle(
        self,
        namespace: str,
        topology: RankTopology,
        layout: KVLayoutDescriptor,
    ) -> UMBPWorkerHandle:
        del topology, layout
        if has_hisparse_cache_layout(self.config.kv_cache_config):
            return _HiSparsePageHandle(self.config)
        return _AscendWorkerHandle(self.config, namespace)
