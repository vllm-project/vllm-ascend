# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend specs for vLLM's native KV-cache offloading."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from threading import Lock
from typing import Any, ClassVar
from uuid import uuid4

from typing_extensions import override
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm.v1.kv_offload import base as offload_base
from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingManager, OffloadingWorker
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu import spec as cpu_spec
from vllm.v1.kv_offload.cpu.engines.base import CopyEngine
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec as _CPUOffloadingSpec
from vllm.v1.kv_offload.tiering import spec as tiering_spec
from vllm.v1.kv_offload.tiering.base import SecondaryTierManager
from vllm.v1.kv_offload.tiering.spec import (
    TieringOffloadingSpec as _TieringOffloadingSpec,
)

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import (
    NPUOffloadingWorker,
)
from vllm_ascend.utils import vllm_version_is


def _parse_pin_shared_mmap(extra_config: Mapping[str, Any] | None) -> bool:
    if not extra_config:
        return False
    pin_shared_mmap = extra_config.get("pin_shared_mmap", False)
    if isinstance(pin_shared_mmap, str):
        return pin_shared_mmap.lower() not in ("0", "false", "no")
    return bool(pin_shared_mmap)


def _reject_canonical_layout(spec_name: str, config: OffloadingConfig) -> None:
    if config.canonical_layout:
        raise ValueError(
            f"canonical_layout is not supported by {spec_name}. Remove canonical_layout from kv_connector_extra_config."
        )
    if config.canonical_kv_replicas != 1:
        raise ValueError(f"canonical_kv_replicas={config.canonical_kv_replicas} is not supported by {spec_name}.")


class NPURuntime(DeviceRuntime):
    """Ascend NPU capabilities for vLLM's native CPU offload planner.

    Worker transfers run through ``NPUOffloadingWorker`` rather than upstream
    ``CopyEngine``; advertising ``shared_region=True`` lets upstream budget
    planners (such as HiSparse ``auto_total_host_mem_gib``) account for the
    TP-shared ``/dev/shm`` region used by replicated layouts.
    """

    capabilities: ClassVar[RuntimeCapabilities] = RuntimeCapabilities(shared_region=True)

    def create_copy_engine(
        self,
        *,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes: Sequence[int],
    ) -> CopyEngine:
        raise RuntimeError("CPU offload copy engine is handled by NPUOffloadingWorker on Ascend NPU.")


class _NPUWorkerMixin:
    """Replace only the accelerator worker and upstream platform gate."""

    supports_canonical_layout: ClassVar[bool] = False
    _worker: NPUOffloadingWorker | None

    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        raise NotImplementedError

    def get_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> OffloadingWorker:
        if self._worker is None:
            self._worker = self.create_worker(kv_caches)
        return self._worker


class NPUOffloadingSpec(_NPUWorkerMixin, _CPUOffloadingSpec):
    """Single CPU-tier offloading with pinned host tensors and shared replicated mmap."""

    extra_config_keys = _CPUOffloadingSpec.extra_config_keys | {"pin_shared_mmap"}

    replicated_layout: bool = False

    def __init__(self, config: OffloadingConfig) -> None:
        _reject_canonical_layout(type(self).__name__, config)
        super().__init__(config)

    def _uses_shared_region(self) -> bool:
        # Called by CPUOffloadingSpec.__init__ while computing self.replicated_layout;
        # enable a shared /dev/shm mmap across TP ranks only when upstream certifies
        # the offloaded layout as byte-replicated.
        return bool(getattr(getattr(self, "config", None), "replicated_layout", False))

    def _replicated_region_engine_id(self) -> str:
        engine_id = f"{self.config.engine_id}_{uuid4().hex[:12]}"
        if getattr(self.config.parallel, "tp_size", 1) > 1:
            engine_id = str(get_tp_group().broadcast_object(engine_id, src=0))
        return engine_id

    def _create_replicated_shared_region(self) -> SharedOffloadRegion:
        prefault_shard = self._replicated_prefault_shard
        region_kwargs: dict[str, Any] = dict(
            engine_id=self._replicated_region_engine_id(),
            num_chunks=self.num_chunks,
            rank=0,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
            barrier=cpu_spec._all_workers_barrier,
            num_segments=cpu_spec.REGION_SEGMENTS,
            populate_shard=prefault_shard,
        )
        if not vllm_version_is("0.36.0"):
            region_kwargs["unlink_owner"] = prefault_shard is None or prefault_shard[0] == 0
        return SharedOffloadRegion(**region_kwargs)

    # The NPU worker transfers whole local pages and does not use per-group CPU slots.
    supports_per_group_layout = False

    @override
    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        blocks_per_chunk = self.blocks_per_chunk
        extra_kwargs: dict[str, Any] = {}
        if self.replicated_layout and self.num_chunks > 0:
            pin_shared_mmap = _parse_pin_shared_mmap(self.extra_config)
            extra_kwargs = {
                "mmap_region": self._create_replicated_shared_region(),
                "pin_shared_mmap": pin_shared_mmap,
                "worker_slot_only": False,
            }
        # NPUOffloadingWorker.__init__ owns mmap_region rollback (including
        # retaining the mapping when ACL unpinning fails).
        return NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=blocks_per_chunk,
            num_cpu_blocks=self.num_chunks,
            **extra_kwargs,
        )


class NPUTieringOffloadingSpec(_NPUWorkerMixin, _TieringOffloadingSpec):
    """CPU primary tier plus vLLM secondary tiers on Ascend NPU."""

    # NPU DMA copies whole local pages and does not consume canonical mappings.
    supports_canonical_layout = False
    extra_config_keys = _TieringOffloadingSpec.extra_config_keys | {"pin_shared_mmap"}

    _manager: OffloadingManager | None

    def __init__(self, config: OffloadingConfig) -> None:
        _reject_canonical_layout(type(self).__name__, config)
        super().__init__(config)

    def _uses_shared_region(self) -> bool:
        # Unlike the CPU-only NPU spec, tiering always connects every worker
        # and the scheduler-side primary tier through SharedOffloadRegion.
        # Advertising that fact lets upstream safely enable its single-copy
        # layout for configurations it has certified as byte-replicated
        # (currently pure MLA under the supported TP topology).
        return True

    def _validate_shared_region_capacity(self) -> None:
        if self.num_chunks > 0:
            return
        min_bytes = self.kv_bytes_per_chunk
        if self.replicated_layout:
            parallel = self.config.parallel
            min_bytes *= max(1, parallel.world_size // parallel.local_world_size)
        if min_bytes > 0:
            raise ValueError(
                f"Tiering offloading requires at least one CPU chunk "
                f"(num_chunks={self.num_chunks}); increase cpu_bytes_to_use "
                f"to at least {min_bytes} bytes."
            )
        raise ValueError(f"Tiering offloading requires at least one CPU chunk (num_chunks={self.num_chunks}).")

    def _create_shared_region(self, rank: int | None) -> SharedOffloadRegion:
        region_kwargs: dict[str, Any] = dict(
            engine_id=self._engine_id,
            num_chunks=self.num_chunks,
            rank=rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
            num_segments=cpu_spec.REGION_SEGMENTS,
            populate_shard=self._replicated_prefault_shard if rank is not None else None,
        )
        if rank is None:
            region_kwargs["populate"] = False
        if not vllm_version_is("0.36.0"):
            # Either the scheduler or a worker can map first. An unlink owner
            # would remove the paths during construction, before peers join.
            region_kwargs["unlink_owner"] = False
        return SharedOffloadRegion(**region_kwargs)

    def get_manager(
        self,
        offloading_parent: offload_base.OffloadingParent | None = None,
    ) -> OffloadingManager:
        # Upstream hardcodes its single-file mapping inside get_manager.
        # Reuse its managers with the same segmented region as NPU workers,
        # without changing upstream module globals or secondary-tier logic.
        if self._manager is not None:
            return self._manager
        if int(self.extra_config.get("store_threshold", 0)) >= 2:
            raise ValueError("store_threshold is not supported for TieringOffloadingSpec")
        self._validate_shared_region_capacity()

        scheduler_mmap = None
        primary_tier = None
        secondary_tiers: list[SecondaryTierManager] = []
        try:
            scheduler_mmap = self._create_shared_region(rank=None)
            self._scheduler_mmap = scheduler_mmap
            primary_kwargs = dict(
                num_chunks=self.num_chunks,
                cache_policy=self.eviction_policy,
                cache_policy_module_path=self.cache_policy_module_path,
                enable_events=self.kv_events_config.enable_kv_cache_events,
                mmap_region=scheduler_mmap,
            )
            if hasattr(self, "cpu_info"):
                primary_kwargs["info"] = self.cpu_info
            if not vllm_version_is("0.36.0"):
                primary_kwargs["default_retention_ttl_s"] = self.default_retention_ttl_s
            primary_tier = tiering_spec.CPUPrimaryTierOffloadingManager(**primary_kwargs)

            tier_context = tiering_spec.ParentContext(lock=Lock(), kv_view=primary_tier.get_kv_memoryview())
            manager_kwargs: dict[str, Any] = dict(
                primary_tier=primary_tier,
                secondary_tiers=secondary_tiers,
                # The factory and manager share the lock for deferred CPU allocations.
                lock=tier_context.lock,
            )
            if not vllm_version_is("0.36.0"):
                # v0.36.0's TieringOffloadingManager.__init__ has no offloading_parent.
                manager_kwargs["offloading_parent"] = offloading_parent
            for i, tier_config in enumerate(self.secondary_tier_configs):
                tier = tiering_spec.SecondaryTierFactory.create_secondary_tier(tier_config, tier_context, self)
                secondary_tiers.append(tier)
                logger.info("Created secondary tier #%d (%s)", i, tier.tier_type)

            if hasattr(self, "tier_poll_interval_s"):
                manager_kwargs["tier_poll_interval_s"] = self.tier_poll_interval_s
            self._manager = tiering_spec.TieringOffloadingManager(**manager_kwargs)
        except Exception:
            for tier in reversed(secondary_tiers):
                try:
                    tier.shutdown()
                except Exception:
                    logger.exception("Failed to shut down secondary tier during initialization cleanup")
            if primary_tier is not None:
                try:
                    primary_tier.shutdown()
                except Exception:
                    logger.exception("Failed to shut down primary tier during initialization cleanup")
            elif scheduler_mmap is not None:
                try:
                    scheduler_mmap.cleanup()
                except Exception:
                    logger.exception("Failed to clean up scheduler mmap during initialization cleanup")
            self._scheduler_mmap = None
            raise

        logger.info(
            "Created TieringOffloadingManager with primary tier (%s, %s chunks) and %s secondary tier(s)",
            self.eviction_policy,
            self.num_chunks,
            len(secondary_tiers),
        )
        return self._manager

    @override
    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        self._validate_shared_region_capacity()
        if getattr(self, "secondary_tier_configs", None) and self.config.parallel.world_size > 1:
            tiering_spec._reject_workers_across_nodes()
        # Match the scheduler's rank-based layout, regardless of device selection.
        rank = 0 if self.replicated_layout else self.config.parallel.rank

        pin_shared_mmap = _parse_pin_shared_mmap(self.extra_config)

        try:
            worker_mmap = self._create_shared_region(rank)
        except Exception:
            # Release peers waiting for population even when this rank fails.
            try:
                cpu_spec._all_workers_barrier()
            except Exception:
                logger.warning("Failed to release peers after shared-region initialization failure", exc_info=True)
            raise
        try:
            # EngineCore creates the scheduler after workers initialize caches.
            # Passing this barrier into SharedOffloadRegion would unlink files
            # before the scheduler can open them. Synchronize after population
            # instead, and retain backing paths until the creator shuts down.
            cpu_spec._all_workers_barrier()
        except Exception:
            worker_mmap.cleanup()
            raise
        return NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_blocks=self.num_chunks,
            mmap_region=worker_mmap,
            pin_shared_mmap=pin_shared_mmap,
            worker_slot_only=not self.replicated_layout,
        )
