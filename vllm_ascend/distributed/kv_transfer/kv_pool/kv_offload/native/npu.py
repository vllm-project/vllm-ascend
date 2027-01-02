# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend specs for vLLM's native KV-cache offloading."""

from __future__ import annotations

from collections.abc import Mapping
from threading import Lock
from typing import Any

from typing_extensions import override
from vllm.logger import logger
from vllm.v1.kv_offload import base as offload_base
from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingManager, OffloadingWorker
from vllm.v1.kv_offload.cpu import spec as cpu_spec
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


def _is_pin_shared_mmap_enabled(extra_config: Mapping[str, Any]) -> bool:
    pin_shared_mmap = extra_config.get("pin_shared_mmap", False)
    if isinstance(pin_shared_mmap, str):
        return pin_shared_mmap.lower() not in ("0", "false", "no")
    return bool(pin_shared_mmap)


class _NPUWorkerMixin:
    """Replace only the accelerator worker and upstream platform gate."""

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
    """Single CPU-tier offloading with pinned host tensors and NPU DMA.

    Non-replicated layouts and default configurations keep PyTorch's private
    pinned tensor allocator. When ``pin_shared_mmap`` is enabled on a
    replicated MLA topology certified by upstream ``OffloadingConfig``, workers
    share a single pinned ``SharedOffloadRegion`` copy across TP ranks on each
    host.
    """

    extra_config_keys = _CPUOffloadingSpec.extra_config_keys | {"pin_shared_mmap"}

    @override
    def _uses_shared_region(self) -> bool:
        # Only opt into the shared mmap region when the caller explicitly
        # enables pinned shared-memory offloading and upstream certified a
        # byte-replicated layout (single-node / local TP pure MLA). Keeping
        # this False for non-replicated layouts preserves private PyTorch
        # pinned tensors and avoids per-rank /dev/shm alignment overhead.
        return bool(self.config.replicated_layout and _is_pin_shared_mmap_enabled(self.extra_config))

    def _create_replicated_shared_region(self) -> SharedOffloadRegion:
        parallel = self.config.parallel
        local_size = min(
            getattr(parallel, "local_world_size", parallel.world_size),
            parallel.world_size,
        )
        prefault_shard = (parallel.rank % local_size, local_size) if local_size > 1 else None
        region_kwargs: dict[str, Any] = dict(
            engine_id=self.config.engine_id,
            num_chunks=self.num_chunks,
            rank=0,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
            barrier=cpu_spec._all_workers_barrier,
        )
        num_segments = getattr(cpu_spec, "REGION_SEGMENTS", getattr(cpu_spec, "_REGION_SEGMENTS", None))
        if num_segments is not None:
            region_kwargs.update(
                num_segments=num_segments,
                populate_shard=prefault_shard,
            )
        if not vllm_version_is("0.36.0"):
            # CPU-only offloading has no scheduler-side mmap opener, so the
            # first local worker can unlink backing files once all peers map.
            region_kwargs["unlink_owner"] = prefault_shard is None or prefault_shard[0] == 0
        return SharedOffloadRegion(**region_kwargs)

    # The NPU worker transfers whole local pages and does not use per-group CPU slots.
    supports_per_group_layout = False

    @override
    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        if getattr(self, "replicated_layout", False) and self.num_chunks > 0:
            worker_mmap = self._create_replicated_shared_region()
            return NPUOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_blocks=self.num_chunks,
                mmap_region=worker_mmap,
                pin_shared_mmap=True,
                worker_slot_only=False,
                require_pinned_mmap=True,
            )
        return NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_blocks=self.num_chunks,
        )


class NPUTieringOffloadingSpec(_NPUWorkerMixin, _TieringOffloadingSpec):
    """CPU primary tier plus vLLM secondary tiers on Ascend NPU."""

    # NPU DMA copies whole local pages and does not consume canonical mappings.
    supports_canonical_layout = False
    extra_config_keys = _TieringOffloadingSpec.extra_config_keys | {"pin_shared_mmap"}

    _manager: OffloadingManager | None

    def _uses_shared_region(self) -> bool:
        # Unlike the CPU-only NPU spec, tiering always connects every worker
        # and the scheduler-side primary tier through SharedOffloadRegion.
        # Advertising that fact lets upstream safely enable its single-copy
        # layout for configurations it has certified as byte-replicated
        # (currently pure MLA under the supported TP topology).
        return True

    def _create_shared_region(self, rank: int | None) -> SharedOffloadRegion:
        region_kwargs = dict(
            engine_id=self._engine_id,
            num_chunks=self.num_chunks,
            rank=rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
        )
        # The scheduler must use exactly the same backing files as workers.
        # v0.32 predates segmented mappings and sharded population.
        num_segments = getattr(cpu_spec, "REGION_SEGMENTS", getattr(cpu_spec, "_REGION_SEGMENTS", None))
        if num_segments is not None:
            region_kwargs.update(
                num_segments=num_segments,
                populate_shard=(
                    (self.config.parallel.rank, self.config.parallel.world_size)
                    if rank is not None and self.replicated_layout
                    else None
                ),
            )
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
        # Match the scheduler's rank-based layout, regardless of device selection.
        rank = 0 if self.replicated_layout else self.config.parallel.rank
        pin_shared_mmap = _is_pin_shared_mmap_enabled(self.extra_config)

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
