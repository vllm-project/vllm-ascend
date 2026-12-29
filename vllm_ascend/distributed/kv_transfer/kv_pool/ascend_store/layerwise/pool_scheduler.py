import time
from collections.abc import Sequence
from itertools import count
from uuid import uuid4

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import BatchResultShapeError
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    get_sharded_mamba_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LAYERWISE_READ_LEASE_TTL_MS,
    MEMCACHE_SSD_HIT_GVA,
    load_page_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    LoadSpec,
    ReqMeta,
    SchedulerGvaReadLease,
    StoreLookupResult,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    block_hash_to_bytes,
    block_hash_to_str,
    get_block_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BaseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import RequestTracker


class LayerwiseKVPoolScheduler(BaseKVPoolScheduler):
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        backend_name, self.layerwise_backend = resolve_backend(extra_config)
        self.layerwise_data_plane = (
            self.layerwise_backend.layerwise_data_plane if self.layerwise_backend is not None else None
        )
        if use_layerwise and self.layerwise_data_plane not in ("block_key", "gva"):
            raise ValueError(
                f"Backend {backend_name!r} does not support layerwise KV pooling: "
                f"unsupported layerwise_data_plane={self.layerwise_data_plane!r}"
            )
        self.use_block_key_layerwise = use_layerwise and self.layerwise_data_plane == "block_key"
        self.use_layerwise_transfer = use_layerwise and self.layerwise_data_plane == "gva"
        self.dspark_prefix_keys: DSparkPrefixKeys | None = None
        self.dspark_draft_only_group_ids = frozenset(getattr(kv_cache_config, "dspark_draft_only_group_ids", ()))
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        self.sharded_mamba_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        self.kvpp_size = (
            KVPPConfig.from_vllm_config(vllm_config).size if getattr(vllm_config, "additional_config", None) else 1
        )
        self.load_async = False
        self.layerwise_offload = self.use_layerwise and get_layerwise_reuse_backing_bytes(kv_cache_config) is not None
        self._prefetched_external_hit: tuple[Request, StoreLookupResult | None] | None = None
        self.block_key_hybrid = self.use_block_key_layerwise and self.use_hybrid
        self.layerwise_keys = (
            self.layerwise_backend.bind_layerwise_keys(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                model_name=vllm_config.model_config.model.split("/")[-1],
                use_hybrid=self.use_hybrid,
                grouped_block_size=self.grouped_block_size,
            )
            if self.layerwise_backend is not None and self.layerwise_data_plane is not None
            else None
        )
        if self.use_block_key_layerwise and self.tp_mismatch:
            raise ValueError("Mooncake layerwise does not yet support prefill/decode TP mismatch")
        parallel_config = vllm_config.parallel_config
        self.use_scheduler_lookup = (
            extra_config.get("use_scheduler_lookup") is True
            and self.use_layerwise_transfer
            and backend_name == "memcache"
            and parallel_config.distributed_executor_backend == "mp"
        )
        self._tail_saves = InFlightSaveBlockTracker(parallel_config.world_size)
        coord = self.cache_coordinator
        # Partial public keys require an independent, aligned state snapshot
        # per recurrent group. Never reuse private continuation snapshots.
        self._partial_pages = bool(
            coord is not None
            and coord.mamba_group_ids
            and self.num_hash_lookahead_tokens
            and self.hash_block_size < self.cache_transfer_granularity
            and self.kv_cache_config is not None
            and self.kv_cache_config.cache_hit_alignment_tokens == self.hash_block_size
            and not self.layerwise_offload
            and not self.shared_pool_enabled
            and not self.tp_mismatch
            and self._can_reuse_pool_checkpoints
            and self.pcp_size == self.dcp_size == 1
            and not self.dspark_draft_only_group_ids
            and self.kvpp_size == 1
            and len(self.cacheable_group_ids) == len(self.grouped_block_size)
            and len(set(self.grouped_block_size)) == 1
            and all(
                issubclass(config.manager_cls, FullAttentionManager) or set(ids) <= coord.mamba_group_ids
                for config, _, ids in coord.attention_groups
            )
        )
        if self._partial_pages and coord is not None:
            coord.enable_partial_hash_hits = True
        self._read_lease_ids = count()
        self._read_lease_worker_count = parallel_config.world_size
        # event_id -> (leased keys, remaining worker completions, local expiry on the monotonic clock).
        self._scheduler_read_leases: dict[int, tuple[list[str], int, float]] = {}
        if extra_config.get("use_scheduler_lookup") is True:
            logger.info(
                "AscendStore layerwise read leases are acquired by the %s.",
                "scheduler when possible" if self.use_scheduler_lookup else "worker",
            )
        cacheable_block_sizes = [self.original_block_size[i] for i in self.cacheable_group_ids]
        if (
            self.use_layerwise
            and self.backend_name != "memcache"
            and not self.use_block_key_layerwise
            and len(cacheable_block_sizes) != len(self.original_block_size)
        ):
            raise ValueError("AscendStore private KV state requires Mooncake block-key or non-layerwise transfer")

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        """Bound local APC hits by the external pool prefix when reusing layer buffers."""
        if self._kv_cache_manager is kv_cache_manager:
            return
        super().bind_kv_cache_manager(kv_cache_manager)
        if not self.layerwise_offload:
            return

        self._orig_get_computed_blocks = kv_cache_manager.get_computed_blocks
        kv_cache_manager.get_computed_blocks = self._get_bounded_computed_blocks  # type: ignore[method-assign]

    def _get_bounded_computed_blocks(self, request: Request, max_cache_hit_length: int | None = None):
        bound = self._prefetch_external_hit_bound(request, max_cache_hit_length)
        return self._orig_get_computed_blocks(request, bound)

    def _prefetch_external_hit_bound(self, request: Request, max_cache_hit_length: int | None) -> int:
        self._prefetched_external_hit = None
        if not self.enable_lookup or getattr(request, "skip_reading_external_kv", False):
            return 0
        limit = self._floor_to_cache_transfer_granularity(
            max(0, request.get_max_cache_hit_length(max_cache_hit_length))
        )
        result = self._lookup_external_hit_tokens(request, 0, limit) if limit else None
        self._prefetched_external_hit = (request, result)
        return result.hit_length if result else 0

    def _scheduler_read_keys(self, metadata: AscendConnectorMetadata) -> list[str]:
        public_keys: set[str] = set()
        seen_hashes_by_group: dict[int, set[BlockHash | str]] = {
            group_id: set() for group_id in self.cacheable_group_ids
        }
        for request in metadata.requests:
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:
                continue
            pool_hit_tokens = load_spec.kvpool_cached_tokens if self.use_eagle else load_spec.pool_hit_tokens
            if pool_hit_tokens <= 0:
                continue
            load_masks_by_group = (
                self.cache_coordinator.load_mask(request.block_hashes, pool_hit_tokens)
                if self.cache_coordinator is not None
                and (load_spec.tail_key_boundaries or pool_hit_tokens % self.cache_transfer_granularity == 0)
                else None
            )
            for group_id in self.cacheable_group_ids:
                block_size = self.grouped_block_size[group_id]
                first_block = 0 if self.layerwise_offload else load_spec.vllm_cached_tokens // block_size
                block_hashes, end_block = load_page_hashes(
                    request, group_id, block_size, self.hash_block_size, pool_hit_tokens
                )
                load_mask = load_masks_by_group[group_id] if load_masks_by_group is not None else None
                for block_index in range(first_block, end_block):
                    if load_mask is not None and block_index < len(load_mask) and not load_mask[block_index]:
                        continue
                    block_hash = block_hashes[block_index]
                    if block_hash in seen_hashes_by_group[group_id]:
                        continue
                    seen_hashes_by_group[group_id].add(block_hash)
                    public_keys.update(self._make_layerwise_hit_check_keys(group_id, block_hash_to_str(block_hash)))
        return list(public_keys)

    def _prepare_scheduler_read_lease(self, metadata: AscendConnectorMetadata) -> SchedulerGvaReadLease | None:
        prepare_start_monotonic = time.monotonic()
        for event_id, (leased_keys, remaining_workers, cleanup_deadline) in list(self._scheduler_read_leases.items()):
            if prepare_start_monotonic >= cleanup_deadline:
                self._scheduler_read_leases.pop(event_id)
                logger.warning(
                    "Skipped scheduler lease release for event %d (%d keys) at its cleanup deadline "
                    "with %d worker completions outstanding.",
                    event_id,
                    len(leased_keys),
                    remaining_workers,
                )

        lookup_keys = self._scheduler_read_keys(metadata)
        if not lookup_keys:
            return None

        try:
            key_info_results = self.store_scheduler.batch_get_key_info(lookup_keys)
            if key_info_results is None or len(key_info_results) != len(lookup_keys):
                return None
            key_gva_map: dict[str, int] = {}
            for key, key_info in zip(lookup_keys, key_info_results, strict=True):
                if key_info is None or key_info.size() <= 0:
                    continue
                gva = next((addr for addr in key_info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
                if gva:
                    key_gva_map[key] = gva
            if not key_gva_map:
                return None
            keys_to_lease = list(key_gva_map)
            lease_start_wall_time = time.time()
            lease_statuses = self.store_scheduler.batch_add_lease(keys_to_lease, LAYERWISE_READ_LEASE_TTL_MS)
            if lease_statuses is None or len(lease_statuses) != len(keys_to_lease):
                # We cannot tell which adds succeeded. Removing a key here could release
                # a lease an earlier step still needs. Let any successful adds expire.
                return None
            # The queried address must stay valid until the key's lease is acquired.
            leased_gva_map = {
                key: key_gva_map[key] for key, status in zip(keys_to_lease, lease_statuses, strict=True) if status == 0
            }
        except Exception:
            logger.warning("Scheduler GVA read preparation failed; using worker lookup", exc_info=True)
            return None
        if not leased_gva_map:
            return None
        event_id = next(self._read_lease_ids)
        cleanup_deadline = prepare_start_monotonic + LAYERWISE_READ_LEASE_TTL_MS / 1000
        self._scheduler_read_leases[event_id] = (
            list(leased_gva_map),
            self._read_lease_worker_count,
            cleanup_deadline,
        )
        return SchedulerGvaReadLease(
            event_id,
            leased_gva_map,
            lease_start_wall_time + LAYERWISE_READ_LEASE_TTL_MS / 1000,
        )

    def _release_scheduler_read_keys(self, leased_keys: list[str]) -> None:
        try:
            release_status = self.store_scheduler.batch_remove_lease(leased_keys)
            if release_status != 0:
                logger.warning("Scheduler GVA read lease cleanup returned %s", release_status)
        except Exception:
            logger.warning("Scheduler GVA read lease cleanup failed", exc_info=True)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        super().update_connector_output(connector_output)
        worker_meta = connector_output.kv_connector_worker_meta
        if getattr(self, "_partial_pages", False) and isinstance(worker_meta, AscendStoreKVConnectorWorkerMetadata):
            saves = {k: v for k, v in worker_meta.completed_events.items() if k in self._tail_saves.sending_events}
            if saves:
                assert self._block_pool is not None
                self._tail_saves.complete(saves, self._block_pool)
        if not self.use_scheduler_lookup or not isinstance(worker_meta, AscendStoreKVConnectorWorkerMetadata):
            return
        for event_id, completed_workers in worker_meta.completed_events.items():
            pending_lease = self._scheduler_read_leases.get(event_id)
            if pending_lease is None:
                continue
            leased_keys, remaining_workers, cleanup_deadline = pending_lease
            if completed_workers >= remaining_workers:
                self._scheduler_read_leases.pop(event_id)
                # A late completion must not remove a newer pin on a reused key.
                if time.monotonic() < cleanup_deadline:
                    self._release_scheduler_read_keys(leased_keys)
                else:
                    logger.warning(
                        "Skipped scheduler lease release for event %d (%d keys) because its final worker "
                        "completion arrived after the cleanup deadline.",
                        event_id,
                        len(leased_keys),
                    )
            else:
                self._scheduler_read_leases[event_id] = (
                    leased_keys,
                    remaining_workers - completed_workers,
                    cleanup_deadline,
                )

    def _process_hit_without_alloc(self, hit_tokens: int) -> bool:
        # Core probes from the last whole page, then keeps an equally long
        # local tail. Only a positive external allocation authorizes its GET.
        if getattr(self, "_partial_pages", False) and hit_tokens % self.cache_transfer_granularity:
            return False
        return hit_tokens > 0

    def _build_req_meta(
        self,
        request_tracker: RequestTracker,
        request: Request,
        load_spec: LoadSpec | None,
        prompt_token_ids: list[int],
        skip_save: bool | None,
    ) -> ReqMeta | None:
        request_tuple = self._unfinished_requests.get(request_tracker.req_id)
        if self.layerwise_offload and request_tuple is not None:
            # Verifier rows have no corresponding input KV or state to snapshot.
            request_tracker.token_len = min(request_tracker.token_len, len(request_tuple[0].all_token_ids))
        return super()._build_req_meta(request_tracker, request, load_spec, prompt_token_ids, skip_save)

    def get_running_target_token_len(self, request: Request, num_new_tokens: int) -> int:
        target_token_len = request.num_computed_tokens + num_new_tokens
        if self.layerwise_offload:
            return target_token_len
        return min(target_token_len, len(request.all_token_ids))

    def _running_load_spec(self, request_tracker: RequestTracker, num_current_tokens: int) -> LoadSpec | None:
        if self.layerwise_offload and num_current_tokens > 0:
            return LoadSpec(
                vllm_cached_tokens=num_current_tokens,
                kvpool_cached_tokens=num_current_tokens,
                can_load=True,
                layerwise_previous_step=True,
            )
        return None

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput, *, writeback_starts: dict[str, int] | None = None
    ) -> AscendConnectorMetadata:
        metadata = super().build_connector_meta(scheduler_output, writeback_starts=writeback_starts)
        if getattr(self, "_partial_pages", False) and self.can_put:
            self._append_tail_saves(scheduler_output, metadata)
        if self.use_block_key_layerwise and self.layerwise_offload and metadata.requests:
            # All ranks need the same keys, including ranks that share a writer.
            metadata.snapshot_batch_id = uuid4().hex
        if self.use_scheduler_lookup:
            metadata.scheduler_gva_read_lease = self._prepare_scheduler_read_lease(metadata)
        return metadata

    def has_pending_push_work(self) -> bool:
        return getattr(self, "_partial_pages", False) and self._tail_saves.has_pending_work()

    def _append_tail_saves(self, output: SchedulerOutput, meta: AscendConnectorMetadata) -> None:
        """Pin a complete set of pages at the *same* Core checkpoint."""
        state = output.kv_connector_block_state
        coord = self.cache_coordinator
        if state is None or coord is None or self._block_pool is None:
            return
        page = self.cache_transfer_granularity
        for req_id, entries in (state.boundary_state_offloads or {}).items():
            active = self._unfinished_requests.get(req_id)
            if active is None:
                continue
            request = active[0]
            hashes = self._store_block_hashes(request)
            boundary = (
                (len(request.prompt_token_ids or ()) - self.num_hash_lookahead_tokens)
                // self.hash_block_size
                * self.hash_block_size
            )
            if boundary <= 0 or boundary % page == 0 or boundary // self.hash_block_size > len(hashes):
                continue
            recurrent = {
                gid: block
                for gid, block, end in entries
                if end == boundary and block > 0 and gid in coord.mamba_group_ids
            }
            if recurrent.keys() != coord.mamba_group_ids:
                continue
            tables = state.get_block_ids(req_id)
            if tables is None:
                continue
            index = boundary // page
            sources = [
                recurrent[g] if g in recurrent else ids[index] if index < len(ids) else 0
                for g, ids in enumerate(tables)
            ]
            if len(sources) != len(self.grouped_block_size) or not all(b > 0 for b in sources):
                continue
            # A tail job copies one physical page per group. The public key
            # names only its valid prefix, never the unused suffix of that page.
            tail = ReqMeta(
                req_id=req_id,
                token_len_chunk=0,
                can_save=True,
                save_end_token=page,
                target_token_len=boundary,
                block_hashes=[hashes[boundary // self.hash_block_size - 1]],
                block_ids_by_group=[[b] for b in sources],
                boundary_puts=[BoundaryPut(g, b, boundary) for g, b in enumerate(sources)],
                original_block_size=self.original_block_size,
            )
            tail.transfer.ids_source = tail.block_ids_by_group
            self._tail_saves.retain(tail, self._block_pool)
            meta.add_request(tail)

    def _use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
        return super()._use_hybrid(vllm_config, kv_cache_groups) or (
            self.use_block_key_layerwise and len(kv_cache_groups) > 1
        )

    def _lookup_partial_prefix(
        self, request: Request, local_tokens: int, reuse_limit: int | None = None
    ) -> StoreLookupResult:
        """Probe PMU keys on all ranks. Only the coordinator reserves proof tokens."""
        coordinator = self.cache_coordinator
        assert coordinator is not None
        prompt_len = len(request.prompt_token_ids or ())
        if reuse_limit is not None:
            # The coordinator accounts for the proof once, from the original length.
            prompt_len = min(prompt_len, reuse_limit + self.num_hash_lookahead_tokens)
        hashes = self._store_block_hashes(request)[: prompt_len // self.hash_block_size]
        candidates = [
            (group, value)
            for group in coordinator.cacheable_group_ids
            for value in hashes[local_tokens // self.hash_block_size :]
        ]
        hits = self._query_layerwise_block_hits(
            [self._make_layerwise_hit_check_keys(group, block_hash_to_str(value)) for group, value in candidates]
        )
        present = {
            (group, block_hash_to_bytes(value)) for (group, value), hit in zip(candidates, hits, strict=True) if hit
        }
        return coordinator.resolve_partial_hit(hashes, prompt_len, present, hbm_hit_tokens=local_tokens)

    def _lookup_external_hit_tokens(
        self, request: Request, num_computed_tokens: int, reuse_limit: int | None = None
    ) -> StoreLookupResult | None:
        if getattr(self, "_partial_pages", False):
            self._get_or_create_request_tracker(request.request_id, getattr(request, "session_id", None))
            return self._lookup_partial_prefix(request, num_computed_tokens, reuse_limit)
        if self.layerwise_offload:
            prefetched = self._prefetched_external_hit
            self._prefetched_external_hit = None
            if prefetched is not None and prefetched[0] is request:
                return prefetched[1]
            if getattr(request, "skip_reading_external_kv", False):
                return None
        num_prompt_tokens = len(request.prompt_token_ids)
        prompt_token_len = self._max_pool_prefix_tokens(num_prompt_tokens, reuse_limit)
        if self.use_block_key_layerwise:
            # Layerwise KDA needs a checkpoint before the final prompt token.
            if self.layerwise_offload or (
                not self.use_eagle and len(self.cacheable_group_ids) != len(self.original_block_size)
            ):
                prompt_token_len = min(prompt_token_len, max(num_prompt_tokens - 1, 0))
            token_len = self._floor_to_cache_transfer_granularity(prompt_token_len)
            if token_len < self.cache_transfer_granularity:
                return None
            return StoreLookupResult(self._get_block_key_layerwise_hit_tokens(request, token_len, num_computed_tokens))

        if self.use_layerwise_transfer:
            return StoreLookupResult(self._get_layerwise_hit_tokens(request, prompt_token_len, num_computed_tokens))

        raise RuntimeError(f"Unsupported layerwise data plane: {self.layerwise_data_plane!r}")

    def _get_layerwise_hit_tokens(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        self._get_or_create_request_tracker(request.request_id, getattr(request, "session_id", None))
        if self.layerwise_offload and self._requires_aligned_state:
            # Resolve a saved checkpoint at the replayable endpoint before looking up the prefix.
            token_len = min(token_len, self._floor_to_cache_transfer_granularity(request.num_tokens - 1))
            if token_len <= 0:
                return 0
        if self.cache_coordinator is not None:
            if self.use_eagle and not self.num_hash_lookahead_tokens:
                final_block_start = (request.num_tokens - 1) // self.lcm_block_size * self.lcm_block_size
                token_len = min(token_len, final_block_start)
                if token_len <= 0:
                    return 0
            return self._lookup_layerwise_with_coordinator(
                request, token_len, 0 if self.layerwise_offload else num_computed_tokens
            )
        return self._lookup_layerwise_contiguous(request, token_len, num_computed_tokens)

    def _get_block_key_layerwise_hit_tokens(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        if self.block_key_hybrid:
            return self._lookup_layerwise_with_coordinator(request, token_len)
        return self._lookup_block_key_contiguous(request, token_len, num_computed_tokens)

    def _lookup_layerwise_with_coordinator(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int = 0,
    ) -> int:
        """Reachability-aware hit check for hybrid models.

        Only the blocks the KV cache managers consider reachable (sliding-
        window / compressor-state tails) are queried for reachability-limited
        groups — those groups are stored sparsely by the layerwise save path —
        and the hit length is derived by the coordinator lookup shared with
        the non-layerwise path, so it matches the store-side mask semantics.
        """
        coordinator = self.cache_coordinator
        assert coordinator is not None

        def query_group_hits(
            group_id: int,
            group_block_hashes: Sequence[BlockHash | str],
            lookup_mask: Sequence[bool] | None,
        ) -> list[BlockHash]:
            keys_by_block: list[list[str]] = []
            allowed_hashes: list[BlockHash] = []
            local_blocks = num_computed_tokens // self.grouped_block_size[group_id]
            for block_idx, block_hash in enumerate(group_block_hashes):
                if block_idx < local_blocks:
                    continue
                if lookup_mask is not None and not (block_idx < len(lookup_mask) and lookup_mask[block_idx]):
                    continue
                keys_by_block.append(self._make_layerwise_hit_check_keys(group_id, block_hash_to_str(block_hash)))
                allowed_hashes.append(block_hash)
            block_hits = self._query_layerwise_block_hits(keys_by_block)
            return [block_hash for block_hash, hit in zip(allowed_hashes, block_hits) if hit]

        return coordinator.find_reachable_hit_tokens(
            request.block_hashes,
            token_len,
            query_group_hits,
            log_context=f"hit_check: req={request.request_id}",
            hbm_hit_tokens=num_computed_tokens,
        )

    def _query_contiguous_group_hits(
        self,
        request: "Request",
        token_len: int,
        group_block_sizes: Sequence[int],
        skip_tokens: int,
    ) -> list[tuple[int, int, int]]:
        """Contiguous hit scan shared by both layerwise data planes.

        For each participating group, align the request's block hashes to the
        group's physical block size, skip the blocks below ``skip_tokens``
        (the local prefix), probe key existence and count leading hit
        blocks. Returns one ``(hit_tokens, hit_blocks, probed_blocks)`` tuple
        per participating group; groups with nothing to probe are omitted.

        Deliberately no cross-request hit cache: in a tiered (DRAM+SSD) pool a
        cached hit can outlive an eviction and over-report external hits,
        while a cached miss can hide a freshly saved block. Every lookup
        rechecks key existence instead.
        """
        num_hash_blocks = token_len // self.hash_block_size
        block_hashes_to_check = request.block_hashes[:num_hash_blocks]
        results: list[tuple[int, int, int]] = []

        for group_id, effective_block_size in enumerate(group_block_sizes):
            group_block_hashes = get_block_hashes(block_hashes_to_check, effective_block_size, self.hash_block_size)
            query_start_block = min(skip_tokens // effective_block_size, len(group_block_hashes))
            group_block_hashes = group_block_hashes[query_start_block:]
            if not group_block_hashes:
                # Nothing left to probe: the skipped prefix stands as the hit.
                results.append((query_start_block * effective_block_size, query_start_block, 0))
                continue

            keys_by_block = [
                self._make_layerwise_hit_check_keys(group_id, block_hash_to_str(bh)) for bh in group_block_hashes
            ]
            if not keys_by_block:
                continue
            block_hits = self._query_layerwise_block_hits(keys_by_block)
            num_hit_blocks = 0
            for hit in block_hits:
                if hit:
                    num_hit_blocks += 1
                else:
                    break

            results.append(
                (
                    (query_start_block + num_hit_blocks) * effective_block_size,
                    query_start_block + num_hit_blocks,
                    len(keys_by_block),
                )
            )

        return results

    def _lookup_layerwise_contiguous(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        # Layer reuse can evict earlier layers from HBM. Otherwise, only
        # probe blocks beyond the complete local prefix to avoid rewarming it.
        skip_tokens = 0 if self.layerwise_offload else num_computed_tokens
        hits_per_group = [
            hit_tokens
            for hit_tokens, _, _ in self._query_contiguous_group_hits(
                request, token_len, self.grouped_block_size, skip_tokens
            )
        ]

        if not hits_per_group:
            logger.debug(
                "hit_check: req=%s token_len=%d no participating groups (all skipped)",
                request.request_id,
                token_len,
            )
            return 0
        hit_tokens = min(hits_per_group)
        logger.debug(
            "hit_check: req=%s token_len=%d hits_per_group=%s hit_tokens=%d",
            request.request_id,
            token_len,
            hits_per_group,
            hit_tokens,
        )
        return hit_tokens

    def _lookup_block_key_contiguous(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        # The block-key plane stores one hash-addressed object per block and
        # keeps no per-group local-prefix state: scan the first group only,
        # with nothing to skip.
        del num_computed_tokens
        results = self._query_contiguous_group_hits(request, token_len, [self._block_size], 0)
        if not results:
            return 0
        hit_tokens, num_hit_blocks, num_probed_blocks = results[0]
        logger.info(
            "Block-key layerwise hit check request=%s hit_blocks=%d/%d",
            request.request_id,
            num_hit_blocks,
            num_probed_blocks,
        )
        return hit_tokens

    def _make_layerwise_hit_check_keys(self, group_id: int, block_hash_hex: str) -> list[str]:
        """All-rank keys for scheduler-side hit check, built by the
        backend's protocol module.

        Single-group uses PR #11585 format; multi-group includes group_id.
        The protocol helper covers every PP stage and head, and every PCP
        rank for sharded Mamba groups. PCP replicas share one object.
        """
        assert self.layerwise_keys is not None
        draft_keys = self.dspark_prefix_keys
        if draft_keys is not None and group_id in self.dspark_draft_only_group_ids:
            # Draft-only groups have no ordinary layerwise target object.
            return draft_keys.make_hit_check_keys(block_hash_hex)
        if getattr(self, "kvpp_size", 1) > 1:
            head_or_tp_ranks = self.kvpp_size
        elif group_id in self.sharded_mamba_group_ids or group_id in self.num_mamba_speculative_blocks_by_group:
            head_or_tp_ranks = self.tp_size
        else:
            head_or_tp_ranks = self.tp_size // self.put_step
        keys = self.layerwise_keys.make_hit_check_keys(group_id, block_hash_hex, head_or_tp_ranks)
        if draft_keys is not None:
            keys.extend(draft_keys.make_hit_check_keys(block_hash_hex))
        return keys

    def _query_layerwise_block_hits(self, keys_by_block: list[list[str]]) -> list[bool]:
        """Check key existence and fold physical keys into block hits."""
        all_keys = [key for block_keys in keys_by_block for key in block_keys]
        if not all_keys:
            return []

        # Probe committed keys without waiting for SSD promotion. The lease
        # owner resolves the read address or session before transferring KV.
        try:
            statuses = self.store_scheduler.exists(all_keys)
        except BatchResultShapeError as exc:
            logger.error("Invalid layerwise existence results, treating as misses: %s", exc)
            return [False] * len(keys_by_block)
        if statuses is None or len(statuses) != len(all_keys):
            logger.error("Invalid layerwise existence results for %d keys, treating as misses", len(all_keys))
            return [False] * len(keys_by_block)

        block_hits = []
        offset = 0
        for block_keys in keys_by_block:
            block_hits.append(all(status == 1 for status in statuses[offset : offset + len(block_keys)]))
            offset += len(block_keys)
        return block_hits
