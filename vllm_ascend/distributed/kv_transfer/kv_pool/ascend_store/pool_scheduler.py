from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import cached_property
from typing import Any

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, RSWAManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    get_reusable_prefix_length,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
    get_pp_group_owner_stages,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    PoolCachePolicy,
    get_group_cache_family,
    get_sharded_mamba_group_ids,
    infer_group_cache_families,
    infer_kv_head_put_step,
    infer_tp_mismatch_info,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
    build_pool_key_namespace,
    has_hisparse_cache_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KeyHeadMode,
    group_lookup_key_coordinates,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
    LookupKeyClient,
    iter_present_lookup_candidates,
    lookup_partial_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    LoadSpec,
    ReqMeta,
    StoreLookupResult,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    KeyMetadata,
    PoolKey,
    block_hash_to_str,
    get_block_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import (
    RequestTracker,
    normalize_block_ids_by_group,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_key_suffixes, transfers_mtp_cache


def _new_req_prefill_tokens(request: NewRequestData) -> list[int]:
    """Return the complete range re-prefilled by a scheduled-new request."""
    if request.prefill_token_ids is not None:
        return request.prefill_token_ids
    assert request.prompt_token_ids is not None
    return request.prompt_token_ids


class BaseKVPoolScheduler(PoolCachePolicy, ABC):
    """Shared request tracking, metadata, and cache lifecycle for pool schedulers."""

    shared_pool_enabled = False
    shared_mtp_lookahead: int | None = None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig,
    ):
        self.vllm_config = vllm_config
        if transfers_mtp_cache(vllm_config):
            self.shared_mtp_lookahead = vllm_config.num_prefill_lookahead_tokens
        self._init_transfer_policy(vllm_config, use_layerwise)
        self.kv_cache_config = kv_cache_config
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.shared_groups = None
        if "store_tp_size" in extra_config:
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import get_shared_groups

            self.shared_groups = get_shared_groups(vllm_config, kv_cache_config)
        self.backend_name, backend_class = resolve_backend(extra_config)
        self.layerwise_offload: bool = False
        hf_text_config = getattr(vllm_config.model_config, "hf_text_config", None)
        hf_config = getattr(vllm_config.model_config, "hf_config", hf_text_config)
        self.hf_config = hf_text_config or hf_config
        self.compress_ratios = getattr(hf_text_config, "compress_ratios", None)
        if self.compress_ratios is None:
            self.compress_ratios = getattr(hf_config, "compress_ratios", None)
        kv_cache_groups = kv_cache_config.kv_cache_groups
        self.use_hybrid = self._use_hybrid(vllm_config, kv_cache_groups)
        self.kv_cache_group_ids = list(range(len(kv_cache_groups))) if self.use_hybrid else [0]
        self.kv_cache_group_families = infer_group_cache_families(kv_cache_groups, self.compress_ratios, self.hf_config)
        self.sharded_mamba_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        self.kvpp_size = (
            KVPPConfig.from_vllm_config(vllm_config).size if getattr(vllm_config, "additional_config", None) else 1
        )
        self._align_groups: set[int] = set()
        self.num_mamba_speculative_blocks_by_group = {} if self.capacity_only else self._infer_mamba_groups()
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = bool(kv_event_config and kv_event_config.enable_kv_cache_events)
        self.retention_interval = vllm_config.cache_config.prefix_cache_retention_interval
        # request_id -> (vllm cached tokes, kvpool cached tokens)
        self.load_specs: dict[str, LoadSpec] = {}
        raw_stride = extra_config.get("boundary_state_offload_stride", 0)
        if not isinstance(raw_stride, int) or isinstance(raw_stride, bool) or raw_stride < 0:
            raise ValueError(
                "boundary_state_offload_stride must be a non-negative integer, "
                f"got {raw_stride!r}"
            )
        self.boundary_state_offload_stride = raw_stride
        if self.boundary_state_offload_stride > 0:
            logger.info(
                "AscendStore boundary_state_offload_stride=%d",
                self.boundary_state_offload_stride,
            )
        # request_id -> Store hit watermark used to seed boundary state tracking.
        self._store_hit_tokens: dict[str, int] = {}
        self.pcp_size = getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
        self.dcp_size = getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1)

        self.use_eagle_block_drop = False
        self._init_cache_blocks(
            kv_cache_config,
            vllm_config.cache_config.block_size,
            self.dcp_size,
            hisparse=has_hisparse_cache_layout(kv_cache_config),
            prefix_groups=self.shared_groups["prefix_groups"] if self.shared_groups is not None else None,
        )
        self._block_size = self.grouped_block_size[0]
        self.swa_group_ids: set[int] = set()
        for group_id in self.cacheable_group_ids:
            if issubclass(kv_cache_groups[group_id].manager_cls, (SlidingWindowManager, RSWAManager)):
                self.swa_group_ids.add(group_id)
        self.cache_coordinator = None if self.capacity_only else self._build_cache_coordinator()
        # request_id -> full_token_ids
        self._request_trackers: dict[str, RequestTracker] = {}
        self._finished_partial_tail_metas: dict[str, ReqMeta] = {}
        self._preempted_req_ids: set[str] = set()
        # Whether to discard partial chunks
        self._discard_partial_chunks = vllm_config.kv_transfer_config.get_from_extra_config(
            "discard_partial_chunks", True
        )
        self._unfinished_requests: dict[str, tuple[Request, list[list[int]]]] = {}
        self._newly_allocated_req_ids: set[str] = set()
        self._async_loading_req_ids: set[str] = set()

        self._block_pool: BlockPool | None = None
        self._kv_cache_manager: KVCacheManager | None = None

        model_config = vllm_config.model_config
        self.use_mla = model_config.use_mla
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        tp_mismatch_info = infer_tp_mismatch_info(
            self.kv_role,
            vllm_config.kv_transfer_config.kv_connector_extra_config,
            self.tp_size,
            model_config.get_total_num_kv_heads(),
            self.use_mla,
            use_hybrid=self.use_hybrid,
        )
        self.tp_mismatch = tp_mismatch_info.enabled
        self.effective_tp_size = tp_mismatch_info.effective_tp_size
        self.shared_pool_enabled = "store_tp_size" in extra_config

        if backend_class is None:
            raise ValueError(f"Unsupported KV pool backend: {self.backend_name}")
        self.store_scheduler = backend_class.create_scheduler_client(vllm_config.parallel_config)

        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = (vllm_config.parallel_config.rank // self.tp_size) % self.pp_size
        # Global layer offset for layerwise pool keys under PP (matches the
        # pool worker's pp_layer_offset).
        self.pp_layer_offset = 0
        try:
            start, _ = model_config.get_layers_start_end_indices(vllm_config.parallel_config)
            self.pp_layer_offset = start
        except AttributeError:
            self.pp_layer_offset = 0
        except Exception:
            self.pp_layer_offset = 0
        self.num_kv_head, self.put_step = infer_kv_head_put_step(model_config, self.tp_size)
        self.num_layers = model_config.get_num_layers(vllm_config.parallel_config)
        self.model_name = model_config.model.split("/")[-1]

        self.client: LookupKeyClient | None = None

    def _use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
        return uses_hybrid_kv_cache(vllm_config.scheduler_config, kv_cache_groups)

    def _get_or_create_request_tracker(self, req_id: str, session_id: str | None = None) -> RequestTracker:
        tracker = self._request_trackers.get(req_id)
        if tracker is None:
            tracker = RequestTracker(
                req_id=req_id,
                token_len=0,
                allocated_block_ids=[],
                session_id=session_id,
            )
            self._request_trackers[req_id] = tracker
        return tracker

    def _pop_store_hit_tokens(self, req_id: str) -> int | None:
        return self._store_hit_tokens.pop(req_id, None)

    def _boundary_state_crosses_stride(
        self,
        last_boundary_tokens: int,
        boundary_tokens: int,
    ) -> bool:
        """Return whether a boundary-state offload crosses a new stride bucket."""
        stride = self.boundary_state_offload_stride
        if stride <= 0:
            return True
        return (boundary_tokens // stride) > (last_boundary_tokens // stride)

    def _build_cache_coordinator(self) -> AscendStoreCoordinator | None:
        """Build the hybrid cache-hit/mask coordinator (mirrors the worker)."""
        if not self.use_hybrid:
            return None
        return AscendStoreCoordinator(
            self.kv_cache_config.kv_cache_groups,
            scheduler_block_size=self.cache_transfer_granularity,
            hash_block_size=self.hash_block_size,
            group_block_sizes=self.grouped_block_size,
            group_cache_families=self.kv_cache_group_families,
            use_eagle=self.use_eagle,
            retention_interval=self.retention_interval,
            enable_partial_hash_hits=self.enable_partial_hash_hits,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )

    def _floor_to_cache_transfer_granularity(self, token_len: int) -> int:
        return token_len // self.cache_transfer_granularity * self.cache_transfer_granularity

    @property
    def _requires_aligned_state(self) -> bool:
        return len(self.cacheable_group_ids) != len(self.original_block_size) or (
            self.layerwise_offload and bool(self.num_mamba_speculative_blocks_by_group)
        )

    @property
    def _uses_bounded_lookup(self) -> bool:
        if self.shared_pool_enabled:
            # The shared worker owns its object layout and checkpoint selection.
            return bool(self.shared_groups and self.shared_groups["stateful"])
        return self.cache_coordinator is not None and not self.enable_partial_hash_hits

    def _infer_mamba_groups(self) -> dict[int, int]:
        """Validate Mamba cache modes and return hybrid group scratch counts."""
        num_mamba_speculative_blocks_by_group: dict[int, int] = {}
        for group_id, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            if not isinstance(params := kv_cache_group.manager_config.params, MambaManager.Params):
                continue
            if not params.enable_prefix_caching:
                raise NotImplementedError(
                    "AscendStore requires prefix caching for Mamba layers. Start vLLM with --enable-prefix-caching."
                )
            self._align_groups.add(group_id)
            if self.use_hybrid:
                num_mamba_speculative_blocks_by_group[group_id] = params.num_speculative_blocks
        return num_mamba_speculative_blocks_by_group

    def _lookup_reuse_limit(self, request: Request) -> int | None:
        if not self._uses_bounded_lookup:
            return None
        # A shorter prefix can require a different checkpoint or sliding-window tail.
        limit = max(0, request.num_tokens - 1)
        if (self.use_eagle and not self.num_hash_lookahead_tokens) or self._requires_aligned_state:
            return self._floor_to_cache_transfer_granularity(limit)
        return limit

    @abstractmethod
    def _query_blocks(self, group_id: int, hashes: Sequence[BlockHash | str]) -> list[bool]:
        """Return one hit per logical block, requiring every physical shard."""
        ...

    def _lookup_with_coordinator(self, request: "Request", token_len: int, num_computed_tokens: int = 0) -> int:
        """Probe reachable group blocks and let the cache managers select a common prefix."""
        coordinator = self.cache_coordinator
        assert coordinator is not None

        def query_group_hits(
            group_id: int,
            group_block_hashes: Sequence[BlockHash | str],
            lookup_mask: Sequence[bool] | None,
        ) -> list[BlockHash | str]:
            size = self.grouped_block_size[group_id]
            if token_len % size and not self.use_layerwise:
                # A bounded lookup can end inside a stored page. Keep its terminal
                # hash if available, without extending the coordinator's reuse limit.
                end = cdiv(token_len, size) * size // self.hash_block_size
                group_block_hashes = get_block_hashes(request.block_hashes[:end], size, self.hash_block_size)
            allowed_hashes: list[BlockHash | str] = []
            local_blocks = num_computed_tokens // size
            for block_idx, block_hash in enumerate(group_block_hashes):
                if block_idx < local_blocks:
                    continue
                if lookup_mask is not None and not (block_idx < len(lookup_mask) and lookup_mask[block_idx]):
                    continue
                allowed_hashes.append(block_hash)
            block_hits = self._query_blocks(group_id, allowed_hashes)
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
        """Return (hit tokens, hit blocks, probed blocks) for each group."""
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

            block_hits = self._query_blocks(group_id, group_block_hashes)
            # Align-state checkpoints can have gaps before the last valid state.
            num_hit_blocks = 0
            for index, hit in enumerate(block_hits, 1):
                if hit:
                    num_hit_blocks = index
                elif self.use_layerwise or group_id not in self._align_groups:
                    break

            hit_blocks = query_start_block + num_hit_blocks
            results.append((hit_blocks * effective_block_size, hit_blocks, len(group_block_hashes)))

        return results

    def _max_pool_prefix_tokens(self, num_prompt_tokens: int, reuse_limit: int | None = None) -> int:
        token_len = max(0, num_prompt_tokens - self.vllm_config.num_hash_lookahead_tokens)
        return token_len if reuse_limit is None else min(token_len, reuse_limit)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """
        Check for external KV cache hit.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        # A waiting request can be looked up again before it is admitted.
        # Never retain a load plan from an earlier hit across a miss/early return.
        self.load_specs.pop(request.request_id, None)
        if not self.enable_lookup:
            return 0, False

        # Core passes the candidate load start and owns local-tail arbitration:
        # it drops a local sub-block tail only if the remote hit strictly
        # extends it.

        reuse_limit = self._lookup_reuse_limit(request)
        lookup_result = self._lookup_external_hit_tokens(request, num_computed_tokens, reuse_limit)
        if lookup_result is None:
            return 0, False
        if not lookup_result.hit_length:
            # A measured miss invalidates the watermark seeded by an earlier
            # hit; a skipped lookup must not.
            if self.boundary_state_offload_stride > 0:
                self._pop_store_hit_tokens(request.request_id)
            return 0, False
        num_external_hit_tokens = lookup_result.hit_length
        if self.boundary_state_offload_stride > 0:
            self._store_hit_tokens[request.request_id] = num_external_hit_tokens

        # A recoverable sparse hit does not prove that earlier eligible pages exist.
        store_skip_tokens = num_external_hit_tokens if reuse_limit is None else 0
        if reuse_limit is None:
            if self.use_eagle and not self.enable_partial_hash_hits and not self.num_hash_lookahead_tokens:
                final_block_start = (request.num_tokens - 1) // self.lcm_block_size * self.lcm_block_size
                if num_external_hit_tokens > final_block_start:
                    num_external_hit_tokens = max(num_computed_tokens, num_external_hit_tokens - self.lcm_block_size)
            if num_external_hit_tokens == request.num_tokens:
                num_external_hit_tokens -= 1
            if len(self.cacheable_group_ids) != len(self.original_block_size):
                num_external_hit_tokens = self._floor_to_cache_transfer_granularity(num_external_hit_tokens)

        need_to_allocate = max(0, num_external_hit_tokens - num_computed_tokens)

        logger.info(
            "Reqid: %s, Total tokens %d, kvpool hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        process_hit_without_alloc = self._process_hit_without_alloc(lookup_result.hit_length)
        if need_to_allocate <= 0 and not process_hit_without_alloc:
            return 0, False

        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=process_hit_without_alloc,
            kvpool_store_skip_tokens=store_skip_tokens,
            tail_key_boundaries=lookup_result.tail_key_boundaries,
        )
        logger.debug(
            "KV pool load spec created req=%s vllm_cached=%d kvpool_cached=%d "
            "need_to_allocate=%d load_async=%s use_layerwise=%s",
            request.request_id,
            num_computed_tokens,
            num_external_hit_tokens,
            need_to_allocate,
            self.load_async,
            self.use_layerwise,
        )

        return need_to_allocate, self.load_async

    def _process_hit_without_alloc(self, hit_tokens: int) -> bool:
        """Whether to process an external hit without allocating new blocks."""
        return False

    def get_running_target_token_len(self, request: Request, num_new_tokens: int) -> int:
        """Choose the token length to record for a running request."""
        return min(request.num_computed_tokens + num_new_tokens, len(request.all_token_ids))

    def _running_load_spec(self, request_tracker: RequestTracker, num_current_tokens: int) -> LoadSpec | None:
        """Describe a load required by the current running step."""
        return None

    @abstractmethod
    def _lookup_external_hit_tokens(
        self, request: "Request", num_computed_tokens: int, reuse_limit: int | None = None
    ) -> StoreLookupResult | None:
        """Return the external cache hit using the selected transfer mode."""

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Decline finish-time tails unless the transfer mode supports them."""
        return False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        """
        Update KVConnector state after temporary buffer alloc.

        For SharedStorageConnector, update _request_needs_load
        if the CacheManager this allocated blocks for us.
        """
        local_block_ids: list[list[int]] = [[] for _ in self.kv_cache_group_ids]
        if num_external_tokens > 0:
            local_block_ids = normalize_block_ids_by_group(blocks.get_block_ids())

        self._unfinished_requests[request.request_id] = (request, local_block_ids)
        self._newly_allocated_req_ids.add(request.request_id)
        if request.request_id not in self.load_specs:
            # No KV tokens from external KV cache, return
            logger.debug(
                "KV pool update_state_after_alloc req=%s has no load spec; num_external_tokens=%d",
                request.request_id,
                num_external_tokens,
            )
            return

        if num_external_tokens == 0:
            # Preserve the hit policy chosen before allocation. Layerwise may
            # still need the hit metadata even when no new blocks were allocated.
            load_spec = self.load_specs[request.request_id]
            logger.debug(
                "KV pool load spec retained req=%s because num_external_tokens=0 "
                "can_load=%s vllm_cached=%d kvpool_cached=%d",
                request.request_id,
                load_spec.can_load,
                load_spec.vllm_cached_tokens,
                load_spec.kvpool_cached_tokens,
            )
            return

        assert (
            num_external_tokens > 0
            and num_external_tokens
            == self.load_specs[request.request_id].kvpool_cached_tokens
            - self.load_specs[request.request_id].vllm_cached_tokens
        ), (
            f"Mismatch in number of tokens: {num_external_tokens} vs "
            f"{self.load_specs[request.request_id].kvpool_cached_tokens} - "
            f"{self.load_specs[request.request_id].vllm_cached_tokens}"
            f" for request {request.request_id}"
        )

        self.load_specs[request.request_id].can_load = True
        if self.load_async:
            self._async_loading_req_ids.add(request.request_id)
        logger.debug(
            "KV pool load spec enabled req=%s num_external_tokens=%d vllm_cached=%d kvpool_cached=%d groups=%s",
            request.request_id,
            num_external_tokens,
            self.load_specs[request.request_id].vllm_cached_tokens,
            self.load_specs[request.request_id].kvpool_cached_tokens,
            [len(blocks) for blocks in local_block_ids],
        )

    def _get_last_chunk_tokens_num(self, prompt_token_ids: list[int]) -> int:
        if self._discard_partial_chunks:
            return self._floor_to_cache_transfer_granularity(len(prompt_token_ids))
        return len(prompt_token_ids)

    def _build_req_meta(
        self,
        request_tracker: RequestTracker,
        request: Request,
        load_spec: LoadSpec | None,
        prompt_token_ids: list[int],
        skip_save: bool | None,
    ):
        if self.shared_pool_enabled and load_spec and load_spec.can_load and not load_spec.layerwise_previous_step:
            request_tracker.shared_pool_prefix_end = load_spec.kvpool_cached_tokens
        if self.layerwise_offload:
            # A trailing partial chunk still needs the previous step's checkpoint.
            last_chunk_tokens_num = request_tracker.prefill_end_tokens or len(prompt_token_ids)
        else:
            last_chunk_tokens_num = self._get_last_chunk_tokens_num(prompt_token_ids)
        meta = ReqMeta.from_request_tracker(
            request_tracker,
            self.cache_transfer_granularity,
            load_spec=load_spec,
            skip_save=skip_save,
            block_hashes=request.block_hashes,
            is_last_chunk=request_tracker.token_len >= last_chunk_tokens_num,
            discard_partial_chunks=self._discard_partial_chunks,
            original_block_size=self.original_block_size,
            save_partial_block=self.layerwise_offload,
            hash_block_size=self.hash_block_size,
            enable_partial_hash_hits=self.enable_partial_hash_hits,
            allow_save_with_load=bool(getattr(self, "use_layerwise", False) and not getattr(self, "load_async", True)),
        )
        if self.num_hash_lookahead_tokens > 0 and meta is not None and meta.token_ids is not None:
            start, end = meta.save_start_token, meta.save_end_token
            meta.token_ids = request.all_token_ids[start : end + self.num_hash_lookahead_tokens]
        if (
            meta is not None
            and self.boundary_state_offload_stride > 0
            and self.cache_coordinator is not None
            and self.cache_coordinator.mamba_group_ids
        ):
            # Accepted boundary puts drive the Mamba-adjacent partial tail;
            # a skipped boundary must not publish an orphaned tail.
            meta.publish_partial_tail = False
        return meta

    def _process_new_request(
        self,
        request: Request,
        scheduler_output: SchedulerOutput,
        force_skip_save: bool,
        writeback_start: int = 0,
    ) -> ReqMeta | None:
        # Model Runner V2 resumes through scheduled_new_reqs with a full block
        # table. Clear the marker so the next RUNNING delta extends this table
        # instead of rebuilding the tracker from the delta and resetting save
        # progress.
        self._preempted_req_ids.discard(request.req_id)
        load_spec = self.load_specs.pop(request.req_id, None)
        store_hit_tokens = self._pop_store_hit_tokens(request.req_id)
        resume_tokens = store_hit_tokens
        if resume_tokens is None:
            resume_tokens = request.num_computed_tokens
            if load_spec is not None and load_spec.can_load:
                resume_tokens = max(resume_tokens, load_spec.kvpool_cached_tokens)
        num_tokens_to_compute = request.num_computed_tokens + scheduler_output.num_scheduled_tokens[request.req_id]
        request_tuple = self._unfinished_requests.get(request.req_id)
        if request_tuple is None:
            raise ValueError(
                f"Request {request.req_id} is not in _unfinished_requests, but it is scheduled as a new request"
            )
        request_real = request_tuple[0]
        block_ids_by_group = normalize_block_ids_by_group(request.block_ids)
        previous_tracker = self._request_trackers.get(request.req_id)
        prefill_tokens = _new_req_prefill_tokens(request)
        request_tracker = RequestTracker(
            req_id=request.req_id,
            # `scheduled_new_reqs` carries NewRequestData, not the original
            # vLLM Request. Use the retained request, which owns session_id.
            session_id=getattr(request_real, "session_id", None),
            token_len=num_tokens_to_compute,
            allocated_block_ids_by_group=block_ids_by_group,
            num_saved_tokens=self._floor_to_cache_transfer_granularity(writeback_start),
            token_ids=(prefill_tokens[:num_tokens_to_compute].copy() if self.enable_kv_events else None),
            num_prompt_tokens=len(request.prompt_token_ids),
            prefill_end_tokens=len(prefill_tokens),
            block_gvas=(previous_tracker.block_gvas.copy() if previous_tracker else []),
            gva_block_offset=(previous_tracker.gva_block_offset if previous_tracker else 0),
            num_mamba_speculative_blocks_by_group=self.num_mamba_speculative_blocks_by_group,
            block_sizes=self.grouped_block_size,
            last_boundary_state_tokens=resume_tokens,
        )
        self._request_trackers[request.req_id] = request_tracker
        return self._build_req_meta(
            request_tracker,
            request_real,
            load_spec,
            prefill_tokens,
            force_skip_save,
        )

    def _process_preempted_cached_request(
        self,
        new_block_ids,
        req_id: str,
        i: int,
        cached_reqs,
        scheduler_output: SchedulerOutput,
        force_skip_save: bool,
    ) -> ReqMeta | None:
        new_block_ids_by_group = normalize_block_ids_by_group(new_block_ids)
        self._preempted_req_ids.discard(req_id)
        load_spec = self.load_specs.pop(req_id, None)
        request_tuple = self._unfinished_requests.get(req_id)
        if request_tuple is None:
            raise ValueError(
                f"Request {req_id} is not in _unfinished_requests, but it is scheduled as a preempted cached request"
            )
        request_real = request_tuple[0]
        num_tokens_to_compute = request_real.num_computed_tokens + scheduler_output.num_scheduled_tokens[req_id]
        previous_tracker = self._request_trackers.get(req_id)
        store_hit_tokens = self._pop_store_hit_tokens(req_id)
        resume_tokens = store_hit_tokens
        if resume_tokens is None:
            resume_tokens = request_real.num_computed_tokens
            if load_spec is not None and load_spec.can_load:
                resume_tokens = max(resume_tokens, load_spec.kvpool_cached_tokens)
        request_tracker = RequestTracker(
            req_id=req_id,
            session_id=getattr(request_real, "session_id", None),
            token_len=num_tokens_to_compute,
            allocated_block_ids_by_group=new_block_ids_by_group,
            num_saved_tokens=0,
            token_ids=(request_real.all_token_ids[:num_tokens_to_compute].copy() if self.enable_kv_events else None),
            num_prompt_tokens=len(request_real.prompt_token_ids),
            prefill_end_tokens=len(request_real.all_token_ids),
            block_gvas=(previous_tracker.block_gvas.copy() if previous_tracker else []),
            gva_block_offset=(previous_tracker.gva_block_offset if previous_tracker else 0),
            num_mamba_speculative_blocks_by_group=self.num_mamba_speculative_blocks_by_group,
            block_sizes=self.grouped_block_size,
            last_boundary_state_tokens=resume_tokens,
        )
        self._request_trackers[req_id] = request_tracker
        return self._build_req_meta(
            request_tracker,
            request_real,
            load_spec,
            list(request_real.all_token_ids),
            force_skip_save,
        )

    def _process_running_cached_request(
        self,
        new_block_ids,
        req_id: str,
        i: int,
        cached_reqs,
        scheduler_output: SchedulerOutput,
        force_skip_save: bool,
    ) -> ReqMeta | None:
        # Reused buffers must save every step; otherwise only explicit
        # save_decode_cache keeps Decode increments.
        req_tuple = self._unfinished_requests.get(req_id)
        num_computed_tokens = cached_reqs.num_computed_tokens[i]
        request_tracker = self._request_trackers.get(req_id)
        if request_tracker is None:
            raise ValueError(f"Request {req_id} is not in _request_trackers, but it is scheduled to be cached")
        prefill_end_tokens = request_tracker.prefill_end_tokens or request_tracker.num_prompt_tokens or 0
        is_decoding = num_computed_tokens >= prefill_end_tokens
        if is_decoding and not self.save_decode_cache and not self.layerwise_offload:
            return None
        num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
        if req_tuple:
            request = req_tuple[0]
            # The scheduler rolls this back when speculative tokens are rejected.
            num_current_tokens = request.num_computed_tokens
            target_token_len = self.get_running_target_token_len(request, num_new_tokens)
            if request_tracker.token_ids is not None:
                # Include any prefill tokens skipped by the no-allocation fast path.
                start = num_current_tokens if is_decoding else len(request_tracker.token_ids)
                request_tracker.token_ids.extend(request.all_token_ids[start:target_token_len])
            request_tracker.token_len = target_token_len
        else:
            raise ValueError(f"Request {req_id} is not in _unfinished_requests, but it is scheduled to be cached")
        if new_block_ids is not None:
            request_tracker.update(new_block_ids, request.num_computed_tokens)
        self._sync_swa_block_ids(request_tracker)
        load_spec = self._running_load_spec(request_tracker, num_current_tokens)
        # A consumer skips Prefill writes, including KV received over PD.
        # Its first Decode save may restore missing Prefill ancestors in the pool.
        skip_save = force_skip_save and not (is_decoding and self.save_decode_cache)
        meta = self._build_req_meta(
            request_tracker,
            request,
            load_spec,
            request.prompt_token_ids,
            skip_save,
        )
        if meta is not None:
            meta.computed_prefix_tokens = num_current_tokens
        return meta

    def _sync_swa_block_ids(self, tracker: RequestTracker) -> None:
        """Use the current request table rather than retained SWA block IDs."""
        if not self.swa_group_ids:
            return
        assert self._kv_cache_manager is not None
        current_ids = self._kv_cache_manager.get_block_ids(tracker.req_id)
        for group_id in self.swa_group_ids:
            if group_id < len(current_ids) and group_id < len(tracker.allocated_block_ids_by_group):
                tracker.allocated_block_ids_by_group[group_id][:] = current_ids[group_id]

    def _process_async_load_request(
        self,
        request_id: str,
        request: Request,
        block_ids: list[list[int]],
    ) -> ReqMeta | None:
        load_spec = self.load_specs.pop(request_id, None)
        if not load_spec:
            return None
        store_hit_tokens = self._pop_store_hit_tokens(request_id)
        resume_tokens = (
            store_hit_tokens if store_hit_tokens is not None else load_spec.kvpool_cached_tokens
        )
        num_tokens_to_compute = load_spec.kvpool_cached_tokens
        if (
            not self._uses_bounded_lookup
            and (num_tokens_to_compute % self._block_size != 0)
            and (num_tokens_to_compute == len(request.prompt_token_ids) - 1)
        ):
            num_tokens_to_compute = num_tokens_to_compute + 1
        previous_tracker = self._request_trackers.get(request_id)
        request_tracker = RequestTracker(
            req_id=request_id,
            session_id=getattr(request, "session_id", None),
            token_len=num_tokens_to_compute,
            allocated_block_ids_by_group=block_ids,
            num_saved_tokens=0,
            num_prompt_tokens=len(request.prompt_token_ids),
            prefill_end_tokens=len(request.prompt_token_ids),
            block_gvas=(previous_tracker.block_gvas.copy() if previous_tracker else []),
            gva_block_offset=(previous_tracker.gva_block_offset if previous_tracker else 0),
            num_mamba_speculative_blocks_by_group=self.num_mamba_speculative_blocks_by_group,
            block_sizes=self.grouped_block_size,
            last_boundary_state_tokens=resume_tokens,
        )
        self._request_trackers[request_id] = request_tracker
        return ReqMeta.from_request_tracker(
            request_tracker,
            self.cache_transfer_granularity,
            load_spec=load_spec,
            # This path only dispatches an in-flight load; the request is not
            # scheduled, so Core cannot expose a block table for a save job.
            skip_save=True,
            block_hashes=request.block_hashes,
            discard_partial_chunks=self._discard_partial_chunks,
            original_block_size=self.original_block_size,
            hash_block_size=self.hash_block_size,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput, *, writeback_starts: dict[str, int] | None = None
    ) -> AscendConnectorMetadata:
        """Attach the connector metadata to the request object.

        This function should NOT modify other fields in the scheduler_output
        except the `kv_connector_metadata` field.
        Also, calling this function will reset the state of the connector.
        """
        force_skip_save = self.kv_role == "kv_consumer"

        cancelled_load_req_ids = set()
        for finished_req_id in scheduler_output.finished_req_ids:
            load_spec = self.load_specs.pop(finished_req_id, None)
            if load_spec is not None and load_spec.can_load and finished_req_id in self._async_loading_req_ids:
                # Core is waiting for receive completion once it hands us the
                # destination pages. A spec still present here was never sent.
                cancelled_load_req_ids.add(finished_req_id)
            self._pop_store_hit_tokens(finished_req_id)
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._preempted_req_ids.discard(finished_req_id)

        for req_id in scheduler_output.preempted_req_ids:
            self._preempted_req_ids.add(req_id)
            self._pop_store_hit_tokens(req_id)
            self._request_trackers.pop(req_id, None)
            # Preserve new allocations, including loads not yet scheduled for compute.
            if req_id not in self._newly_allocated_req_ids:
                self._unfinished_requests.pop(req_id, None)
                self._async_loading_req_ids.discard(req_id)
        self._newly_allocated_req_ids.clear()

        meta = AscendConnectorMetadata(
            scheduler_output.preempted_req_ids,
            self._async_loading_req_ids.copy(),
            cancelled_load_req_ids=cancelled_load_req_ids,
        )

        writeback_starts = writeback_starts or {}
        for request in scheduler_output.scheduled_new_reqs:
            req_meta = self._process_new_request(
                request, scheduler_output, force_skip_save, writeback_starts.get(request.req_id, 0)
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        if self.can_put:
            for i, req_id in enumerate(cached_reqs.req_ids):
                new_block_ids = cached_reqs.new_block_ids[i]
                # A decode block is normally allocated before the step that
                # fills it. Decode offload must therefore inspect boundary
                # steps even when this tick allocated no new block.
                if (
                    not new_block_ids
                    and not self.tp_mismatch
                    and not self.shared_pool_enabled
                    and not self.layerwise_offload
                    and not self.save_decode_cache
                    and not self.enable_partial_hash_hits
                ):
                    # The final prefill chunk can fill an already allocated block.
                    tracker = self._request_trackers.get(req_id)
                    if tracker is None:
                        continue
                    prefill_end = tracker.prefill_end_tokens or tracker.num_prompt_tokens or 0
                    computed = cached_reqs.num_computed_tokens[i]
                    if (
                        computed >= prefill_end
                        or computed + scheduler_output.num_scheduled_tokens[req_id] != prefill_end
                    ):
                        continue
                if req_id in self._preempted_req_ids:
                    if not new_block_ids:
                        continue
                    req_meta = self._process_preempted_cached_request(
                        new_block_ids,
                        req_id,
                        i,
                        cached_reqs,
                        scheduler_output,
                        force_skip_save,
                    )
                else:
                    req_meta = self._process_running_cached_request(
                        new_block_ids,
                        req_id,
                        i,
                        cached_reqs,
                        scheduler_output,
                        force_skip_save,
                    )
                if req_meta is not None:
                    meta.add_request(req_meta)

        if self._unfinished_requests:
            # Index unfinished IDs instead of copying a potentially large decode
            # batch. Keep the original dictionary order when processing them.
            unscheduled_request_ids = set(self._unfinished_requests)
            unscheduled_request_ids.difference_update(req.req_id for req in scheduler_output.scheduled_new_reqs)
            if len(unscheduled_request_ids) == 1:
                # A single membership check needs no index of cached IDs.
                request_id = next(iter(unscheduled_request_ids))
                if request_id in cached_reqs.req_ids:
                    unscheduled_request_ids.clear()
            elif unscheduled_request_ids:
                if len(unscheduled_request_ids) >= len(cached_reqs.req_ids):
                    unscheduled_request_ids.difference_update(cached_reqs.req_ids)
                else:
                    # Sparse lookups can finish once all unfinished IDs match.
                    unscheduled_request_ids.difference_update(unscheduled_request_ids.intersection(cached_reqs.req_ids))
            for request_id, (request, block_ids) in self._unfinished_requests.items():
                if request_id in unscheduled_request_ids:
                    req_meta = self._process_async_load_request(request_id, request, block_ids)
                    if req_meta is not None:
                        meta.add_request(req_meta)

        # Layerwise transfer uses the request tracker's block tables. Only
        # bulk transfer can consume and pin Core's standalone checkpoints.
        if self.use_layerwise:
            return meta

        state = getattr(scheduler_output, "kv_connector_block_state", None)
        if state is not None and state.boundary_state_offloads and self.can_put:
            self._handle_boundary_state_offloads(state.boundary_state_offloads, meta)
        self._apply_current_save_block_ids(meta, scheduler_output)
        # Finish-time sources were pinned before request cleanup and do not
        # require a current block table.
        for req_meta in self._finished_partial_tail_metas.values():
            meta.add_request(req_meta)
        self._finished_partial_tail_metas.clear()
        for req_meta in meta.requests:
            self.retain_blocks_for_save(req_meta)
        return meta

    def _handle_boundary_state_offloads(
        self, offloads: dict[str, list[tuple[int, int, int]]], meta: AscendConnectorMetadata
    ) -> None:
        """Attach Core's exact checkpoint sources, creating boundary-only jobs as needed."""
        coord = self.cache_coordinator
        assert coord is not None
        save_metas = {req.req_id: req for req in meta.requests if req.can_save}
        for req_id, entries in offloads.items():
            tracker = self._request_trackers.get(req_id)
            request = self._unfinished_requests.get(req_id)
            if tracker is None or request is None or not self.can_put:
                continue
            by_boundary: dict[int, list[BoundaryPut]] = {}
            for group, block, boundary in entries:
                if (
                    group in coord.mamba_group_ids
                    and block != NULL_BLOCK_ID
                    and boundary <= (tracker.prefill_end_tokens or tracker.num_prompt_tokens or 0)
                ):
                    by_boundary.setdefault(boundary, []).append(
                        BoundaryPut(group, block, boundary)
                    )
            accepted: list[BoundaryPut] = []
            for boundary in sorted(by_boundary):
                if not self._boundary_state_crosses_stride(
                    getattr(tracker, "last_boundary_state_tokens", 0), boundary
                ):
                    continue
                accepted.extend(by_boundary[boundary])
                tracker.last_boundary_state_tokens = max(
                    getattr(tracker, "last_boundary_state_tokens", 0), boundary
                )
            if not accepted:
                continue
            req_meta = save_metas.get(req_id)
            if req_meta is None:
                req_meta = ReqMeta(
                    req_id=req_id,
                    # Boundary-only jobs still belong to one conversation, so
                    # keep the original request's session for placement.
                    session_id=getattr(request[0], "session_id", None),
                    token_len_chunk=0,
                    can_save=True,
                    block_hashes=list(request[0].block_hashes),
                    num_prompt_tokens=tracker.num_prompt_tokens,
                    completed_token_len=tracker.token_len,
                )
                meta.add_request(req_meta)
                save_metas[req_id] = req_meta
            req_meta.boundary_puts = accepted

    def _apply_current_save_block_ids(self, meta: AscendConnectorMetadata, output: SchedulerOutput) -> None:
        """Replace tracker mirrors with Core's current tables for save jobs."""
        save_metas = [req for req in meta.requests if req.can_save]
        if not save_metas:
            return
        state = output.kv_connector_block_state
        assert state is not None, "Current block tables are required for AscendStore jobs"
        for req_meta in save_metas:
            block_ids = state.get_block_ids(req_meta.req_id)
            assert block_ids is not None, f"Missing Core save block table: {req_meta.req_id}"
            req_meta.block_ids_by_group = [list(group) for group in block_ids]

    def retain_blocks_for_save(self, req_meta: ReqMeta) -> None:
        """Bulk transfers override this hook to retain their save sources."""
        return None

    def has_pending_push_work(self) -> bool:
        return False

    def has_pending_block_frees(self) -> bool:
        return False

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """Update requests whose external loads have finished."""
        if connector_output.finished_recving:
            self._async_loading_req_ids.difference_update(connector_output.finished_recving)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release request ownership; bulk save events hold their own block references."""
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release request ownership across all groups."""
        return False, None

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        self._block_pool = gpu_block_pool

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        self._kv_cache_manager = kv_cache_manager

    def reset_store(self) -> bool:
        """Drain the send queue and ``remove_all`` when no in-flight blocks are held."""
        stale_ids = bool(self._async_loading_req_ids)
        # True when any block besides the null block is still held.
        if self._block_pool is None:
            blocks_still_referenced = True
        else:
            used = self._block_pool.num_gpu_blocks - self._block_pool.get_num_free_blocks()
            blocks_still_referenced = used != 1
        if stale_ids and blocks_still_referenced:
            logger.error(
                "AscendStore reset_store refused; blocks still referenced loading_req_ids=%s",
                self._async_loading_req_ids,
            )
            return False
        if stale_ids:
            self._async_loading_req_ids.clear()

        if self.client is None:
            self.client = LookupKeyClient(self.vllm_config)
        try:
            ok = self.client.reset()
            if ok:
                logger.info("AscendStore reset via remove_all succeeded.")
            else:
                logger.warning("AscendStore reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("AscendStore reset_store RPC failed: %s", e)
            return False


class KVPoolScheduler(BaseKVPoolScheduler):
    """Scheduler for whole-block KV pool transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        self._failed_external_load_req_ids: set[str] = set()
        self._in_flight_save_blocks = InFlightSaveBlockTracker(
            vllm_config.parallel_config.world_size, self.swa_group_ids
        )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if connector_output.failed_recving and has_hisparse_cache_layout(self.kv_cache_config):
            for request_id in self._async_loading_req_ids & connector_output.failed_recving:
                request_and_blocks = self._unfinished_requests.get(request_id)
                if request_and_blocks is not None and not request_and_blocks[0].is_finished():
                    self._failed_external_load_req_ids.add(request_id)
        super().update_connector_output(connector_output)
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, AscendStoreKVConnectorWorkerMetadata) and self._block_pool is not None:
            self._in_flight_save_blocks.complete(meta.completed_events, self._block_pool)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._failed_external_load_req_ids.discard(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def has_pending_push_work(self) -> bool:
        return self._in_flight_save_blocks.has_pending_work()

    def has_pending_block_frees(self) -> bool:
        return self._block_pool is not None and self._in_flight_save_blocks.has_pending_block_frees(self._block_pool)

    def reset_store(self) -> bool:
        tracker = self._in_flight_save_blocks
        if tracker.has_tracked_blocks():
            logger.error(
                "AscendStore reset_store refused; in-flight saves still track sending_events=%s sending_blocks=%s",
                list(tracker.sending_events),
                list(tracker.sending_blocks),
            )
            return False
        return super().reset_store()

    def retain_blocks_for_save(self, req_meta: ReqMeta) -> None:
        """Retain checkpoint sources and live SWA blocks for the bulk save."""
        if req_meta.can_save and req_meta.event_id is None and self.cache_coordinator is not None:
            if tail := self._partial_tail_non_mamba_puts(req_meta):
                req_meta.boundary_puts = [*tail, *(req_meta.boundary_puts or [])]
        self._in_flight_save_blocks.retain(
            req_meta,
            self._block_pool,
        )

    def _partial_tail_non_mamba_puts(self, req_meta: ReqMeta) -> list[BoundaryPut]:
        """Locate the non-Mamba blocks a partial-tail save publishes.

        A later request resumes at the prompt's Mamba checkpoint (``boundary``)
        only if both pieces of KV are stored:

        - Mamba groups: the state at ``boundary``, handed off by Core as a
          boundary put of its own, so Mamba groups are not listed here.
        - Other groups: the KV from the last LCM-aligned normal save up to
          ``boundary`` plus the group's EAGLE proof margin (``proof_end``).
          Each block is keyed by the hash at its end, clipped to ``proof_end``.

        Groups whose proof is not computed yet are omitted. For example, with
        LCM 16, blocks of 4 tokens, and a checkpoint at 44, the full-attention
        blocks are 8-10, keyed at 36, 40 and 44.

        A Mamba state handed off at any other position, i.e. a shared-prefix
        junction (``--enable-mamba-shared-prefix-checkpoint``), adds no puts here.
        """
        coord = self.cache_coordinator
        assert coord is not None
        mamba_tails = [
            put.num_tokens
            for put in req_meta.boundary_puts or []
            if put.group_id in coord.mamba_group_ids and put.num_tokens % self.grouped_block_size[put.group_id]
        ]
        # The tail is due on the save that first covers the prompt, or when Mamba
        # hands off its checkpoint state.
        if not mamba_tails and not req_meta.publish_partial_tail:
            return []
        prompt_tokens = req_meta.num_prompt_tokens
        completed = req_meta.completed_token_len
        assert prompt_tokens is not None and completed is not None
        hash_block_size = coord.hash_block_size
        # Core drops the Mamba checkpoint whenever EAGLE block drop is on,
        # whichever groups carry the eagle flag.
        boundary = get_reusable_prefix_length(prompt_tokens, coord.num_hash_lookahead_tokens, hash_block_size)
        # Any other sub-block Mamba hand-off is a shared-prefix junction. Its
        # attention KV, EAGLE proof included, ends on an attention block end no
        # later than this checkpoint's proof, so normal and prompt-tail saves
        # store it.
        if not req_meta.publish_partial_tail and boundary not in mamba_tails:
            return []
        num_hashes = len(req_meta.block_hashes)
        if boundary == 0 or boundary // hash_block_size > num_hashes:
            return []
        start = boundary // coord.lcm_block_size * coord.lcm_block_size
        puts: list[BoundaryPut] = []
        # Ascend keeps original group IDs; exclude non-cacheable groups here
        # rather than renumbering the block tables as Mooncake Store does.
        for group_id in self.cacheable_group_ids:
            if group_id in coord.mamba_group_ids:
                continue
            proof_end = boundary + coord.eagle_proof_margin_by_group.get(group_id, 0)
            if proof_end > completed or proof_end // hash_block_size > num_hashes:
                continue
            block_size = self.grouped_block_size[group_id]
            group_blocks = req_meta.block_ids_by_group[group_id]
            for block_idx in range(start // block_size, cdiv(proof_end, block_size)):
                if block_idx >= len(group_blocks):
                    break
                block_id = group_blocks[block_idx]
                if block_id == NULL_BLOCK_ID:
                    continue
                num_tokens = min((block_idx + 1) * block_size, proof_end)
                puts.append(BoundaryPut(group_id, block_id, num_tokens))
        return puts

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Queue and pin a finish-time tail for the next connector step."""
        if not self.can_put or not partial_tail_offloads:
            return False
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None or not any(block_ids):
            return False
        boundaries = {boundary for _, _, boundary in partial_tail_offloads}
        if len(boundaries) != 1:
            raise ValueError("Partial-tail offloads for one request must share a boundary")
        boundary_tokens = next(iter(boundaries))
        assert tracker.prefill_end_tokens is not None
        if boundary_tokens > tracker.prefill_end_tokens:
            return False
        if not self._boundary_state_crosses_stride(
            getattr(tracker, "last_boundary_state_tokens", 0), boundary_tokens
        ):
            return False

        coord = self.cache_coordinator
        assert coord is not None
        mamba_puts: list[BoundaryPut] = []
        for group_id, block_id, boundary in partial_tail_offloads:
            # Ascend retains Core's group IDs instead of remapping Store groups.
            if group_id not in coord.mamba_group_ids:
                return False
            if block_id == NULL_BLOCK_ID:
                return False
            mamba_puts.append(BoundaryPut(group_id, block_id, boundary))
        tracker.last_boundary_state_tokens = max(
            getattr(tracker, "last_boundary_state_tokens", 0), boundary_tokens
        )
        req_meta = ReqMeta(
            req_id=request.request_id,
            session_id=getattr(request, "session_id", None),
            token_len_chunk=0,
            can_save=True,
            block_ids_by_group=[list(group) for group in block_ids],
            block_hashes=list(request.block_hashes),
            num_prompt_tokens=request.num_prompt_tokens,
            completed_token_len=request.num_computed_tokens,
            boundary_puts=mamba_puts,
        )
        req_meta.boundary_puts = [*self._partial_tail_non_mamba_puts(req_meta), *mamba_puts]
        assert request.request_id not in self._finished_partial_tail_metas
        # This job has no normal save range. Pin only its exact boundary sources.
        self._in_flight_save_blocks.retain(req_meta, self._block_pool)
        self._finished_partial_tail_metas[request.request_id] = req_meta
        # The store job owns exact block refs, so request cleanup need not wait.
        return False

    @cached_property
    def _lookup_prefixes(self) -> dict[int, list[str]] | None:
        """Build the physical key prefixes once, using the same rank layout as the writers."""
        if self.shared_pool_enabled or self.backend_name not in ("mooncake", "memcache"):
            return None
        if has_hisparse_cache_layout(self.kv_cache_config):
            # Only workers have the tensor block strides used in HiSparse keys.
            return None
        owners = get_pp_group_owner_stages(self.kv_cache_config, self.pp_size)
        if self.pp_size > 1 and not all(group in owners for group in self.cacheable_group_ids):
            # Older configurations only expose PP ownership to workers.
            return None
        kvpp = self.kvpp_size > 1
        namespace = build_pool_key_namespace(
            self.vllm_config, self.kv_cache_config, self.dcp_size, self.cache_transfer_granularity
        )
        prefixes = {}
        for group in self.cacheable_group_ids:
            if group in self.sharded_mamba_group_ids:
                mode = KeyHeadMode.TP_PCP_IDX
            elif group in self._align_groups:
                mode = KeyHeadMode.TP_RANK
            else:
                mode = KeyHeadMode.PCP_TP_IDX if kvpp else KeyHeadMode.TP_STEP
            if self.tp_mismatch:
                ranks = [(head, dcp) for dcp in range(self.dcp_size) for head in range(self.effective_tp_size)]
            else:
                ranks = group_lookup_key_coordinates(mode, self.tp_size, self.pcp_size, self.dcp_size, self.put_step)
            family = get_group_cache_family(self.kv_cache_group_families, group)
            prefixes[group] = [
                PoolKey(KeyMetadata(namespace, head, dcp, stage, group, cache_family=family), "").to_string()
                for stage in owners.get(group, (0,))
                for head, dcp in ranks
            ]
        return prefixes

    def _query_blocks(self, group_id: int, hashes: Sequence[BlockHash | str]) -> list[bool]:
        assert self._lookup_prefixes is not None
        prefixes = self._lookup_prefixes[group_id]
        keys = [prefix + digest for digest in map(block_hash_to_str, hashes) for prefix in prefixes]
        hits = [False] * len(hashes)
        for index in iter_present_lookup_candidates(self.store_scheduler, keys, [len(prefixes)] * len(hashes)):
            hits[index] = True
        return hits

    def _lookup_store(self, request: Request, token_len: int, num_computed_tokens: int) -> StoreLookupResult:
        coordinator = self.cache_coordinator
        if coordinator is None:
            hit, _, _ = self._query_contiguous_group_hits(request, token_len, [self._block_size], 0)[0]
            return StoreLookupResult(self._floor_to_cache_transfer_granularity(hit))
        if coordinator.enable_partial_hash_hits:
            assert self._lookup_prefixes is not None
            return lookup_partial_hashes(
                coordinator,
                request.block_hashes,
                token_len,
                num_computed_tokens,
                self._lookup_prefixes,
                self.store_scheduler,
                self.kv_role,
            )
        return StoreLookupResult(self._lookup_with_coordinator(request, token_len, num_computed_tokens))

    def _lookup_external_hit_tokens(
        self, request: Request, num_computed_tokens: int, reuse_limit: int | None = None
    ) -> StoreLookupResult | None:
        # Core may reschedule the request with zero computed tokens after an
        # import failure. A key can still be visible to lookup while GET fails.
        if request.request_id in self._failed_external_load_req_ids:
            return None
        num_prompt_tokens = len(request.prompt_token_ids)
        if self.enable_partial_hash_hits:
            # The coordinator reserves lookahead from the original prompt length.
            token_len = num_prompt_tokens
        else:
            token_len = self._max_pool_prefix_tokens(num_prompt_tokens)
            if reuse_limit is None and len(self.cacheable_group_ids) != len(self.original_block_size):
                # Private compressor state is rebuilt from a whole token page.
                token_len = self._floor_to_cache_transfer_granularity(min(token_len, max(num_prompt_tokens - 1, 0)))
            elif self._discard_partial_chunks or self.num_hash_lookahead_tokens:
                token_len = self._floor_to_cache_transfer_granularity(token_len)
        if reuse_limit is not None:
            token_len = min(token_len, reuse_limit)
        if token_len < self.cache_transfer_granularity or num_computed_tokens >= token_len:
            return None
        if self._lookup_prefixes is not None:
            try:
                return self._lookup_store(request, token_len, num_computed_tokens)
            except Exception:
                logger.exception("KV pool scheduler lookup failed for request %s", request.request_id)
                return StoreLookupResult(0)
        if self.client is None or self.client.closed:
            self.client = LookupKeyClient(self.vllm_config)
        kwargs = {}
        if self.shared_mtp_lookahead is not None:
            kwargs["draft_suffixes"] = draft_key_suffixes(request, self.hash_block_size, self.shared_mtp_lookahead)
        return self.client.lookup(
            token_len,
            request.block_hashes,
            self.kv_cache_group_ids,
            hbm_hit_tokens=num_computed_tokens,
            **kwargs,
        )
