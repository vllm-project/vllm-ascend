import math
from abc import ABC, abstractmethod
from typing import Any

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import (
    RSWASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_cache_transfer_granularity,
    infer_cacheable_group_ids,
    infer_group_block_sizes,
    infer_group_cache_families,
    infer_tp_mismatch_info,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import has_hisparse_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyClient
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    LoadSpec,
    ReqMeta,
    StoreLookupResult,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import (
    RequestTracker,
    normalize_block_ids_by_group,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_key_suffixes, transfers_mtp_cache
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
    DEFAULT_MAX_IN_FLIGHT_SAVE_JOBS,
    is_mooncake_shared_pool,
    maybe_enable_dense_mamba_retention,
)
from vllm_ascend.utils import vllm_version_is


def _new_req_prefill_tokens(request: NewRequestData) -> list[int]:
    """Return the complete range re-prefilled by a scheduled-new request."""
    if request.prefill_token_ids is not None:
        return request.prefill_token_ids
    assert request.prompt_token_ids is not None
    return request.prompt_token_ids


if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position
else:
    from vllm.v1.kv_cache_interface import get_reusable_prefix_length


class BaseKVPoolScheduler(ABC):
    """Shared request tracking, metadata, and cache lifecycle for pool schedulers."""

    shared_pool_enabled = False
    shared_mtp_lookahead: int | None = None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        self.vllm_config = vllm_config
        if transfers_mtp_cache(vllm_config):
            self.shared_mtp_lookahead = vllm_config.num_prefill_lookahead_tokens
        self.use_layerwise = use_layerwise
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
        kv_cache_groups = kv_cache_config.kv_cache_groups if kv_cache_config is not None else None
        self.use_hybrid = self._use_hybrid(vllm_config, kv_cache_groups)
        self.kv_cache_group_ids = (
            list(range(len(kv_cache_config.kv_cache_groups)))
            if kv_cache_config is not None and self.use_hybrid
            else [0]
        )
        self.kv_cache_group_families = infer_group_cache_families(kv_cache_groups, self.compress_ratios, self.hf_config)
        self.num_mamba_speculative_blocks_by_group = self._infer_mamba_groups()
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.enable_lookup = extra_config.get("enable_lookup", self.kv_role != "kv_consumer")
        self.load_async = vllm_config.kv_transfer_config.kv_connector_extra_config.get("load_async", False)
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = bool(kv_event_config and kv_event_config.enable_kv_cache_events)
        self.retention_interval = vllm_config.cache_config.prefix_cache_retention_interval
        self.save_decode_cache = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "save_decode_cache", False
        )
        self.can_put = self.kv_role in ("kv_producer", "kv_both") or self.save_decode_cache
        # Bulk Mooncake shared-pool decode-history reuse requires dense Mamba
        # checkpoint retention so full decode pages publish boundary offloads.
        if maybe_enable_dense_mamba_retention(vllm_config, kv_cache_config) and self.retention_interval == 0:
            self.retention_interval = None
        # request_id -> (vllm cached tokes, kvpool cached tokens)
        self.load_specs: dict[str, LoadSpec] = {}
        self.pcp_size = getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
        self.dcp_size = getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1)

        speculative_config = getattr(vllm_config, "speculative_config", None)
        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        self.use_eagle = False
        self.use_eagle_block_drop = False
        if vllm_version_is("0.34.0"):
            use_eagle_fn = getattr(speculative_config, "use_eagle", None)
            self.use_eagle = use_eagle_fn() is True if callable(use_eagle_fn) else False
            use_eagle_block_drop_fn = getattr(speculative_config, "use_eagle_block_drop", None)
            self.use_eagle_block_drop = (
                use_eagle_block_drop_fn() is True if callable(use_eagle_block_drop_fn) else False
            )
        self.original_block_size = infer_group_block_sizes(vllm_config.cache_config.block_size, kv_cache_groups)
        self.cacheable_group_ids = infer_cacheable_group_ids(kv_cache_groups)
        if self.shared_groups is not None:
            self.cacheable_group_ids = self.shared_groups["prefix_groups"]
        self.swa_group_ids: set[int] = set()
        if kv_cache_groups is not None:
            for group_id in self.cacheable_group_ids:
                layout = get_group_layout(kv_cache_groups[group_id])
                specs = layout.kv_cache_specs.values() if isinstance(layout, UniformTypeKVCacheSpecs) else (layout,)
                if any(isinstance(spec, (SlidingWindowSpec, RSWASpec)) for spec in specs):
                    self.swa_group_ids.add(group_id)
        self.grouped_block_size = infer_group_block_sizes(
            vllm_config.cache_config.block_size, kv_cache_groups, dcp_size=self.dcp_size
        )
        assert kv_cache_config is not None, "AscendStore requires Core's resolved KV cache configuration"
        self.hash_block_size = kv_cache_config.hash_block_size
        for group_id in self.cacheable_group_ids:
            group_block_size = self.grouped_block_size[group_id]
            assert group_block_size % self.hash_block_size == 0, "block_size must be divisible by hash_block_size"
        self._block_size = self.grouped_block_size[0]
        self.lcm_block_size = math.lcm(*(self.grouped_block_size[i] for i in self.cacheable_group_ids))
        # Layerwise and HiSparse external transfers use complete pages.
        self.enable_partial_hash_hits = (
            not use_layerwise
            and (self.shared_groups is None or self.backend_name == "mooncake")
            and not has_hisparse_cache_layout(kv_cache_config)
            and kv_cache_config.cache_hit_alignment_tokens < self.lcm_block_size
        )
        self.cache_transfer_granularity = infer_cache_transfer_granularity(
            self.grouped_block_size, self.lcm_block_size, self.cacheable_group_ids
        )
        self.cache_coordinator = self._build_cache_coordinator()
        # request_id -> full_token_ids
        self._request_trackers: dict[str, RequestTracker] = {}
        self._finished_partial_tail_metas: dict[Any, ReqMeta] = {}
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

        use_mla = getattr(vllm_config.model_config, "use_mla", False)
        tp_mismatch_info = infer_tp_mismatch_info(
            self.kv_role,
            vllm_config.kv_transfer_config.kv_connector_extra_config,
            getattr(vllm_config.parallel_config, "tensor_parallel_size", 1),
            vllm_config.model_config.get_total_num_kv_heads(),
            use_mla if isinstance(use_mla, bool) else False,
            use_hybrid=self.use_hybrid,
        )
        self.tp_mismatch = tp_mismatch_info.enabled
        self.shared_pool_enabled = "store_tp_size" in extra_config

        if backend_class is None:
            raise ValueError(f"Unsupported KV pool backend: {self.backend_name}")
        self.store_scheduler = backend_class.create_scheduler_client(vllm_config.parallel_config)

        model_config = vllm_config.model_config
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = (vllm_config.parallel_config.rank // self.tp_size) % self.pp_size
        # Global layer offset for layerwise pool keys under PP (matches the
        # pool worker's pp_layer_offset).
        self.pp_layer_offset = 0
        try:
            start, _ = vllm_config.model_config.get_layers_start_end_indices(vllm_config.parallel_config)
            self.pp_layer_offset = start
        except AttributeError:
            self.pp_layer_offset = 0
        except Exception:
            self.pp_layer_offset = 0
        self.use_mla = False
        if hasattr(model_config, "use_mla") and isinstance(model_config.use_mla, bool) and model_config.use_mla:
            self.use_mla = True
        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()
        if self.num_kv_head < self.tp_size:
            self.put_step = self.tp_size // self.num_kv_head
        else:
            self.put_step = 1
        self.num_layers = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
        self.model_name = model_config.model.split("/")[-1]

        self.client: LookupKeyClient | None = None

    def _is_mooncake_shared_pool(self) -> bool:
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is not None and getattr(vllm_config, "kv_transfer_config", None) is not None:
            return is_mooncake_shared_pool(vllm_config)
        return (
            getattr(self, "shared_pool_enabled", False)
            and getattr(self, "backend_name", "") == "mooncake"
            and not getattr(self, "use_layerwise", False)
            and getattr(self, "load_async", False) is True
        )

    def _save_backpressured(self, pending_new_saves: int = 0) -> bool:
        return False

    def _use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: list[Any] | None) -> bool:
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

    def _build_cache_coordinator(self) -> AscendStoreCoordinator | None:
        """Build the hybrid cache-hit/mask coordinator (mirrors the worker)."""
        if self.kv_cache_config is None or not self.use_hybrid:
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

    def _infer_mamba_groups(self) -> dict[int, int]:
        """Validate Mamba cache modes and return hybrid group scratch counts."""
        if self.kv_cache_config is None:
            return {}

        num_mamba_speculative_blocks_by_group: dict[int, int] = {}
        for group_id, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            kv_cache_spec = get_group_layout(kv_cache_group)
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
            if not isinstance(kv_cache_spec, MambaSpec):
                continue
            if getattr(kv_cache_spec, "mamba_cache_mode", None) != "align":
                if not vllm_version_is("0.34.0"):
                    raise NotImplementedError(
                        "AscendStore requires prefix caching for Mamba layers. Start vLLM with --enable-prefix-caching."
                    )
                raise NotImplementedError(
                    "AscendStore hybrid linear-attention support currently requires mamba_cache_mode='align'."
                )
            if self.use_hybrid:
                num_mamba_speculative_blocks_by_group[group_id] = kv_cache_spec.num_speculative_blocks
        return num_mamba_speculative_blocks_by_group

    def _max_pool_prefix_tokens(self, num_prompt_tokens: int) -> int:
        # The lookup may read the final complete stored page and reuse a
        # partial prefix. Reserve the final logit token after the page is found.
        return max(0, num_prompt_tokens - self.vllm_config.num_hash_lookahead_tokens)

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

        lookup_result = self._lookup_external_hit_tokens(request, num_computed_tokens)
        return self._finalize_external_lookup(request, num_computed_tokens, lookup_result)

    def _finalize_external_lookup(
        self,
        request: Request,
        num_computed_tokens: int,
        lookup_result: StoreLookupResult | None,
    ) -> tuple[int, bool]:
        if lookup_result is None or not lookup_result.hit_length:
            return 0, False
        num_external_hit_tokens = lookup_result.hit_length

        store_skip_tokens = num_external_hit_tokens
        if self.use_eagle and not self.enable_partial_hash_hits and not self.num_hash_lookahead_tokens:
            # Keep the draft model's recomputation zone intact: the
            # generation-point hidden states must be freshly computed, and the
            # local prefix-cache path already drops its trailing block
            # (drop_eagle_block). Only trim the external hit when it reaches
            # into the prompt's final granularity block, so that (local +
            # external) never covers the last block whose KV the engine will
            # rewrite during MTP draft/verify steps. Partial hits that stop on
            # an interior block boundary carry a valid mamba state snapshot
            # at that boundary and can be loaded as-is.
            # The final granularity block starts at the lcm-aligned boundary
            # containing the last token; num_tokens - lcm_block_size equals
            # that boundary only for lcm-aligned prompts and over-trims
            # unaligned prompts whose hit stops exactly on the boundary.
            final_block_start = (request.num_tokens - 1) // self.lcm_block_size * self.lcm_block_size
            hit_reaches_final_block = num_external_hit_tokens > final_block_start
            if hit_reaches_final_block:
                num_external_hit_tokens = max(
                    num_computed_tokens,
                    num_external_hit_tokens - self.lcm_block_size,
                )
        if num_external_hit_tokens == request.num_tokens:
            num_external_hit_tokens -= 1
        if len(self.cacheable_group_ids) != len(self.original_block_size) and not self._is_mooncake_shared_pool():
            # Private compressor state is rebuilt locally. Recompute the last
            # whole token page rather than resume inside a compressed block.
            # Mooncake shared-pool lookup already validates alignment and exact
            # recurrent-state existence on the worker.
            num_external_hit_tokens = self._floor_to_cache_transfer_granularity(num_external_hit_tokens)

        if num_external_hit_tokens < num_computed_tokens:
            need_to_allocate = 0
        else:
            need_to_allocate = num_external_hit_tokens - num_computed_tokens

        logger.info(
            "Reqid: %s, Total tokens %d, kvpool hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        process_hit_without_alloc = self._process_hit_without_alloc(store_skip_tokens)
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

    def _process_hit_without_alloc(self, store_skip_tokens: int) -> bool:
        """Whether to process an external hit without allocating new blocks."""
        return False

    def get_running_target_token_len(self, request: Request, num_new_tokens: int) -> int:
        """Choose the token length to record for a running request."""
        return min(request.num_computed_tokens + num_new_tokens, len(request.all_token_ids))

    def _running_load_spec(self, request_tracker: RequestTracker, num_current_tokens: int) -> LoadSpec | None:
        """Describe a load required by the current running step."""
        return None

    @abstractmethod
    def _lookup_external_hit_tokens(self, request: "Request", num_computed_tokens: int) -> StoreLookupResult | None:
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
            # still need the hit metadata even when no new blocks were allocated;
            # blockwise skips non-loadable specs in _process_async_load_request.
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
        save_backpressured: bool = False,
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
            new_token_ids = request.all_token_ids[num_current_tokens:target_token_len]
            if request_tracker.token_ids is not None and new_token_ids:
                request_tracker.token_ids.extend(new_token_ids)
            request_tracker.token_len = target_token_len
        else:
            raise ValueError(f"Request {req_id} is not in _unfinished_requests, but it is scheduled to be cached")
        if new_block_ids is not None:
            request_tracker.update(new_block_ids, request.num_computed_tokens)
        self._sync_swa_block_ids(request_tracker)
        load_spec = self._running_load_spec(request_tracker, num_current_tokens)
        # A consumer skips Prefill writes, including KV received over PD.
        # Its first Decode save may restore missing Prefill ancestors in the pool.
        skip_save = save_backpressured or (force_skip_save and not (is_decoding and self.save_decode_cache))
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
        if not load_spec or (not load_spec.can_load and not self.use_layerwise):
            return None
        num_tokens_to_compute = load_spec.kvpool_cached_tokens
        if (num_tokens_to_compute % self._block_size != 0) and (
            num_tokens_to_compute == len(request.prompt_token_ids) - 1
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
        )
        self._request_trackers[request_id] = request_tracker
        return ReqMeta.from_request_tracker(
            request_tracker,
            self.cache_transfer_granularity,
            load_spec=load_spec,
            skip_save=None,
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
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._preempted_req_ids.discard(finished_req_id)

        for req_id in scheduler_output.preempted_req_ids:
            self._preempted_req_ids.add(req_id)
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
        pending_new_saves = 0
        for request in scheduler_output.scheduled_new_reqs:
            save_backpressured = self._save_backpressured(pending_new_saves)
            req_meta = self._process_new_request(
                request,
                scheduler_output,
                force_skip_save or save_backpressured,
                writeback_starts.get(request.req_id, 0),
            )
            if req_meta is not None:
                meta.add_request(req_meta)
                if req_meta.can_save:
                    pending_new_saves += 1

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
                    continue
                save_backpressured = self._save_backpressured(pending_new_saves)
                if req_id in self._preempted_req_ids:
                    if not new_block_ids:
                        continue
                    req_meta = self._process_preempted_cached_request(
                        new_block_ids,
                        req_id,
                        i,
                        cached_reqs,
                        scheduler_output,
                        force_skip_save or save_backpressured,
                    )
                else:
                    req_meta = self._process_running_cached_request(
                        new_block_ids,
                        req_id,
                        i,
                        cached_reqs,
                        scheduler_output,
                        force_skip_save,
                        save_backpressured=save_backpressured,
                    )
                if req_meta is not None:
                    meta.add_request(req_meta)
                    if req_meta.can_save:
                        pending_new_saves += 1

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
        resolved_block_ids: dict[str, Any] = {}
        if self.can_put and self.num_mamba_speculative_blocks_by_group and self._is_mooncake_shared_pool():
            state_req_ids = state.req_ids if state is not None else ()
            for req_id, tracker in self._request_trackers.items():
                if req_id in state_req_ids:
                    cur_ids = state.get_block_ids(req_id) if state is not None else None
                    resolved_block_ids[req_id] = cur_ids
                    if cur_ids is None:
                        tracker.active_mamba_block_ids.clear()
                        continue
                    saved = tracker.saved_mamba_boundaries
                    prefix_idx = tracker.mamba_saved_prefix_idx
                    active: dict[tuple[int, int], int] = {}
                    for gid in self.num_mamba_speculative_blocks_by_group:
                        if gid >= len(cur_ids):
                            continue
                        group_ids = cur_ids[gid]
                        bs = self.grouped_block_size[gid]
                        start_idx = prefix_idx.get(gid, 0)
                        while start_idx < len(group_ids) and (gid, (start_idx + 1) * bs) in saved:
                            start_idx += 1
                        prefix_idx[gid] = start_idx
                        for idx in range(start_idx, len(group_ids)):
                            bid = group_ids[idx]
                            if bid != NULL_BLOCK_ID and (gid, (idx + 1) * bs) not in saved:
                                active[(gid, idx)] = bid
                    tracker.active_mamba_block_ids = active
                else:
                    tracker.active_mamba_block_ids.clear()
        if state is not None and state.boundary_state_offloads and self.can_put:
            self._handle_boundary_state_offloads(
                state.boundary_state_offloads, meta, pending_new_saves=pending_new_saves
            )
        self._apply_current_save_block_ids(meta, scheduler_output, resolved_block_ids=resolved_block_ids)
        # Finish-time sources were pinned before request cleanup and do not
        # require a current block table.
        for req_meta in self._finished_partial_tail_metas.values():
            meta.add_request(req_meta)
        self._finished_partial_tail_metas.clear()
        for req_meta in meta.requests:
            self.retain_blocks_for_save(req_meta)
        return meta

    def _handle_boundary_state_offloads(
        self,
        offloads: dict[str, list[tuple[int, int, int]]],
        meta: AscendConnectorMetadata,
        *,
        pending_new_saves: int = 0,
    ) -> None:
        """Attach Core's exact checkpoint sources, creating boundary-only jobs as needed."""
        coord = self.cache_coordinator
        assert coord is not None
        save_metas = {req.req_id: req for req in meta.requests if req.can_save}
        allow_decode_boundary = getattr(self, "save_decode_cache", False) and self._is_mooncake_shared_pool()
        kv_role = getattr(self, "kv_role", "kv_both")
        for req_id, entries in offloads.items():
            tracker = self._request_trackers.get(req_id)
            request = self._unfinished_requests.get(req_id)
            if tracker is None or request is None or not self.can_put:
                continue
            prefill_end = tracker.prefill_end_tokens or tracker.num_prompt_tokens or 0
            accepted = [
                BoundaryPut(group, block, boundary)
                for group, block, boundary in entries
                if group in coord.mamba_group_ids
                and block > 0
                and (
                    (boundary <= prefill_end and kv_role != "kv_consumer")
                    or (boundary > prefill_end and allow_decode_boundary)
                )
            ]
            if not accepted:
                continue
            req_meta = save_metas.get(req_id)
            if req_meta is None:
                if self._save_backpressured(pending_new_saves):
                    continue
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
                pending_new_saves += 1
            req_meta.boundary_puts = accepted

    def _apply_current_save_block_ids(
        self,
        meta: AscendConnectorMetadata,
        output: SchedulerOutput,
        *,
        resolved_block_ids: dict[str, Any] | None = None,
    ) -> None:
        """Replace tracker mirrors with Core's current tables for save jobs."""
        save_metas = [req for req in meta.requests if req.can_save]
        if not save_metas:
            return
        state = output.kv_connector_block_state
        assert state is not None, "Current block tables are required for AscendStore jobs"
        for req_meta in save_metas:
            if resolved_block_ids is not None and req_meta.req_id in resolved_block_ids:
                block_ids = resolved_block_ids[req_meta.req_id]
            else:
                block_ids = state.get_block_ids(req_meta.req_id)
            assert block_ids is not None, f"Missing Core save block table: {req_meta.req_id}"
            req_meta.block_ids_by_group = [list(group) for group in block_ids]

    def retain_blocks_for_save(self, req_meta: ReqMeta) -> None:
        """Bulk transfers override this hook to retain their save sources."""
        return None

    def has_pending_push_work(self) -> bool:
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
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.max_in_flight_save_jobs = (
            int(extra_config.get("max_in_flight_save_jobs", DEFAULT_MAX_IN_FLIGHT_SAVE_JOBS))
            if self._is_mooncake_shared_pool()
            else DEFAULT_MAX_IN_FLIGHT_SAVE_JOBS
        )
        self._failed_external_load_req_ids: set[str] = set()
        self._in_flight_save_blocks = InFlightSaveBlockTracker(
            vllm_config.parallel_config.world_size,
            self.swa_group_ids,
            pin_all_save_groups=self._is_mooncake_shared_pool(),
            mamba_group_ids=set(self.num_mamba_speculative_blocks_by_group),
            cacheable_group_ids=self.cacheable_group_ids,
            grouped_block_size=self.grouped_block_size,
        )

    def _save_backpressured(self, pending_new_saves: int = 0) -> bool:
        tracker = getattr(self, "_in_flight_save_blocks", None)
        if tracker is None or not self._is_mooncake_shared_pool():
            return False
        limit = getattr(self, "max_in_flight_save_jobs", DEFAULT_MAX_IN_FLIGHT_SAVE_JOBS)
        return len(tracker.sending_events) + pending_new_saves >= limit

    def _record_admitted_mamba_boundaries(self, req_id: str, boundary_puts: list[BoundaryPut] | None) -> None:
        if not boundary_puts or self.cache_coordinator is None:
            return
        tracker = self._request_trackers.get(req_id)
        if tracker is None:
            return
        saved = getattr(tracker, "saved_mamba_boundaries", None)
        if saved is None:
            return
        mamba_gids = self.cache_coordinator.mamba_group_ids
        for put in boundary_puts:
            if put.group_id in mamba_gids:
                saved.add((put.group_id, put.num_tokens))

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if connector_output.failed_recving and (
            has_hisparse_cache_layout(self.kv_cache_config) or self.shared_pool_enabled
        ):
            for request_id in self._async_loading_req_ids & connector_output.failed_recving:
                request_and_blocks = self._unfinished_requests.get(request_id)
                if request_and_blocks is not None and not request_and_blocks[0].is_finished():
                    self._failed_external_load_req_ids.add(request_id)
        super().update_connector_output(connector_output)
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, AscendStoreKVConnectorWorkerMetadata) and self._block_pool is not None:
            self._in_flight_save_blocks.complete(meta.completed_events, self._block_pool)

    def _enqueue_mooncake_finish_flush(self, request: Request, block_ids: tuple[list[int], ...]) -> None:
        req_id = request.request_id
        mamba_gids = (
            set(self.cache_coordinator.mamba_group_ids)
            if self.cache_coordinator is not None
            else set(self.num_mamba_speculative_blocks_by_group)
        )
        if (
            not self._is_mooncake_shared_pool()
            or not self.can_put
            or not (self.num_hash_lookahead_tokens > 0 or bool(mamba_gids))
        ):
            return
        if (
            req_id in self._async_loading_req_ids
            or req_id in self._failed_external_load_req_ids
            or req_id not in self._request_trackers
            or self._save_backpressured()
        ):
            return
        tracker = self._request_trackers[req_id]
        processed_computed_tokens = max(0, request.num_computed_tokens - getattr(request, "num_in_flight_tokens", 0))
        prefill_end = tracker.prefill_end_tokens or tracker.num_prompt_tokens or 0
        if self.kv_role == "kv_consumer" and processed_computed_tokens <= prefill_end:
            return
        save_limit = request.num_tokens if self.save_decode_cache else prefill_end
        max_hashed_tokens = len(request.block_hashes) * self.hash_block_size
        target = min(processed_computed_tokens, save_limit, max_hashed_tokens)
        if target <= 0:
            return

        non_mamba_gids = [gid for gid in self.cacheable_group_ids if gid not in mamba_gids]
        attn_align = self.hash_block_size if self.enable_partial_hash_hits else self.cache_transfer_granularity
        attn_end = target // attn_align * attn_align
        save_start = tracker.num_saved_tokens
        token_len_chunk = 0
        if attn_end > save_start and non_mamba_gids:
            valid_attn = True
            for gid in non_mamba_gids:
                bs = self.grouped_block_size[gid]
                start_idx = save_start // bs
                end_idx = cdiv(attn_end, bs)
                if gid >= len(block_ids) or end_idx > len(block_ids[gid]):
                    valid_attn = False
                    break
                if any(bid == NULL_BLOCK_ID for bid in block_ids[gid][start_idx:end_idx]):
                    valid_attn = False
                    break
            if valid_attn:
                token_len_chunk = attn_end - save_start

        mamba_puts: list[BoundaryPut] = []
        if mamba_gids and self._block_pool is not None:
            for gid in sorted(mamba_gids):
                bs = self.grouped_block_size[gid]
                for boundary in range(bs, target + 1, bs):
                    if (gid, boundary) in tracker.saved_mamba_boundaries:
                        continue
                    idx = boundary // bs - 1
                    bid: int | None = None
                    if gid < len(block_ids) and idx < len(block_ids[gid]) and block_ids[gid][idx] != NULL_BLOCK_ID:
                        bid = block_ids[gid][idx]
                    else:
                        bid = tracker.active_mamba_block_ids.get((gid, idx))
                    if bid is None or bid <= 0 or bid >= len(self._block_pool.blocks):
                        continue
                    blk = self._block_pool.blocks[bid]
                    expected_hash = make_block_hash_with_group_id(
                        request.block_hashes[boundary // self.hash_block_size - 1], gid
                    )
                    if not blk.is_null and blk.block_hash == expected_hash and blk.block_hash_num_tokens == boundary:
                        mamba_puts.append(BoundaryPut(gid, bid, boundary))

        if token_len_chunk <= 0 and not mamba_puts:
            return
        req_meta = ReqMeta(
            req_id=req_id,
            token_len_chunk=token_len_chunk,
            can_save=True,
            block_ids_by_group=[list(group) for group in block_ids],
            block_hashes=list(request.block_hashes),
            num_prompt_tokens=request.num_prompt_tokens,
            completed_token_len=processed_computed_tokens,
            save_start_token=save_start if token_len_chunk > 0 else 0,
            save_end_token=attn_end if token_len_chunk > 0 else 0,
            boundary_puts=mamba_puts or None,
        )
        self._in_flight_save_blocks.retain(req_meta, self._block_pool)
        if req_meta.event_id is not None:
            self._record_admitted_mamba_boundaries(req_id, mamba_puts)
            self._finished_partial_tail_metas[(req_id, "lookahead")] = req_meta

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._enqueue_mooncake_finish_flush(request, block_ids)
        self._failed_external_load_req_ids.discard(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def has_pending_push_work(self) -> bool:
        return self._in_flight_save_blocks.has_pending_work() or bool(
            getattr(self, "_finished_partial_tail_metas", None)
        )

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
        if req_meta.can_save and req_meta.event_id is None and self._save_backpressured():
            req_meta.can_save = False
            req_meta.token_len_chunk = 0
            req_meta.boundary_puts = None
            return
        if req_meta.can_save and req_meta.event_id is None and self.cache_coordinator is not None:
            if tail := self._partial_tail_non_mamba_puts(req_meta):
                req_meta.boundary_puts = [*tail, *(req_meta.boundary_puts or [])]
        self._in_flight_save_blocks.retain(
            req_meta,
            self._block_pool,
        )
        if req_meta.can_save and req_meta.boundary_puts:
            self._record_admitted_mamba_boundaries(req_meta.req_id, req_meta.boundary_puts)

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
        if vllm_version_is("0.34.0"):
            boundary = get_mamba_prefill_checkpoint_position(
                prompt_tokens, hash_block_size, coord.use_eagle, coord.num_hash_lookahead_tokens
            )
        else:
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
        if self._save_backpressured():
            return False
        # This job has no normal save range. Pin only its exact boundary sources.
        self._in_flight_save_blocks.retain(req_meta, self._block_pool)
        self._record_admitted_mamba_boundaries(request.request_id, mamba_puts)
        self._finished_partial_tail_metas[request.request_id] = req_meta
        # The store job owns exact block refs, so request cleanup need not wait.
        return False

    def _lookup_external_hit_tokens(self, request: Request, num_computed_tokens: int) -> StoreLookupResult | None:
        # Core may reschedule the request with zero computed tokens after an
        # import failure. A key can still be visible to lookup while GET fails.
        if request.request_id in self._failed_external_load_req_ids:
            return None
        num_prompt_tokens = len(request.prompt_token_ids)
        if self._is_mooncake_shared_pool():
            token_len = num_prompt_tokens
            min_lookup = self.hash_block_size if self.enable_partial_hash_hits else self.cache_transfer_granularity
        elif self.enable_partial_hash_hits:
            # The coordinator reserves lookahead from the original prompt length.
            token_len = num_prompt_tokens
            min_lookup = self.cache_transfer_granularity
        else:
            token_len = self._max_pool_prefix_tokens(num_prompt_tokens)
            if len(self.cacheable_group_ids) != len(self.original_block_size):
                # Private compressor state is rebuilt from a whole token page.
                token_len = self._floor_to_cache_transfer_granularity(min(token_len, max(num_prompt_tokens - 1, 0)))
            elif self._discard_partial_chunks or self.num_hash_lookahead_tokens:
                token_len = self._floor_to_cache_transfer_granularity(token_len)
            min_lookup = self.cache_transfer_granularity
        if token_len < min_lookup or num_computed_tokens >= token_len:
            return None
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
