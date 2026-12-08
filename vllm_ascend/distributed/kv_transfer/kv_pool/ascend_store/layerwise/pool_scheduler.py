from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    RequestTracker,
    StoreLookupResult,
    block_hash_to_bytes,
    block_hash_to_str,
    get_block_hashes,
    get_sharded_mamba_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BoundaryKVPoolScheduler


class LayerwiseKVPoolScheduler(BoundaryKVPoolScheduler):
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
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
        cacheable_block_sizes = [self.original_block_size[i] for i in self.cacheable_group_ids]
        if (
            self.use_layerwise
            and self.backend_name != "memcache"
            and not self.use_block_key_layerwise
            and len(cacheable_block_sizes) != len(self.original_block_size)
        ):
            raise ValueError("AscendStore private KV state requires Mooncake block-key or non-layerwise transfer")

    def _supports_boundary_saves(self) -> bool:
        return (
            self.enable_partial_hash_hits
            and (self.use_layerwise_transfer or self.use_block_key_layerwise)
            and self.cache_coordinator is not None
        )

    def retain_blocks_for_save(self, req_meta: ReqMeta) -> None:
        if self._supports_boundary_saves():
            super().retain_blocks_for_save(req_meta)

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        if not self._supports_boundary_saves():
            return False
        return super().register_finished_partial_tail(request, block_ids, partial_tail_offloads)

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens or self.layerwise_offload:
            return
        load_spec = self.load_specs.get(request.request_id)
        if load_spec is None or not load_spec.tail_key_boundaries:
            return
        # Core kept the HBM tail. Preserve the known store coverage for
        # save-range clamping, but do not create a transfer for those bytes.
        load_spec.vllm_cached_tokens = max(load_spec.vllm_cached_tokens, load_spec.pool_hit_tokens)
        load_spec.tail_key_boundaries = ()
        logger.info_once("Preserving Core-selected local tail without external restore", scope="process")

    def _process_hit_without_alloc(self, store_skip_tokens: int) -> bool:
        return store_skip_tokens > 0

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

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> AscendConnectorMetadata:
        metadata = super().build_connector_meta(scheduler_output)
        if self.use_block_key_layerwise and self.layerwise_offload and metadata.requests:
            # All ranks need the same keys, including ranks that share a writer.
            metadata.snapshot_batch_id = uuid4().hex
        return metadata

    def _use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: list[Any] | None) -> bool:
        return super()._use_hybrid(vllm_config, kv_cache_groups) or (
            self.use_block_key_layerwise and kv_cache_groups is not None and len(kv_cache_groups) > 1
        )

    def _lookup_external_hit_tokens(self, request: Request, num_computed_tokens: int) -> StoreLookupResult | None:
        num_prompt_tokens = len(request.prompt_token_ids)
        if not self.layerwise_offload and self._supports_boundary_saves():
            self._get_or_create_request_tracker(request.request_id)
            return self._lookup_partial_layerwise(request, num_prompt_tokens, num_computed_tokens)
        prompt_token_len = self._max_pool_prefix_tokens(num_prompt_tokens)
        if self.use_block_key_layerwise:
            if self.layerwise_offload and getattr(request, "skip_reading_external_kv", False):
                return None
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

    def _lookup_partial_layerwise(
        self, request: Request, token_len: int, num_computed_tokens: int
    ) -> StoreLookupResult:
        coordinator = self.cache_coordinator
        assert coordinator is not None
        hashes = request.block_hashes[: token_len // self.hash_block_size]
        hbm_hit_tokens = 0 if self.layerwise_offload else num_computed_tokens
        groups = coordinator.cacheable_group_ids
        if self.use_block_key_layerwise:
            # Keep the block-key backend's group-local RPC batches.
            batches = [[(group, value) for value in hashes] for group in groups]
        else:
            # The coordinator already accounts for the aligned HBM prefix.
            # Only a key after it can extend the external hit.
            remote_hashes = hashes[hbm_hit_tokens // self.hash_block_size :]
            batches = [[(group, value) for group in groups for value in remote_hashes]]
        present = set()
        for candidates in batches:
            keys = [self._make_layerwise_hit_check_keys(group, block_hash_to_str(value)) for group, value in candidates]
            hits = self._query_layerwise_block_hits(keys)
            present.update(
                (group, block_hash_to_bytes(value)) for (group, value), hit in zip(candidates, hits, strict=True) if hit
            )
        return coordinator.resolve_partial_store_hit(hashes, token_len, present, hbm_hit_tokens=hbm_hit_tokens)

    def _get_layerwise_hit_tokens(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        self._get_or_create_request_tracker(request.request_id)
        if self.layerwise_offload and (
            self.num_mamba_speculative_blocks_by_group or len(self.cacheable_group_ids) != len(self.original_block_size)
        ):
            # Resolve a saved checkpoint at the replayable endpoint before looking up the prefix.
            token_len = min(token_len, self._floor_to_cache_transfer_granularity(request.num_tokens - 1))
            if token_len <= 0:
                return 0
        if self.cache_coordinator is not None:
            if self.use_eagle:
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
        (the local prefix), probe backend readability and count leading hit
        blocks. Returns one ``(hit_tokens, hit_blocks, probed_blocks)`` tuple
        per participating group; groups with nothing to probe are omitted.

        Deliberately no cross-request hit cache: in a tiered (DRAM+SSD) pool a
        cached hit can outlive an eviction and over-report external hits,
        while a cached miss can hide a freshly saved block. Every lookup
        re-probes backend readability instead.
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
        """Probe backend readability and fold physical keys into block hits."""
        all_keys = [key for block_keys in keys_by_block for key in block_keys]
        if not all_keys:
            return []

        readable = self.store_scheduler.batch_is_readable(all_keys)
        if len(readable) != len(all_keys) or any(type(state) is not bool for state in readable):
            raise RuntimeError("Layerwise readability probe returned invalid results")

        block_hits = []
        offset = 0
        for block_keys in keys_by_block:
            block_hits.append(all(readable[offset : offset + len(block_keys)]))
            offset += len(block_keys)
        return block_hits
