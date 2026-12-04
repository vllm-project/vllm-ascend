# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Sequence
from functools import partial
from heapq import merge
from itertools import compress

from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock, resolve_dcp_kv_block_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig, prefix_lookup_groups

_LOCAL_HIT = BlockHash(b"local prefix")


class Coordinator:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        hash_block_size: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        *,
        num_hash_lookahead_tokens: int = 0,
        alignment: int | None = None,
    ):
        self._group_ids = kv_cache_config.prefix_cacheable_group_ids
        self._hash_block_size = hash_block_size
        self._alignment = alignment or kv_cache_config.cache_hit_alignment_tokens or scheduler_block_size
        self._num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self._lookup_groups = []
        self._full_groups = []
        self._sparse_groups = []
        self._store_pages = []
        self._store_checkpoints = []
        self._partial_full_groups = []
        for group in prefix_lookup_groups(kv_cache_config.prefix_cacheable_groups):
            ids = [self._group_ids[index] for index in group.group_ids]
            block_size = resolve_dcp_kv_block_size(kv_cache_config.kv_cache_groups[ids[0]], dcp_world_size)
            config = group.manager_config
            params = config.params
            if isinstance(params, SlidingWindowManager.Params) and params.extra_retained_tokens:
                config = config.replace_params(
                    sliding_window=params.sliding_window + params.extra_retained_tokens, extra_retained_tokens=0
                )
            check = partial(
                group.manager_cls.find_longest_cache_hit,
                kv_cache_group_ids=ids,
                block_size=block_size,
                manager_config=config,
                alignment_tokens=self._alignment,
            )
            full = issubclass(group.manager_cls, FullAttentionManager)
            subpage = self._alignment < block_size and group.manager_cls.supports_fine_grained_hash_lookup
            if full:
                self._full_groups.append((ids, block_size, check))
                if subpage:
                    self._partial_full_groups.append((ids, block_size))
            else:
                self._sparse_groups.append((ids, block_size, check))

            block_mask = partial(
                group.manager_cls.reachable_block_mask,
                alignment_tokens=self._alignment,
                block_size=block_size,
                manager_config=config,
            )
            reachable = partial(_reachable_positions, block_size, block_mask)
            if subpage or (self._alignment < block_size and issubclass(group.manager_cls, MambaManager)):
                self._lookup_groups.append((ids, partial(_aligned_positions, block_size, self._alignment)))
            else:
                self._lookup_groups.append((ids, reachable))

            if (
                self._alignment < scheduler_block_size
                and isinstance(params, MambaManager.Params)
                and params.enable_prefix_caching
            ):
                self._store_checkpoints.append((ids, block_size))
            else:
                self._store_pages.append(
                    (ids, partial(reachable, retention=kv_cache_config.prefix_cache_retention_interval))
                )

        self._load_pool = _LookupPool(hash_block_size, None)

    def lookup_positions(self, local_tokens: int, end: int):
        result = {}
        for ids, select in self._lookup_groups:
            result.update(dict.fromkeys(ids, select(local_tokens, end)))
        return result

    def lookup(
        self,
        block_hashes: list[BlockHash],
        local_tokens: int,
        end: int,
        num_request_tokens: int,
        external_hits: set[tuple[int, bytes]],
    ) -> tuple[int, dict[int, int]]:
        if not external_hits or not self._lookup_groups:
            return local_tokens, {}
        hashes = _LookupHashes(block_hashes, local_tokens // self._hash_block_size) if local_tokens else block_hashes
        pool = _LookupPool(self._hash_block_size, external_hits)
        limit = end
        for _, size, check in self._full_groups:
            # A later key on the same full-attention page also covers the candidate.
            page_end = min(round_up(end, size), limit)
            _, hit = check(hashes, page_end, block_pool=pool, num_request_tokens=num_request_tokens)
            end = min(end, hit)
            if end <= local_tokens:
                return local_tokens, {}
        while self._sparse_groups:
            previous = end
            for _, _, check in self._sparse_groups:
                end = check(hashes, end, block_pool=pool, num_request_tokens=num_request_tokens)[1]
                if end <= local_tokens:
                    return local_tokens, {}
            if end == previous or len(self._sparse_groups) == 1:
                break
        return end, self._tail_key_ends(end, block_hashes, external_hits)

    def load_positions(
        self,
        block_hashes: list[BlockHash],
        local_tokens: int,
        lookup_result: tuple[int, dict[int, int]],
        num_request_tokens: int,
    ):
        end, tail_key_ends = lookup_result
        if end <= local_tokens:
            return dict.fromkeys(self._group_ids, ())
        result = {}
        for ids, size, _ in self._full_groups:
            page, tail = divmod(end, size)
            positions = tuple((i, (i + 1) * size) for i in range(local_tokens // size, page))
            if not tail:
                result.update(dict.fromkeys(ids, positions))
                continue
            for group_id in ids:
                result[group_id] = (*positions, (page, tail_key_ends.get(group_id, end)))
        for ids, size, check in self._sparse_groups:
            blocks = check(block_hashes, end, block_pool=self._load_pool, num_request_tokens=num_request_tokens)[0][0]
            pages = range(local_tokens // size, min(cdiv(end, size), len(blocks)))
            positions = tuple((i, min((i + 1) * size, end)) for i in pages if not blocks[i].is_null)
            result.update(dict.fromkeys(ids, positions))
        return result

    def store_positions(
        self,
        start: int,
        end: int,
        num_prompt_tokens: int,
        *,
        checkpoints: dict[int, dict[int, int]],
        shared_prefix_boundary: int = 0,
    ):
        if start >= end:
            return dict.fromkeys(self._group_ids, ())
        retained = {*replay_boundaries(num_prompt_tokens, self._num_hash_lookahead_tokens), shared_prefix_boundary}
        for group_checkpoints in checkpoints.values():
            retained.update(group_checkpoints)
        boundaries = tuple(retained)
        result = {}
        for ids, select in self._store_pages:
            result.update(dict.fromkeys(ids, select(start, end, boundaries=boundaries)))
        for ids, size in self._store_checkpoints:
            for group_id in ids:
                result[group_id] = tuple(((k - 1) // size, k) for k in sorted(checkpoints.get(group_id, ())))
        if self._partial_full_groups:
            tail_ends = sorted({k - k % self._alignment for k in (*boundaries, end)})
            for ids, size in self._partial_full_groups:
                partials = [((k - 1) // size, k) for k in tail_ends if start < k <= end and k % size]
                if partials:
                    positions = tuple(merge(result[ids[0]], partials))
                    result.update(dict.fromkeys(ids, positions))
        return result

    def _tail_key_ends(self, end: int, block_hashes: list[BlockHash], external_hits: set[tuple[int, bytes]]):
        result = {}
        step = self._hash_block_size
        for ids, size in self._partial_full_groups:
            page, tail = divmod(end, size)
            if not tail:
                continue
            last = min((page + 1) * size, len(block_hashes) * step)
            candidates = range(end, last + 1, step)
            for group_id in ids:
                key_end = next(k for k in candidates if (group_id, block_hashes[k // step - 1]) in external_hits)
                if key_end != end:
                    result[group_id] = key_end
        return result


class _LookupHashes(Sequence[BlockHash]):
    def __init__(self, hashes: list[BlockHash], local_count: int):
        self.hashes = hashes
        self.local_count = local_count
        self.positions = range(len(hashes))

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index: int | slice):
        position = self.positions[index]
        if isinstance(position, range):
            return [self[i] for i in position]
        return _LOCAL_HIT if position < self.local_count else self.hashes[position]


class _LookupPool:
    def __init__(self, hash_block_size: int, external: set[tuple[int, bytes]] | None):
        self.hash_block_size = hash_block_size
        self.external = external
        self.null_block = KVCacheBlock(block_id=0, is_null=True)
        self.present_block = KVCacheBlock(block_id=1)

    def get_cached_block(self, block_hash: BlockHash, kv_cache_group_ids: list[int]):
        if (
            self.external is None
            or block_hash is _LOCAL_HIT
            or all((group_id, block_hash) in self.external for group_id in kv_cache_group_ids)
        ):
            return [self.present_block] * len(kv_cache_group_ids)
        return None


def _reachable_positions(
    size: int,
    block_mask: Callable[..., list[bool] | None],
    start: int,
    end: int,
    retention: int | None = None,
    boundaries: Sequence[int] = (),
):
    pages = range(start // size, end // size)
    mask = block_mask(pages.start, pages.stop, retention_interval=retention, reachable_boundaries=boundaries)
    return tuple((i, (i + 1) * size) for i in (pages if mask is None else compress(pages, mask)))


def _aligned_positions(size: int, alignment: int, start: int, end: int):
    ends = range((start // alignment + 1) * alignment, end + 1, alignment)
    return tuple(((key_end - 1) // size, key_end) for key_end in ends)
