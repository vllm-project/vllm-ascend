# SPDX-License-Identifier: Apache-2.0
"""Token chunk selection and cache transfer address preparation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import compress
from typing import Any, NamedTuple

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    KeyMetadata,
    PoolKey,
    block_hash_to_str,
    get_block_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pp_partition import (
    PPTransferAddresses,
    cache_entry_layer_ids,
    layer_pp_rank,
    replace_head_rank,
    replace_pp_rank,
)


class _FullBlockLayout(NamedTuple):
    descriptors: tuple[tuple[int, int], ...]
    sizes: tuple[int, ...]
    layer_ids: tuple[int, ...] | None
    head_ranks: tuple[int, ...] | None
    pp_groups: tuple


def _pp_groups(owners, heads, partitions):
    """Group descriptor indices by producer stage and optional GDN head."""
    groups = {}
    for i, layer in enumerate(owners):
        key = layer_pp_rank(layer, partitions), heads[i] if heads is not None else None
        groups.setdefault(key, []).append(i)
    return tuple(sorted(groups.items()))


class ChunkedTokenDatabase:
    def __init__(
        self,
        metadata: list[KeyMetadata],
        block_size: list[int],
        partitions: list[int] | None,
        hash_block_size: int | None = None,
    ):
        self.metadata = metadata
        self.block_size = block_size
        # Raw per-group buffers, kept alongside the layouts for local
        # group-id projection (see project_group_ids) and for consumers
        # that read addresses at construction time.
        self.group_kv_caches_base_addr: dict[int, list[int]] = {}
        self.group_block_len: dict[int, list[int]] = {}
        self.group_block_stride: dict[int, list[int]] = {}
        self.group_layer_cache_entry_offsets: dict[int, list[int]] = {}
        self.group_cache_entry_segments: dict[int, list[tuple[int, int]]] = {}
        self.group_physical_layer_indices: dict[int, list[int]] = {}
        self._entry_layer_indices: dict[int, tuple[int, ...]] = {}
        self.group_cache_families: dict[str, dict[int, str]] = {
            "kv": {},
            "state": {},
        }
        self.group_num_layers: dict[str, dict[int, int]] = {
            "kv": {},
            "state": {},
        }
        self.partitions = partitions
        self.hash_block_size = self.block_size[0] if hash_block_size is None else hash_block_size
        self._key_prefix_cache: dict[tuple[int, str, str], str] = {}
        self.cache_coordinator: Any | None = None
        # Whole-block layout snapshot published by set_group_buffers; transfer
        # threads read it without locks and keep the old view on re-register.
        self._full_block_layouts: dict[int, _FullBlockLayout] = {}

    def _get_key_prefix(
        self,
        kv_cache_group_id: int,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ) -> str:
        if cache_family is None:
            cache_family = self.group_cache_families.get(cache_role, {}).get(kv_cache_group_id, "default")
        cache_key = (kv_cache_group_id, cache_role, cache_family)
        prefix = self._key_prefix_cache.get(cache_key)
        if prefix is None:
            group_metadata = self.metadata[kv_cache_group_id]
            prefix = (
                f"{group_metadata.model_name}"
                f"@dcp:{group_metadata.dcp_rank}"
                f"@head_or_tp_rank:{group_metadata.head_or_tp_rank}"
                f"@pp_rank:{group_metadata.pp_rank}"
                f"@group:{kv_cache_group_id}"
                f"@cache_role:{cache_role}"
                f"@cache_family:{cache_family}@"
            )
            self._key_prefix_cache[cache_key] = prefix
        return prefix

    def store_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool], ...] | None:
        if self.cache_coordinator is None:
            return None
        return self.cache_coordinator.store_mask(aligned_token_len, num_prompt_tokens)

    def load_mask(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...] | None:
        if self.cache_coordinator is None:
            return None
        return self.cache_coordinator.load_mask(block_hashes, token_len)

    def mask_allows_chunk(
        self,
        masks: tuple[list[bool], ...] | None,
        kv_cache_group_id: int,
        start: int,
    ) -> bool:
        if masks is None or kv_cache_group_id >= len(masks):
            return True
        group_mask = masks[kv_cache_group_id]
        block_idx = start // self.get_block_size(kv_cache_group_id)
        return block_idx < len(group_mask) and group_mask[block_idx]

    def _make_key_by_hash(
        self,
        chunk_hash: str,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ):
        assert self.metadata is not None
        if cache_family is None:
            cache_family = self.group_cache_families.get(cache_role, {}).get(kv_cache_group_id, "default")
        group_metadata = self.metadata[kv_cache_group_id]
        return PoolKey(
            KeyMetadata(
                model_name=group_metadata.model_name,
                head_or_tp_rank=group_metadata.head_or_tp_rank,
                dcp_rank=group_metadata.dcp_rank,
                pp_rank=group_metadata.pp_rank,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
                cache_family=cache_family,
            ),
            chunk_hash,
        )

    def get_block_size(self, kv_cache_group_id: int) -> int:
        if kv_cache_group_id >= len(self.block_size):
            return self.block_size[0]
        return self.block_size[kv_cache_group_id]

    def _get_group_buffers(
        self, kv_cache_group_id: int, cache_role: str = "kv"
    ) -> tuple[list[int], list[int], list[int] | None]:
        if cache_role == "state":
            return [], [], []
        return (
            self.group_kv_caches_base_addr[kv_cache_group_id],
            self.group_block_len[kv_cache_group_id],
            self.group_block_stride.get(kv_cache_group_id),
        )

    def set_group_buffers(
        self,
        group_kv_caches_base_addr: dict[int, list[int]],
        group_block_len: dict[int, list[int]],
        group_block_stride: dict[int, list[int]] | None = None,
        cache_role: str = "kv",
        group_cache_families: dict[int, str] | None = None,
        group_num_layers: dict[int, int] | None = None,
        group_layer_cache_entry_offsets: dict[int, list[int]] | None = None,
        group_cache_entry_segments: dict[int, list[tuple[int, int]]] | None = None,
        group_physical_layer_indices: dict[int, list[int]] | None = None,
        group_head_ranks: dict[int, tuple[int, ...]] | None = None,
    ) -> None:
        if cache_role == "state":
            # Keep the interface for future explicit state groups, but this
            # DSV4 branch stores compressor/indexer states in kv_caches.
            pass
        else:
            strides_by_group = group_block_stride or {}
            segments_by_group = group_cache_entry_segments or {}
            layouts: dict[int, _FullBlockLayout] = {}
            entry_layers = {}
            physical_layers = group_physical_layer_indices or {}
            offsets_by_group = group_layer_cache_entry_offsets or {}
            for group_id, addresses in group_kv_caches_base_addr.items():
                if group_id not in group_block_len:
                    continue
                lengths = group_block_len[group_id]
                strides = strides_by_group.get(group_id) or lengths
                segments = segments_by_group.get(group_id)
                group_block_size = self.get_block_size(group_id)
                descriptors: list[tuple[int, int]] = []
                sizes: list[int] = []
                owners: list[int] = []
                if group_id in physical_layers:
                    entry_layers[group_id] = cache_entry_layer_ids(
                        physical_layers[group_id],
                        offsets_by_group[group_id],
                        len(addresses),
                    )
                if lengths:
                    for index, base_addr in enumerate(addresses):
                        segment_index, segment_count = segments[index] if segments else (0, 1)
                        segment_tokens = group_block_size // segment_count
                        segment_start = segment_index * segment_tokens
                        if segment_tokens <= 0 or not 0 <= segment_start < group_block_size:
                            continue
                        entry = index % len(lengths)
                        overlap = min(segment_tokens, group_block_size - segment_start)
                        descriptors.append((base_addr, strides[entry]))
                        sizes.append(lengths[entry] * overlap // segment_tokens)
                        if group_id in entry_layers:
                            owners.append(entry_layers[group_id][index])
                heads = (group_head_ranks or {}).get(group_id)
                if heads is not None and len(heads) != len(descriptors):
                    raise ValueError("Head ranks must match the descriptor count")
                layouts[group_id] = _FullBlockLayout(
                    tuple(descriptors),
                    tuple(sizes),
                    tuple(owners) if group_id in entry_layers else None,
                    heads,
                    _pp_groups(owners, heads, self.partitions) if self.partitions and len(self.partitions) > 1 else (),
                )

            self.group_kv_caches_base_addr = group_kv_caches_base_addr
            self.group_block_len = group_block_len
            self.group_block_stride = strides_by_group
            self.group_layer_cache_entry_offsets = group_layer_cache_entry_offsets or {}
            self.group_cache_entry_segments = segments_by_group
            self.group_physical_layer_indices = physical_layers
            self._entry_layer_indices = entry_layers
            # Publish the completed snapshot once. Transfer threads only read it.
            self._full_block_layouts = layouts
        if group_cache_families is not None:
            self.group_cache_families[cache_role] = group_cache_families.copy()
            self._key_prefix_cache.clear()
        if group_num_layers is not None:
            self.group_num_layers[cache_role] = group_num_layers.copy()

    def project_group_ids(self, group_ids: list[int]) -> list[int]:
        """Project global cache-group IDs onto locally registered regions."""
        return [group_id for group_id in group_ids if self.group_block_len.get(group_id)]

    def prepare_value(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
    ):
        addr_list: list[int] = []
        size_list: list[int] = []
        group_block_size = self.get_block_size(kv_cache_group_id)
        if block_id is None:
            block_idx = start // group_block_size
            if block_idx >= len(block_ids):
                return addr_list, size_list, 0
            block_id = block_ids[block_idx]
        if cache_role == "state":
            return addr_list, size_list, block_id
        block_start = start // group_block_size * group_block_size
        start_in_block = start - block_start
        end_in_block = end - block_start
        if start_in_block == 0 and end_in_block == group_block_size:
            layout = self._full_block_layouts[kv_cache_group_id]
            addresses = [base + block_id * stride for base, stride in layout.descriptors]
            if layout.layer_ids is not None:
                addresses = PPTransferAddresses(addresses, layout.layer_ids, layout.head_ranks)
            return addresses, list(layout.sizes), block_id

        if self._full_block_layouts[kv_cache_group_id].head_ranks is not None:
            raise ValueError("Head-sharded GDN checkpoints require complete state transfers")
        group_addrs, group_block_len, group_block_stride = self._get_group_buffers(kv_cache_group_id, cache_role)
        length = len(group_block_len)
        if length == 0:
            return addr_list, size_list, block_id
        segments = self.group_cache_entry_segments.get(kv_cache_group_id)
        layer_ids = self._entry_layer_indices.get(kv_cache_group_id)
        selected_layers = []
        for index, base_addr in enumerate(group_addrs):
            segment_index, segment_count = segments[index] if segments else (0, 1)
            segment_tokens = group_block_size // segment_count
            segment_start = segment_index * segment_tokens
            copy_start = max(start_in_block, segment_start)
            copy_end = min(end_in_block, segment_start + segment_tokens)
            if copy_start >= copy_end:
                continue
            block_len = group_block_len[index % length]
            block_stride = group_block_stride[index % length] if group_block_stride else block_len
            byte_start = block_len * (copy_start - segment_start) // segment_tokens
            byte_end = block_len * (copy_end - segment_start) // segment_tokens
            addr = base_addr + block_id * block_stride + byte_start
            addr_list.append(addr)
            size_list.append(byte_end - byte_start)
            if layer_ids is not None:
                selected_layers.append(layer_ids[index])
        if layer_ids is not None:
            addr_list = PPTransferAddresses(addr_list, selected_layers)
        return addr_list, size_list, block_id

    def prepare_value_layer(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        layer_id: int,
        kv_cache_group_id: int = 0,
    ):
        group_block_size = self.get_block_size(kv_cache_group_id)
        block_idx = start // group_block_size
        if block_idx >= len(block_ids):
            return [], [], 0
        block_id = block_ids[block_idx]
        addr_list: list[int] = []
        size_list: list[int] = []
        group_addrs, group_block_len, group_block_stride = self._get_group_buffers(kv_cache_group_id)
        num_layers = self.group_num_layers.get("kv", {}).get(kv_cache_group_id, 1)
        if layer_id < 0 or layer_id >= num_layers:
            return [], [], 0
        layer_offsets = self.group_layer_cache_entry_offsets.get(kv_cache_group_id)
        if layer_offsets is None:
            entries_per_layer = len(group_addrs) // num_layers if num_layers else 0
            start_idx = layer_id * entries_per_layer
            end_idx = start_idx + entries_per_layer
        else:
            start_idx, end_idx = layer_offsets[layer_id : layer_id + 2]
        segments = self.group_cache_entry_segments.get(kv_cache_group_id)
        start_in_block = start - block_idx * group_block_size
        end_in_block = end - block_idx * group_block_size
        for idx in range(start_idx, end_idx):
            segment_index, segment_count = segments[idx] if segments else (0, 1)
            segment_tokens = group_block_size // segment_count
            segment_start = segment_index * segment_tokens
            copy_start = max(start_in_block, segment_start)
            copy_end = min(end_in_block, segment_start + segment_tokens)
            if copy_start >= copy_end:
                continue
            block_len = group_block_len[idx % len(group_block_len)]
            if group_block_stride:
                block_stride = group_block_stride[idx % len(group_block_stride)]
            else:
                block_stride = block_len
            byte_start = block_len * (copy_start - segment_start) // segment_tokens
            byte_end = block_len * (copy_end - segment_start) // segment_tokens
            addr = group_addrs[idx] + block_id * block_stride + byte_start
            addr_list.append(addr)
            size_list.append(byte_end - byte_start)
        return addr_list, size_list, block_id

    def _iter_token_chunks(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
        block_ids: list[int] | None = None,
        skip_null_blocks: bool = False,
        chunk_filter: Callable[[int], bool] | None = None,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        chunk_mask: Sequence[bool] | None = None,
        tail_key_boundary: int | None = None,
    ) -> Iterable[tuple[int, int, BlockHash | str, int | None]]:
        # Private circular state has no prefix key, even when its block size
        # happens to be divisible by the request's hashing unit.
        if self.cache_coordinator is not None and kv_cache_group_id not in self.cache_coordinator.cacheable_group_ids:
            return
        if not block_hashes:
            return
        logical_block_size = self.get_block_size(kv_cache_group_id)
        partial = bool(self.cache_coordinator is not None and self.cache_coordinator.enable_partial_hash_hits)
        num_logical_blocks = cdiv(token_len, logical_block_size) if token_len > 0 else 0
        if not partial:
            grouped_hashes = get_block_hashes(block_hashes, logical_block_size, self.hash_block_size)
            if not grouped_hashes:
                return
            num_logical_blocks = min(len(grouped_hashes), num_logical_blocks)
        block_id_offset = max(num_logical_blocks - len(block_ids), 0) if block_ids is not None else 0
        first_chunk = max(0, cdiv(mask_num, logical_block_size), block_id_offset)
        chunk_ids: Iterable[int] = range(first_chunk, num_logical_blocks)
        if chunk_mask is not None:
            # Unlike transfer-range masks, a short lookup/store mask excludes
            # chunks beyond its end. compress stops at the shorter iterator.
            chunk_ids = compress(chunk_ids, chunk_mask[first_chunk:num_logical_blocks])

        for chunk_id in chunk_ids:
            start_idx = chunk_id * logical_block_size
            end_idx = min(start_idx + logical_block_size, token_len)
            if end_idx <= start_idx:
                continue
            if chunk_filter is not None and not chunk_filter(start_idx):
                continue
            block_id = None
            if block_ids is not None:
                block_idx = start_idx // logical_block_size - block_id_offset
                if block_idx < 0 or block_idx >= len(block_ids):
                    continue
                block_id = block_ids[block_idx]
                if skip_null_blocks and block_id <= 0:
                    continue
            # Shard ownership keys on the absolute chunk index, which every
            # rank derives identically from the request. A post-filter
            # candidate counter would shift on a rank whose save frontier
            # lags (e.g. after a failed store step), reassigning the block's
            # duty rank and potentially leaving a shard unwritten.
            shard_allows = (
                shard_rank is None or shard_size is None or shard_size <= 1 or chunk_id % shard_size == shard_rank
            )
            if not shard_allows:
                continue
            if partial:
                boundary = tail_key_boundary if end_idx == token_len and tail_key_boundary is not None else end_idx
                hash_index = boundary // self.hash_block_size - 1
                if hash_index < 0 or hash_index >= len(block_hashes):
                    raise ValueError("Missing committed hash for a Store chunk")
                chunk_hash = block_hashes[hash_index]
            else:
                chunk_hash = grouped_hashes[chunk_id]
            # Partial-hit keys name a recoverable hash boundary, but their
            # values contain the whole physical page (or Mamba checkpoint).
            if partial:
                end_idx = start_idx + logical_block_size
            yield start_idx, end_idx, chunk_hash, block_id

    def process_tokens(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ) -> Iterable[tuple[int, int, PoolKey]]:
        """Process the tokens and return the corresponding cache engine keys."""
        for start, end, hash_val, _ in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            cache_role,
            cache_family,
        ):
            yield (
                start,
                end,
                self._make_key_by_hash(
                    block_hash_to_str(hash_val),
                    kv_cache_group_id=kv_cache_group_id,
                    cache_role=cache_role,
                    cache_family=cache_family,
                ),
            )

    def process_token_key_strings(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        chunk_filter: Callable[[int], bool] | None = None,
        chunk_mask: Sequence[bool] | None = None,
    ) -> Iterable[tuple[int, int, str, BlockHash | str]]:
        """Yield cache key strings directly without materializing PoolKey objects."""
        prefix = self._get_key_prefix(kv_cache_group_id)
        for start, end, hash_val, _ in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            chunk_filter=chunk_filter,
            chunk_mask=chunk_mask,
        ):
            yield start, end, prefix + block_hash_to_str(hash_val), hash_val

    def process_token_key_strings_with_block_ids(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        block_ids: list[int],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        skip_null_blocks: bool = False,
        chunk_filter: Callable[[int], bool] | None = None,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        chunk_mask: Sequence[bool] | None = None,
        tail_key_boundary: int | None = None,
    ) -> Iterable[tuple[int, int, str, BlockHash | str, int]]:
        """Yield cache key strings and resolved block ids without PoolKey allocation."""
        prefix = self._get_key_prefix(kv_cache_group_id)
        for start, end, hash_val, block_id in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            block_ids=block_ids,
            skip_null_blocks=skip_null_blocks,
            chunk_filter=chunk_filter,
            shard_rank=shard_rank,
            shard_size=shard_size,
            chunk_mask=chunk_mask,
            tail_key_boundary=tail_key_boundary,
        ):
            assert block_id is not None
            yield start, end, prefix + block_hash_to_str(hash_val), hash_val, block_id

    def decode_adaptor_prefill_pp(self, key, addr, size, kv_cache_group_id: int = 0, cache_role: str = "kv"):
        if self.partitions is None or len(self.partitions) == 1:
            return key, addr, size

        if len(key) != len(addr) or len(key) != len(size):
            raise ValueError("Pool keys, addresses and sizes must have matching batch lengths")
        physical_layers = self.group_physical_layer_indices.get(kv_cache_group_id)
        if cache_role == "kv" and physical_layers is not None:
            layout = self._full_block_layouts[kv_cache_group_id]
            ranks = None
            new_key, new_addr, new_size = [], [], []
            for pool_key, addresses, sizes in zip(key, addr, size):
                if len(addresses) != len(sizes):
                    raise ValueError("Pool address and byte-size counts must match")
                owners = getattr(addresses, "layer_ids", None)
                if not addresses:
                    # Lookup expansion uses empty descriptor lists, but must
                    # ask only ranks that actually own this global cache group.
                    if ranks is None:
                        ranks = sorted({layer_pp_rank(layer, self.partitions) for layer in physical_layers})
                    for rank in ranks:
                        new_key.append(replace_pp_rank(pool_key, rank))
                        new_addr.append([])
                        new_size.append([])
                    continue
                if owners is None:
                    if len(addresses) != len(layout.descriptors):
                        raise ValueError("Partial PP transfers must retain physical descriptor ownership")
                    owners = layout.layer_ids
                if owners is None or len(owners) != len(addresses):
                    raise ValueError("Missing PP cache descriptor ownership")
                head_ranks = getattr(addresses, "head_ranks", None)
                # Clipped blocks carry their own physical owners, even at equal length.
                groups = (
                    layout.pp_groups
                    if owners is layout.layer_ids and head_ranks is layout.head_ranks
                    else _pp_groups(owners, head_ranks, self.partitions)
                )
                for (rank, head_rank), indices in groups:
                    rank_key = replace_pp_rank(pool_key, rank)
                    if head_rank is not None:
                        rank_key = replace_head_rank(rank_key, head_rank)
                    new_key.append(rank_key)
                    new_addr.append([addresses[index] for index in indices])
                    new_size.append([sizes[index] for index in indices])
            return new_key, new_addr, new_size

        if len(set(self.partitions)) > 1:
            raise ValueError("Nonuniform PP requires actual cache-group layer ownership metadata")
        new_key = []
        new_addr = []
        new_size = []

        group_num_layers = self.group_num_layers.get(cache_role, {}).get(kv_cache_group_id, 0)
        for i, (addr_list, size_list) in enumerate(zip(addr, size)):
            caches_per_layer = len(addr_list) // group_num_layers if group_num_layers else 2
            caches_per_layer = max(caches_per_layer, 1)
            start = 0
            for j, part in enumerate(self.partitions):
                end = len(addr_list) if j == len(self.partitions) - 1 else start + part * caches_per_layer
                new_str = key[i].replace(  # type: ignore[attr-defined]
                    "@pp_rank:0", f"@pp_rank:{j}", 1
                )
                new_key.append(new_str)
                new_addr.append(addr_list[start:end])
                new_size.append(size_list[start:end])
                start = end
        return new_key, new_addr, new_size
