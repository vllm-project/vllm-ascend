# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend payload bindings for the upstream Store-shard addressing rules.

The local cache is never repacked. Attention values use layer/component/head/
token/content order, with K and V represented as separate components. Object
identity depends on the Store schema, not local TP, addresses or execution mode.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata, PoolKey
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING or not vllm_version_is("0.34.0"):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import layout as store_layout
else:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import layout as store_layout


@dataclass(frozen=True, slots=True)
class PoolRange:
    owner: str
    address: int
    offset: int
    size: int
    block_stride: int = 0

    def address_at(self, block_id: int) -> int:
        return self.address + block_id * self.block_stride


@dataclass(frozen=True)
class PoolObject:
    key: str
    size: int
    block_id: int
    segments: tuple[PoolRange, ...]
    range_index: PoolRangeIndex | None = field(default=None, compare=False, repr=False)
    bound_segments: tuple[PoolRange, ...] = field(default=(), compare=False, repr=False)

    @property
    def ranges(self) -> tuple[PoolRange, ...]:
        """Concrete addresses for inspection and the ungrouped prefetch fallback."""
        if self.range_index is None:
            return self.segments
        return tuple(PoolRange(p.owner, p.address_at(self.block_id), p.offset, p.size) for p in self.segments)

    @property
    def owner_bounds(self) -> tuple[tuple[str, int, int], ...]:
        return tuple((p.owner, p.address_at(self.block_id), p.size) for p in self.bound_segments)


@dataclass(frozen=True)
class PoolRangeIndex:
    by_owner: Mapping[str, tuple[int, ...]]

    @classmethod
    def from_owners(cls, owners):
        indices: dict[str, list[int]] = {}
        for index, owner in enumerate(owners):
            indices.setdefault(owner, []).append(index)
        return cls({owner: tuple(values) for owner, values in indices.items()})


@dataclass(frozen=True)
class _ShardTemplate:
    segments: tuple[PoolRange, ...]
    size: int
    index: PoolRangeIndex
    bounds: tuple[PoolRange, ...]

    @classmethod
    def from_pages(cls, first, last, last_block):
        segments = []
        bounds: dict[tuple[str, int], tuple[int, int]] = {}
        offset = 0
        for (owner, base, size), (last_owner, address, last_size) in zip(first, last, strict=True):
            stride, remainder = divmod(address - base, last_block or 1)
            if (owner, size) != (last_owner, last_size) or remainder:
                raise ValueError("Store range geometry must be affine in the physical block index")
            segments.append(PoolRange(owner, base, offset, size, stride))
            # Components with equal stride move together in every physical slot.
            lo, hi = bounds.get((owner, stride), (base, base + size))
            bounds[owner, stride] = min(lo, base), max(hi, base + size)
            offset += size
        owner_bounds = tuple(PoolRange(owner, lo, 0, hi - lo, stride) for (owner, stride), (lo, hi) in bounds.items())
        if any(part.size <= 0 for part in segments):
            owner_bounds = ()
        return cls(tuple(segments), offset, PoolRangeIndex.from_owners(part.owner for part in segments), owner_bounds)


class RequestStateLayout:
    """Replicated request-lifetime rings, outside ordinary prefix lookup.

    Like Mooncake V2's circular transfer, copy complete component content,
    validate physical shapes and skip allocator padding. The prompt boundary
    determines ring position; no tensor rotation or model change is required.
    """

    def __init__(self, metadata, specs, caches, num_blocks, cache_prefix, writer_rank):
        from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec

        if not specs or num_blocks <= 0 or not cache_prefix:
            raise ValueError("Request state requires owners, blocks and a model namespace")
        self.specs = specs
        self.writer_rank = writer_rank
        self.replicated = True
        self.num_blocks = num_blocks
        self._refs = []
        self._components = []
        schema = []
        for owner, spec in specs.items():
            if not is_circular_kv_cache_spec(spec):
                raise ValueError("Request state layout only accepts circular cache specs")
            descriptors = []
            for cache in caches[owner]:
                if cache.ndim < 2 or cache.shape[0] != num_blocks or not cache[0].is_contiguous():
                    raise ValueError("Circular cache requires contiguous content inside each physical page")
                size = cache[0].numel() * cache.element_size()
                stride = cache.stride(0) * cache.element_size()
                if size <= 0 or stride < size:
                    raise ValueError("Circular cache page content is empty or overlapping")
                self._components.append((owner, cache.data_ptr(), stride, size))
                self._refs.append(cache)
                descriptors.append((tuple(cache.shape[1:]), str(cache.dtype)))
            if not descriptors:
                raise ValueError("Circular owner has no registered state")
            schema.append(
                (owner, type(spec).__name__, spec.block_size, getattr(spec, "compress_ratio", None), tuple(descriptors))
            )
        fingerprint = hashlib.sha256(repr((cache_prefix, tuple(schema))).encode()).hexdigest()
        self.metadata = replace(
            metadata,
            head_or_tp_rank=0,
            cache_family="shared_v1_ring_" + fingerprint,
            cache_role="state",
        )

    def snapshot_key(self, block_id, digest, cache_tokens):
        if (block_id is not None and not 0 < block_id < self.num_blocks) or cache_tokens <= 0:
            raise ValueError("Circular snapshot requires an allocated block and computed prefix")
        return PoolKey(self.metadata, f"pd_state_{cache_tokens}_{digest}").to_string()

    def snapshot(self, block_id, digest, cache_tokens):
        key = self.snapshot_key(block_id, digest, cache_tokens)
        ranges, offset = [], 0
        for owner, base, stride, size in self._components:
            ranges.append(PoolRange(owner, base + block_id * stride, offset, size))
            offset += size
        return (PoolObject(key, offset, block_id, tuple(ranges)),)


def _hnd_components(spec, caches, num_blocks):
    if len(caches) != 2:
        raise ValueError("Shared HND requires separate K and V tensors")
    components = []
    for cache, width in zip(caches, (spec.head_size, spec.head_size_v), strict=True):
        if (
            cache.ndim != 4
            or cache.shape[0] % num_blocks
            or cache.shape[1] != spec.num_heads
            or cache.shape[3] != width
            or cache.dtype != spec.dtype
            or cache.stride(3) != 1
            or cache.stride(2) != width
            or cache.stride(1) < cache.shape[2] * width
            or cache.stride(0) < cache.shape[1] * cache.stride(1)
        ):
            raise ValueError("Shared attention requires non-overlapping Ascend HND K/V views")
        kernels = cache.shape[0] // num_blocks
        if kernels * cache.shape[2] != spec.block_size:
            raise ValueError("HND kernel pages do not cover one scheduler block")
        view = cache.as_strided(
            (num_blocks, kernels, *cache.shape[1:]),
            (cache.stride(0) * kernels, *cache.stride()),
        )
        component_spec = replace(spec, state_content_bytes=width * cache.element_size())
        components.append((component_spec, view))
    return components


def _packed_state(spec, caches, num_blocks):
    # Extra replay/correction/ring states need an explicit persistence contract.
    if len(spec.shapes) != 2 or len(caches) != 2:
        raise ValueError("Shared state currently describes only committed conv/recurrent checkpoints")
    first = caches[0]
    storage = first.untyped_storage()
    stride = first.stride(0) * first.element_size()
    offset = 0
    for cache, shape, dtype in zip(caches, spec.shapes, spec.dtypes, strict=True):
        if (
            tuple(cache.shape) != (num_blocks, *shape)
            or cache.dtype != dtype
            or cache.untyped_storage().data_ptr() != storage.data_ptr()
            or cache.data_ptr() != first.data_ptr() + offset
            or cache.stride(0) * cache.element_size() != stride
            or not cache[0].is_contiguous()
        ):
            raise ValueError("State binding requires packed components with an explicit common page stride")
        offset += cache[0].numel() * cache.element_size()
    if offset != spec.state_content_size_bytes or stride < offset:
        raise ValueError("State content and page stride disagree")
    return torch.empty(0, dtype=torch.uint8, device=first.device).set_(
        storage, first.data_ptr() - storage.data_ptr(), (num_blocks, 1, 1, offset), (stride, offset, offset, 1)
    )


def _mla_components(spec, caches, num_blocks):
    """Bind Ascend's replicated N1D components without packing or dtype casts.

    Main latent/rope, packed main cache and indexer/scale all use the same
    descriptor. Their actual registered views define component widths/dtypes.
    Compression is expressed by tokens_per_state and mapped by StoreLayout.
    Incomplete compression groups belong to the separate circular tail state.
    """
    if spec.num_kv_heads != 1:
        raise ValueError("Replicated MLA requires one KV head")
    tokens_per_state = spec.tokens_per_state
    if tokens_per_state < 1 or int(tokens_per_state) != tokens_per_state:
        raise ValueError("MLA requires a positive integral tokens_per_state")
    tokens_per_state = int(tokens_per_state)
    page_tokens = spec.block_size * getattr(spec, "sfa_dcp_replicated_indexer_size", 1)
    components = []
    for cache in caches:
        # Ascend exposes an empty rope view alongside packed latent content.
        # It owns no bytes and must not become an address descriptor.
        if cache.ndim == 4 and cache.shape[3] == 0:
            continue
        if (
            cache.ndim != 4
            or cache.shape[0] % num_blocks
            or cache.shape[2] != 1
            or cache.shape[3] <= 0
            or cache.stride(3) != 1
            or cache.stride(1) != cache.shape[3]
            or cache.stride(0) < cache.shape[1] * cache.shape[3]
        ):
            raise ValueError("MLA requires non-overlapping (page, token, 1, content) views")
        kernels = cache.shape[0] // num_blocks
        if kernels * cache.shape[1] * tokens_per_state != page_tokens:
            raise ValueError("MLA kernel pages do not cover one scheduler block")
        width = cache.shape[3]
        component = FullAttentionSpec(
            block_size=page_tokens,
            num_kv_heads=1,
            head_size=width,
            dtype=cache.dtype,
            state_content_bytes=width * cache.element_size(),
            tokens_per_state=tokens_per_state,
        )
        view = cache.as_strided(
            (num_blocks, kernels, 1, cache.shape[1], width),
            (kernels * cache.stride(0), cache.stride(0), cache.stride(2), cache.stride(1), 1),
        )
        components.append((component, view))
    if not components:
        raise ValueError("MLA cache has no persistent components")
    return components


class SharedPoolLayout:
    """One group's schema and public upstream address descriptors.

    HND components are flattened in owner/K/V order. State schemas use the
    upstream Mamba component split. Both share the same Store-shard mapping.
    The caller owns tensor readiness, checkpoint selection and buffer lifetime.
    """

    def __init__(
        self,
        metadata: KeyMetadata,
        specs: Mapping[str, FullAttentionSpec | MambaSpec],
        *,
        local_tp: int,
        store_tp: int,
        rank: int,
        chunk_size: int,
        hash_block_size: int,
        cache_prefix: str,
        dcp_size: int = 1,
        peer_dcp_size: int | None = None,
        interleave: int = 1,
        replica_rank: int = 0,
    ):
        if not specs or local_tp <= 0 or store_tp < local_tp or store_tp % local_tp or not 0 <= rank < local_tp:
            raise ValueError("Store TP must be a positive multiple of local TP, with a valid local rank")
        if not cache_prefix:
            raise ValueError("Shared pool requires an explicit cache_prefix identifying model weights/epoch")
        if dcp_size < 1 or not 0 <= metadata.dcp_rank < dcp_size:
            raise ValueError("Invalid shared pool DCP shard")
        if chunk_size <= 0 or hash_block_size <= 0 or chunk_size * dcp_size % hash_block_size:
            raise ValueError("Store chunk must align with prefix hashes")
        self.specs = dict(specs)
        # The scheduler and hash chain see a logical page. StoreLayout
        # only describes the bytes resident on this sequence shard.
        self.chunk_size = chunk_size * dcp_size
        self.dcp_size = dcp_size
        peer = dcp_size if peer_dcp_size is None else peer_dcp_size
        if type(peer) is not int or peer < 1 or max(peer, dcp_size) % min(peer, dcp_size):
            raise ValueError("Shared pool DCP widths must be positive and divide one another")
        self.store_dcp_size = max(dcp_size, peer)
        self.common_dcp_size = min(dcp_size, peer)
        self.parts_per_rank = self.store_dcp_size // dcp_size
        self.local_chunk_size, remainder = divmod(chunk_size, self.parts_per_rank)
        if remainder or (peer != dcp_size and dcp_size > 1 and interleave != chunk_size):
            raise ValueError("Cross-DCP requires contiguous, evenly divisible sequence shards")
        self.interleave = self.local_chunk_size if peer != dcp_size else interleave
        self.metadata = metadata
        self.mla = all(isinstance(spec, MLAAttentionSpec) for spec in specs.values())
        # MLA has one head per sequence shard. GQA replicates complete heads on
        # adjacent TP ranks when there are fewer independent heads than ranks.
        # Give StoreLayout logical ranks so each head has a single object.
        limits = {
            min(store_tp, spec.max_tp_shards) if spec.max_tp_shards is not None else store_tp
            for spec in specs.values()
            if type(spec) is FullAttentionSpec
        }
        if len(limits) > 1:
            raise ValueError("A Store object requires the same head shard ownership across its layers")
        self.store_tp = 1 if self.mla else next(iter(limits), store_tp)
        self.local_tp = min(local_tp, self.store_tp)
        if self.local_tp <= 0 or local_tp % self.local_tp or self.store_tp % self.local_tp or store_tp % self.store_tp:
            raise ValueError("KV head shards must divide the physical TP and Store topology")
        replicas = local_tp // self.local_tp
        self.rank, self.writer_rank = divmod(rank, replicas)
        self.writer_rank = self.writer_rank or replica_rank
        self.replicated = self.mla or replicas > 1 or replica_rank != 0
        self.hash_block_size = hash_block_size
        self.cache_prefix = cache_prefix
        blocks = {spec.block_size * getattr(spec, "sfa_dcp_replicated_indexer_size", 1) for spec in specs.values()}
        if len(blocks) != 1 or next(iter(blocks)) % chunk_size:
            raise ValueError("Each group needs a common block size divisible by its Store chunk")
        self.block_size = next(iter(blocks))
        if self.store_dcp_size > 1 and (
            not self.mla
            or chunk_size != self.block_size
            or self.interleave <= 0
            or self.local_chunk_size % self.interleave
            or any(self.interleave % spec.tokens_per_state for spec in specs.values())
        ):
            raise ValueError("Shared DCP requires whole MLA pages and compression-aligned interleave")
        self.state = all(isinstance(spec, MambaSpec) for spec in specs.values())
        self.component_views: dict[str, list[tuple[FullAttentionSpec | MambaSpec, torch.Tensor]]] = {}
        self.num_blocks = 0
        self._refs: list[torch.Tensor] = []
        if self.state:
            if chunk_size != self.block_size:
                raise ValueError("Recurrent checkpoints cannot be sliced along tokens")
            layout_cls = store_layout.MambaStoreLayout
            layout_specs = tuple(specs.values())
        elif self.mla:
            # Actual Ascend views carry split and mixed-dtype component sizes.
            self.layout_cls = store_layout.HeadMajorStoreLayout
            return
        elif all(type(spec) is FullAttentionSpec for spec in specs.values()):
            layout_cls = store_layout.HeadMajorStoreLayout
            # This schema includes both components, even before tensor registration.
            layout_specs = tuple(
                replace(spec, state_content_bytes=width * torch.empty((), dtype=spec.dtype).element_size())
                for spec in specs.values()
                for width in (spec.head_size, spec.head_size_v)
            )
        else:
            raise ValueError("Unsupported shared cache family; use an explicit component adapter")
        self.layout_cls = layout_cls
        self._initialize_layout(layout_specs)

    def _initialize_layout(self, layout_specs):
        self._layout_specs = layout_specs
        self._set_schema()
        self.layout = self._make_layout(layout_specs)

    def _set_schema(self):
        args = (self._layout_specs, self.local_tp, self.store_tp)
        fingerprint = (
            self.layout_cls.schema_fingerprint(*args)
            if self.state
            else self.layout_cls.schema_fingerprint(*args, self.local_chunk_size)
        )
        schema: tuple[object, ...] = (
            "ascend_shared_v1",
            tuple(self.specs),
            fingerprint,
            self.chunk_size,
            self.hash_block_size,
            self.store_tp,
            self.cache_prefix,
        )
        if self.store_dcp_size > 1:
            schema += ("dcp", self.store_dcp_size, self.common_dcp_size, self.interleave)
        if self.mla:
            # Equal widths do not imply equal quantization semantics (e.g.
            # packed C8 versus another packed encoding). Preserve the source
            # spec contract as well as the registered component byte format.
            fields = (
                "cache_dtype_str",
                "head_size",
                "scale_dim",
                "scale_dtype",
                "cache_sparse_sfa_c8",
                "cache_sparse_sfa_turboquant",
                "cache_sparse_li_c8",
                "cache_sparse_li_c4",
                "model_version",
                "tokens_per_state",
            )
            schema += (
                tuple(
                    (type(spec).__name__, tuple(getattr(spec, field, None) for field in fields))
                    for spec in self.specs.values()
                ),
            )
        self.schema = hashlib.sha256(repr(schema).encode()).hexdigest()
        self.family = f"shared_v1_{'state' if self.state else 'hnd_kv'}_{self.schema}"

    def producer_view(self, page, hash_size):
        """Project the registered D components onto P's object namespace.

        Only the wire geometry changes. Keep D's block_size, tensor views,
        head ownership and ordinary prefix lookup templates untouched.
        """
        if page == self.chunk_size and hash_size == self.hash_block_size:
            return self
        if page <= 0 or hash_size <= 0 or page % hash_size:
            raise ValueError("Invalid producer page or hash size")
        if page != self.chunk_size:
            if self.store_dcp_size != 1:
                raise ValueError("Shared DCP requires equal logical page sizes")
            if not self.state and any(page % spec.tokens_per_state for spec in self.specs.values()):
                raise ValueError("Producer page splits a compressed row")
        projected = copy(self)
        projected.chunk_size = page
        projected.local_chunk_size = page // self.store_dcp_size
        projected.hash_block_size = hash_size
        projected._set_schema()
        return projected

    def _make_layout(self, specs):
        # Mooncake computes addresses for this group. SharedPoolLayout.key
        # builds the external keys, so the layer range is local to the group.
        if not vllm_version_is("0.34.0"):
            metadata = store_layout.KeyMetadata(
                self.metadata.model_name, self.rank, 0, 0, layer_range=(0, len(self.specs))
            )
        else:
            metadata = store_layout.KeyMetadata(self.metadata.model_name, self.rank, 0, 0, pp_rank=0)
        kwargs = dict(
            metadata=metadata,
            block_size=self.block_size,
            hash_block_size=self.hash_block_size,
            local_tp_size=self.local_tp,
            store_tp_size=self.store_tp,
            tp_rank=self.rank,
            layer_specs=specs,
        )
        if not self.state:
            kwargs["store_chunk_size"] = self.local_chunk_size
        return self.layout_cls(**kwargs)

    @property
    def local_shards(self):
        return self.layout.local_shard_ids

    def lookup_keys(self, digest: str) -> list[str]:
        return [
            self.key(shard, digest, dcp_rank=rank)
            for rank in range(self.store_dcp_size)
            for shard in range(self.store_tp)
        ]

    def key(self, shard: int, digest: str, *, dcp_rank: int | None = None) -> str:
        if not 0 <= shard < self.store_tp:
            raise ValueError("Invalid Store shard")
        return PoolKey(
            replace(
                self.metadata,
                head_or_tp_rank=shard,
                dcp_rank=self.metadata.dcp_rank if dcp_rank is None else dcp_rank,
                cache_family=self.family,
                cache_role="state" if self.state else "kv",
            ),
            digest,
        ).to_string()

    def register(self, caches: Mapping[str, Sequence[torch.Tensor]], num_blocks: int):
        if num_blocks <= 0 or self.num_blocks:
            raise ValueError("Register a positive block count exactly once")
        views = []
        layer_layouts = {}
        for name, spec in self.specs.items():
            tensors = tuple(caches[name])
            parts = (
                [(spec, _packed_state(spec, tensors, num_blocks))]
                if self.state
                else (
                    _mla_components(spec, tensors, num_blocks)
                    if self.mla
                    else _hnd_components(spec, tensors, num_blocks)
                )
            )
            layout = self._make_layout(tuple(item[0] for item in parts))
            layer_views = [item[1] for item in parts]
            layout.register_kv_caches(layer_views, num_blocks)
            layer_layouts[name] = layout
            self.component_views[name] = parts
            views.extend(layer_views)
            self._refs.extend(tensors)
        if self.mla:
            self._initialize_layout(tuple(spec for parts in self.component_views.values() for spec, _ in parts))
        self.layout.register_kv_caches(views, num_blocks)
        self._templates = {}
        last_block = num_blocks - 1
        for offset in range(0, self.block_size, self.local_chunk_size):
            chunks = [(offset, offset + self.local_chunk_size)] * len(self.local_shards)
            first = self._layer_ranges(layer_layouts, chunks, 0)
            last = self._layer_ranges(layer_layouts, chunks, last_block) if last_block else first
            self._templates[offset] = tuple(
                _ShardTemplate.from_pages(first_shard, last_shard, last_block)
                for first_shard, last_shard in zip(first, last, strict=True)
            )
        self.num_blocks = num_blocks

    def _layer_ranges(self, layer_layouts, chunks, block_id):
        # The public StoreLayout API supplies the physical addresses. Check that
        # concatenating its per-layer descriptors preserves the full object order.
        grouped: list[list[tuple[str, int, int]]] = [[] for _ in self.local_shards]
        for owner, layout in layer_layouts.items():
            addresses, sizes, _ = layout.prepare_values(chunks, [block_id], self.local_shards)
            for shard, bases, lengths in zip(grouped, addresses, sizes, strict=True):
                shard.extend((owner, int(base), int(size)) for base, size in zip(bases, lengths, strict=True))
        addresses, sizes, _ = self.layout.prepare_values(chunks, [block_id], self.local_shards)
        for shard, bases, lengths in zip(grouped, addresses, sizes, strict=True):
            if [(base, size) for _, base, size in shard] != list(zip(bases, lengths, strict=True)):
                raise ValueError("Layer ranges disagree with the group's object byte order")
        return grouped

    def _sequence_parts(self):
        # Each local page contributes one or more contiguous Store objects.
        first = self.metadata.dcp_rank * self.parts_per_rank
        for part in range(self.parts_per_rank):
            yield first + part, part * self.local_chunk_size

    def objects(self, start: int, block_id: int, digest: str) -> tuple[PoolObject, ...]:
        if not 0 <= block_id < self.num_blocks or start < 0 or start % self.chunk_size:
            raise ValueError("Invalid local block or Store chunk boundary")
        return tuple(
            PoolObject(
                self.key(shard, digest, dcp_rank=rank),
                template.size,
                block_id,
                template.segments,
                template.index,
                template.bounds,
            )
            for rank, offset in self._sequence_parts()
            for shard, template in zip(
                self.local_shards, self._templates[start % self.block_size + offset], strict=True
            )
        )

    def object_keys(self, digest: str) -> tuple[str, ...]:
        return tuple(
            self.key(shard, digest, dcp_rank=rank) for rank, _ in self._sequence_parts() for shard in self.local_shards
        )

    @staticmethod
    def partial_digest(digest: str, valid_tokens: int) -> str:
        return f"partial_{valid_tokens}_{digest}"

    def _tail_parts(self, digest: str, valid_tokens: int):
        """Project a logical prefix onto non-empty local component ranges."""
        rounds, tail = divmod(valid_tokens, self.interleave * self.store_dcp_size)
        partial = self.partial_digest(digest, valid_tokens)
        for rank, offset in self._sequence_parts():
            residual = min(self.interleave, max(0, tail - rank * self.interleave))
            rows = rounds * self.interleave + residual
            if any(rows >= spec.tokens_per_state for spec in self.specs.values()):
                for index, shard in enumerate(self.local_shards):
                    yield self.key(shard, partial, dcp_rank=rank), index, offset, rows

    def partial_keys(self, digest: str, valid_tokens: int) -> tuple[str, ...]:
        return tuple(key for key, *_ in self._tail_parts(digest, valid_tokens))

    def restore_pages(self, start, length, digest, blocks, unhashed, local_tokens, receive_end):
        """Scatter a contiguous producer object into private D pages in wire order."""
        if self.state or self.store_dcp_size != 1:
            raise ValueError("Only unstriped attention pages support PD scatter")
        # A shared local prefix and the recomputed last token may both cut
        # through a producer object. Preserve their byte offsets but never
        # target a shared block or require an unallocated last-token page.
        spans = []
        end = start + length
        for index in range(start // self.block_size, (end - 1) // self.block_size + 1):
            base = index * self.block_size
            block = None
            if base < receive_end:
                if index >= len(blocks) or not 0 < blocks[index] < self.num_blocks:
                    raise ValueError("PD scatter has no allocated attention block")
                private = blocks[index] in unhashed if unhashed is not None else base + self.block_size > local_tokens
                if private:
                    block = blocks[index]
            spans.append((block, max(start - base, 0), min(end - base, self.block_size)))
        if not any(block is not None for block, _, _ in spans):
            return ()
        keys = self.object_keys(digest) if length == self.chunk_size else self.partial_keys(digest, length)
        return tuple(
            plan for index, key in enumerate(keys) if (plan := self._component_object(key, index, spans)).segments
        )

    def partial_objects(self, start: int, block_id: int, digest: str, valid_tokens: int) -> tuple[PoolObject, ...]:
        """PD-only compact tail, preserving the full object's component order.

        Upstream fixed-chunk templates include invalid tail bytes. Slice each
        validated head/token view instead; shard ownership stays upstream's.
        No ordinary-prefix lookup ever requests this key namespace.
        """
        if self.state or not 0 < valid_tokens < self.chunk_size:
            raise ValueError("Partial objects require an incomplete attention chunk")
        if not 0 <= block_id < self.num_blocks or start < 0 or start % self.chunk_size:
            raise ValueError("Invalid partial object boundary")
        result = []
        for key, shard_index, part_offset, rows in self._tail_parts(digest, valid_tokens):
            first = start % self.block_size + part_offset
            result.append(self._component_object(key, shard_index, [(block_id, first, first + rows)]))
        return tuple(result)

    def _component_object(self, key, shard_index, spans):
        ranges, cursor = [], 0
        for owner, parts in self.component_views.items():
            for component, view in parts:
                heads = view.shape[2] // len(self.local_shards)
                ratio = component.tokens_per_state
                row_bytes = view.shape[4] * view.element_size()
                for head in range(shard_index * heads, (shard_index + 1) * heads):
                    for block_id, first, end in spans:
                        # Residual tokens belong to the circular tail state.
                        token = int(first // ratio)
                        stop = int(end // ratio)
                        if block_id is None:
                            cursor += (stop - token) * row_bytes
                            continue
                        while token < stop:
                            kernel, offset = divmod(token, view.shape[3])
                            count = min(stop - token, view.shape[3] - offset)
                            address = view[block_id, kernel, head, offset].data_ptr()
                            size = count * row_bytes
                            ranges.append(PoolRange(owner, address, cursor, size))
                            cursor += size
                            token += count
        # All ranges contain concrete addresses and have zero block stride.
        return PoolObject(key, cursor, spans[0][0] or 0, tuple(ranges))
