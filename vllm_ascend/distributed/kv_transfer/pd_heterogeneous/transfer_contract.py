"""Address-free wire descriptors and model transfer strategy contracts for V2 pull."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import msgspec
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas import (
    BUILTIN_CACHE_LAYOUT_REGISTRY,
    CACHE_LAYOUT_PLUGINS,
    resolve_cache_layout,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.layout_compatibility import (
    LAYOUT_METADATA_VERSION,
    build_layout_kind,
    resolve_metadata_route,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
        MooncakePPTransferMetadata,
        MooncakeTransferMetadata,
        MooncakeTransferMetadataGroups,
        ReqMeta,
    )

LayerPair = tuple[int, int]
Rank = tuple[int, int, int]
Bucket = dict[int, dict[LayerPair, list[tuple[str, list[int], list[int]]]]]


def _get_group_storage_block_size(kv_cache_spec: Any) -> int:
    """Return physical cache rows represented by one scheduler block."""
    component_specs = getattr(kv_cache_spec, "kv_cache_specs", None)
    if component_specs is not None:
        sizes = {_get_group_storage_block_size(spec) for spec in component_specs.values()}
        if len(sizes) != 1:
            raise ValueError("All specs in one KV cache group must use the same storage block size.")
        return sizes.pop()

    storage_size = getattr(kv_cache_spec, "num_states", None)
    if storage_size is None:
        storage_size = getattr(kv_cache_spec, "storage_block_size", kv_cache_spec.block_size)
    return int(storage_size)


class KVCacheTensorLayout(msgspec.Struct, omit_defaults=True, dict=True):
    """Typed alias for a tensor view within a registered Mooncake page."""

    name: str
    region_index: int
    offset: int
    shape: list[int]
    stride: list[int]
    dtype: str
    group_ids: list[int]
    tensor_index: int = -1


class WorkerLayout(msgspec.Struct, frozen=True):
    version: int
    kind: str
    group_sizes: list[int]
    layers: dict[str, list[KVCacheTensorLayout]]

    @classmethod
    def describe(cls, config, cache_config, caches, names, groups, addresses) -> WorkerLayout:
        sizes = [_get_group_storage_block_size(group.kv_cache_spec) for group in cache_config.kv_cache_groups]
        if not sizes or min(sizes) <= 0 or len(set(names)) != len(names):
            raise ValueError("Invalid KV cache groups or duplicate layers")
        layers = {}
        for name, group, bases in zip(names, groups, addresses, strict=True):
            tensors = caches[name]
            if not isinstance(tensors, (list, tuple)):
                tensors = (tensors,)
            components = []
            for index, tensor in enumerate(tensors):
                region = 0 if len(bases) == 1 else index
                components.append(
                    KVCacheTensorLayout(
                        name,
                        region,
                        tensor.data_ptr() - bases[region],
                        list(tensor.shape),
                        list(tensor.stride()),
                        str(tensor.dtype),
                        [group],
                        index,
                    )
                )
            layers[name] = components
        tensors = [component for layer in layers.values() for component in layer]
        descriptor = resolve_cache_layout(config, tensors, CACHE_LAYOUT_PLUGINS)
        return cls(LAYOUT_METADATA_VERSION, build_layout_kind(descriptor), sizes, layers)

    def validate(self, metadata, owned: list[int], addresses: list[list[int]]) -> None:
        if self.version != LAYOUT_METADATA_VERSION or not self.kind:
            raise ValueError(f"Unsupported KV layout version or identity: {self.version}, {self.kind!r}")
        if not self.group_sizes or min(self.group_sizes) <= 0 or len(owned) != len(set(owned)):
            raise ValueError("Invalid KV layout groups or duplicate ownership")
        if set(self.layers) != {metadata.layer_names[index] for index in owned}:
            raise ValueError("KV layout does not match worker layer ownership")
        for index in owned:
            name = metadata.layer_names[index]
            group = metadata.group_indices[index]
            views = self.layers[name]
            bases = addresses[index]
            if not 0 <= group < len(self.group_sizes) or not views or len(bases) not in (1, len(views)):
                raise ValueError(f"Invalid KV layout group or component count for {name}")
            for position, view in enumerate(views):
                region = 0 if len(bases) == 1 else position
                if (
                    view.tensor_index != position
                    or view.region_index != region
                    or view.name != name
                    or view.group_ids != [group]
                    or view.offset < 0
                    or bases[region] <= 0
                    or len(view.shape) != len(view.stride)
                    or len(view.shape) < 2
                    or min(view.shape) <= 0
                    or min(view.stride) <= 0
                    or view.shape[0] != metadata.num_blocks * metadata.block_size_scales[index][region]
                ):
                    raise ValueError(f"Invalid KV component descriptor for {name}[{position}]")
                dtype = getattr(torch, view.dtype.removeprefix("torch."), None)
                if not isinstance(dtype, torch.dtype):
                    raise ValueError(f"Invalid KV dtype for {name}: {view.dtype}")
                stride = metadata.block_strides[index][region]
                extent = 1 + sum((size - 1) * step for size, step in zip(view.shape[1:], view.stride[1:]))
                if view.stride[0] * dtype.itemsize != stride or view.offset + extent * dtype.itemsize > stride:
                    raise ValueError(f"Invalid page stride or extent for {name}")


@dataclass(frozen=True)
class PeerLayout:
    local: MooncakeTransferMetadata
    remote: MooncakeTransferMetadataGroups
    target: WorkerLayout
    sources: dict[Rank, WorkerLayout]
    pairs: dict[int, list[LayerPair]]
    candidates: dict[int, dict[LayerPair, list[list[int]]]]


class TransferPlan(Protocol):
    """Map a request to physical pages and finish writes for one selected V2 rank."""

    def map_blocks(
        self, stage: MooncakePPTransferMetadata, pair: LayerPair, request: ReqMeta
    ) -> tuple[list[int], list[int]] | None: ...

    def execute(self, pp_rank: int, pcp_rank: int, tp_rank: int, entries: Bucket) -> None: ...


class CacheTransferStrategy(Protocol):
    target_kind: str
    converter_key: str

    def workspace(self, target: WorkerLayout, batch_blocks: int) -> int:
        """Bytes required by one staging buffer for ``batch_blocks`` blocks."""
        ...

    def create_converter(
        self,
        engine: Any,
        caches: dict[str, Any],
        target: WorkerLayout,
        buffers: list[torch.Tensor],
        batch_blocks: int,
    ) -> Any: ...

    def build_plan(self, peer: PeerLayout, converter: Any) -> TransferPlan: ...


class LayoutOffer(msgspec.Struct, frozen=True):
    version: int
    kind: str

    @classmethod
    def decode(cls, data: bytes) -> LayoutOffer:
        return msgspec.msgpack.decode(data, type=cls)

    def route_to(self, target: LayoutOffer):
        if self.version != LAYOUT_METADATA_VERSION or target.version != LAYOUT_METADATA_VERSION:
            raise ValueError("Unsupported KV layout handshake version")
        route = resolve_metadata_route(
            self.kind,
            target.kind,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
            source_metadata_version=self.version,
            target_metadata_version=target.version,
            registry=BUILTIN_CACHE_LAYOUT_REGISTRY,
        )
        if route.mode == "unsupported":
            raise ValueError(f"Unsupported KV transfer {self.kind} -> {target.kind}: {route.reason}")
        return route

    def reply(self, request: bytes, metadata: bytes) -> bytes:
        target = self.decode(request)
        route = self.route_to(target)
        return msgspec.msgpack.encode((self, target, route.converter_key, metadata))

    def unwrap(self, reply: bytes) -> tuple[LayoutOffer, bytes]:
        try:
            source, target, key, metadata = msgspec.msgpack.decode(
                reply, type=tuple[LayoutOffer, LayoutOffer, str | None, bytes]
            )
        except msgspec.DecodeError as exc:
            raise ValueError(
                "Mooncake peer rejected heterogeneous KV negotiation or does not support its metadata version"
            ) from exc
        if self != target or source.route_to(self).converter_key != key:
            raise ValueError("Inconsistent Mooncake KV layout negotiation")
        return source, metadata
