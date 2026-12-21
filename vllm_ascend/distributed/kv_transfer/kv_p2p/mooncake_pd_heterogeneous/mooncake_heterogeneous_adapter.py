"""V2 registration and snapshot-scoped route selection for heterogeneous pull."""

from __future__ import annotations

from dataclasses import dataclass

import msgspec
import torch

from .model_layouts.transfer import MODEL_TRANSFER_STRATEGIES
from .transfer_layout import LayoutOffer, ModelTransferStrategy, PeerLayout, TransferPlan, WorkerLayout

STAGING_ALIGNMENT_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class HeterogeneousStagingAllocation:
    """Keep the backing allocation alive and describe its registered view."""

    storage: torch.Tensor
    buffers: list[torch.Tensor]
    registered_base_addr: int
    registered_size_bytes: int


class HeterogeneousTransferPolicy:
    """One policy per worker; only the receiver thread resolves peer snapshots."""

    def __init__(self, strategies: tuple[ModelTransferStrategy, ...] = MODEL_TRANSFER_STRATEGIES) -> None:
        self.strategies = strategies
        self.staging: HeterogeneousStagingAllocation | None = None
        self.strategy: ModelTransferStrategy | None = None
        self.converter = None
        self._snapshot = None
        self._plan: TransferPlan | None = None

    @staticmethod
    def allocate_staging(device: torch.device, staging_size: int, buffer_count: int) -> HeterogeneousStagingAllocation:
        if staging_size <= 0 or buffer_count <= 0:
            raise ValueError("Invalid heterogeneous staging dimensions")
        total_staging_size = staging_size * buffer_count
        storage = torch.empty(
            total_staging_size + STAGING_ALIGNMENT_BYTES,
            dtype=torch.uint8,
            device=device,
        )
        staging_offset = (-storage.data_ptr()) % STAGING_ALIGNMENT_BYTES
        aligned_staging = storage[staging_offset : staging_offset + total_staging_size]
        if aligned_staging.data_ptr() % STAGING_ALIGNMENT_BYTES != 0:
            raise RuntimeError(
                f"Heterogeneous KV staging region is not aligned: "
                f"addr=0x{aligned_staging.data_ptr():x}, alignment={STAGING_ALIGNMENT_BYTES}"
            )
        buffers = [aligned_staging[index * staging_size : (index + 1) * staging_size] for index in range(buffer_count)]
        return HeterogeneousStagingAllocation(
            storage=storage,
            buffers=buffers,
            registered_base_addr=aligned_staging.data_ptr(),
            registered_size_bytes=aligned_staging.numel(),
        )

    def register(self, config, cache_config, caches, names, groups, addresses, regions, engine) -> bytes:
        self.target = WorkerLayout.describe(config, cache_config, caches, names, groups, addresses)
        self.offer = LayoutOffer(self.target.version, self.target.kind)
        if config.kv_transfer_config.is_kv_consumer:
            matches = [strategy for strategy in self.strategies if strategy.target_kind == self.target.kind]
            if len(matches) > 1:
                raise ValueError(f"Multiple transfer strategies for {self.target.kind}")
            if matches:
                self.strategy = matches[0]
                first = caches[names[0]]
                device = first[0].device if isinstance(first, (tuple, list)) else first.device
                self.staging = self.allocate_staging(device, *self.strategy.workspace(self.target))
                regions.ptrs.append(self.staging.registered_base_addr)
                regions.lengths.append(self.staging.registered_size_bytes)
                self.converter = self.strategy.create_converter(engine, caches, self.target, self.staging.buffers)
        return msgspec.msgpack.encode(self.target)

    def resolve_peer_plan(
        self, local, remote, pairs, candidates, offer: LayoutOffer | None = None
    ) -> TransferPlan | None:
        if remote is self._snapshot:
            return self._plan
        self.target.validate(local, list(range(len(local.layer_names))), local.kv_caches_base_addr)
        sources = {}
        routes = set()
        for pp_rank, stage in remote.metadata_by_pp_rank.items():
            for pcp_rank, replica in stage.metadata_by_pcp_rank.items():
                for tp_rank, worker in replica.metadata_by_tp_rank.items():
                    if not worker.transfer_layout:
                        raise ValueError("Heterogeneous KV transfer requires a versioned layout on both peers")
                    source = msgspec.msgpack.decode(worker.transfer_layout, type=WorkerLayout)
                    source.validate(stage, worker.layer_indices, worker.kv_caches_base_addr)
                    identity = LayoutOffer(source.version, source.kind)
                    if offer is not None and identity != offer:
                        raise ValueError("Producer worker layout differs from the negotiated offer")
                    route = identity.route_to(self.offer)
                    routes.add(route)
                    sources[pp_rank, pcp_rank, tp_rank] = source
        if len(routes) != 1:
            raise ValueError("Missing or inconsistent KV transfer routes across producer workers")
        route = routes.pop()
        peer = PeerLayout(local, remote, self.target, sources, pairs, candidates)
        if route.mode == "homogeneous":
            self._validate_direct(peer)
            plan = None
        elif (
            self.strategy is not None
            and self.strategy.converter_key == route.converter_key
            and self.converter is not None
        ):
            plan = self.strategy.build_plan(peer, self.converter)
        else:
            raise ValueError(f"No materializer for KV converter {route.converter_key!r}")
        self._snapshot, self._plan = remote, plan
        return plan

    @staticmethod
    def _validate_direct(peer: PeerLayout) -> None:
        for (pp_rank, _, _), source in peer.sources.items():
            stage = peer.remote.metadata_by_pp_rank[pp_rank]
            for local_index, remote_index in peer.pairs[pp_rank]:
                name = peer.local.layer_names[local_index]
                if name not in source.layers:
                    continue
                local_group = peer.local.group_indices[local_index]
                remote_group = stage.group_indices[remote_index]
                if (
                    peer.target.group_sizes[local_group] != source.group_sizes[remote_group]
                    or peer.local.layer_block_sizes[local_index] != stage.layer_block_sizes[remote_index]
                    or peer.local.block_lens[local_index] != stage.block_lens[remote_index]
                    or peer.local.block_strides[local_index] != stage.block_strides[remote_index]
                    or peer.local.block_size_scales[local_index] != stage.block_size_scales[remote_index]
                ):
                    raise ValueError(f"Incompatible direct KV page geometry for {name}")
                target_views = peer.target.layers[name]
                source_views = source.layers[name]
                if len(target_views) != len(source_views):
                    raise ValueError(f"Incompatible direct KV component count for {name}")
                for target, view in zip(target_views, source_views, strict=True):
                    if (view.dtype, view.offset, view.shape[1:], view.stride) != (
                        target.dtype,
                        target.offset,
                        target.shape[1:],
                        target.stride,
                    ):
                        raise ValueError(f"Incompatible direct KV component for {name}")
