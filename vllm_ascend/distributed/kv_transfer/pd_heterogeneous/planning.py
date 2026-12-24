"""Backend-neutral peer layout negotiation and transfer-plan construction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import msgspec

from .transfer_contract import (
    CacheTransferStrategy,
    LayerPair,
    LayoutOffer,
    PeerLayout,
    TransferPlan,
    WorkerLayout,
)

if TYPE_CHECKING:
    from ..kv_p2p.mooncake.metadata import MooncakeTransferMetadata, MooncakeTransferMetadataGroups


class TransferPlanner:
    """Resolve a peer route once and construct the selected materialization plan."""

    def __init__(self) -> None:
        self._snapshot = None
        self._plan: TransferPlan | None = None

    def resolve_peer_plan(
        self,
        target: WorkerLayout,
        offer: LayoutOffer,
        strategy: CacheTransferStrategy | None,
        converter: Any,
        local: MooncakeTransferMetadata,
        remote: MooncakeTransferMetadataGroups,
        pairs: dict[int, list[LayerPair]],
        candidates: dict[int, dict[LayerPair, list[list[int]]]],
        negotiated_offer: LayoutOffer | None = None,
    ) -> TransferPlan | None:
        if remote is self._snapshot:
            return self._plan
        target.validate(local, list(range(len(local.layer_names))), local.kv_caches_base_addr)
        sources = {}
        routes = set()
        for pp_rank, stage in remote.metadata_by_pp_rank.items():
            for pcp_rank, replica in stage.metadata_by_pcp_rank.items():
                for tp_rank, worker in replica.metadata_by_tp_rank.items():
                    if not worker.transfer_layout:
                        raise ValueError('Heterogeneous KV transfer requires a versioned layout on both peers')
                    source = msgspec.msgpack.decode(worker.transfer_layout, type=WorkerLayout)
                    source.validate(stage, worker.layer_indices, worker.kv_caches_base_addr)
                    identity = LayoutOffer(source.version, source.kind)
                    if negotiated_offer is not None and identity != negotiated_offer:
                        raise ValueError('Producer worker layout differs from the negotiated offer')
                    routes.add(identity.route_to(offer))
                    sources[pp_rank, pcp_rank, tp_rank] = source
        if len(routes) != 1:
            raise ValueError('Missing or inconsistent KV transfer routes across producer workers')
        route = routes.pop()
        peer = PeerLayout(local, remote, target, sources, pairs, candidates)
        if route.mode == 'homogeneous':
            self._validate_direct(peer)
            plan = None
        elif strategy is not None and strategy.converter_key == route.converter_key and converter is not None:
            plan = strategy.build_plan(peer, converter)
        else:
            raise ValueError(f'No materializer for KV converter {route.converter_key!r}')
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
                    raise ValueError(f'Incompatible direct KV page geometry for {name}')
                target_views = peer.target.layers[name]
                source_views = source.layers[name]
                if len(target_views) != len(source_views):
                    raise ValueError(f'Incompatible direct KV component count for {name}')
                for target_view, source_view in zip(target_views, source_views, strict=True):
                    if (source_view.dtype, source_view.offset, source_view.shape[1:], source_view.stride) != (
                        target_view.dtype,
                        target_view.offset,
                        target_view.shape[1:],
                        target_view.stride,
                    ):
                        raise ValueError(f'Incompatible direct KV component for {name}')
