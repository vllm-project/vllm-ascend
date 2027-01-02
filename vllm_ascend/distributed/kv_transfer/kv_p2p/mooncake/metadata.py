# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Metadata types for Mooncake KV transfer connectors."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)


def _validate_layer_dcp_sizes(layer_names: list[str], layer_dcp_sizes: list[int]) -> None:
    if len(layer_dcp_sizes) != len(layer_names) or any(type(size) is not int or size < 1 for size in layer_dcp_sizes):
        raise ValueError("Mooncake layer_dcp_sizes must contain one positive integer per layer.")


@dataclass(frozen=True)
class MooncakeTransferMetadata(KVConnectorHandshakeMetadata):
    """Worker transfer information exchanged during the P/D handshake.

    All per-layer fields use layer_names order; each nested list preserves
    that layer's cache tensor order.
    """

    engine_id: str
    te_rpc_port: int
    block_size: int
    # Token stripe width used by this worker's CP slot mapping.
    cp_kv_cache_interleave_size: int
    num_blocks: int
    layer_names: list[str]
    # Effective sequence sharding for each layer, independent of global DCP.
    layer_dcp_sizes: list[int]
    layer_block_sizes: list[int]
    group_indices: list[int]
    kv_caches_base_addr: list[list[int]]
    block_strides: list[list[int]]
    block_lens: list[list[int]]
    block_shapes: list[list[tuple[int, ...]]]
    block_size_scales: list[list[int]]
    # Per layer: 0 for non-indexer caches, 1 for unreplicated indexers,
    # >1 for replicated indexers. Distinct from kernel blocks per scheduler page.
    indexer_replication_sizes: list[int]
    dcp_sharded: list[bool]
    local_ip: str = ""
    handshake_port: int = 0
    hisparse_host_layers: tuple[str, ...] = ()
    hisparse_shared_host: bool = False
    nhd_layers: tuple[str, ...] = ()
    kv_transforms: dict[str, str] = field(default_factory=dict)
    # Non-default per-layer MLA layouts (e.g. "token_interleaved:bfloat16").
    # Empty for legacy component-major MLA and non-MLA layers.
    mla_cache_layouts: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_layer_dcp_sizes(self.layer_names, self.layer_dcp_sizes)
        if self.cp_kv_cache_interleave_size <= 0:
            raise ValueError("Mooncake CP interleave size must be positive.")
        num_layers = len(self.layer_names)
        if len(self.indexer_replication_sizes) != num_layers or any(
            size < 0 for size in self.indexer_replication_sizes
        ):
            raise ValueError("Invalid per-layer indexer replication sizes.")
        per_layer_fields: tuple[tuple[str, Sequence[object]], ...] = (
            ("layer_block_sizes", self.layer_block_sizes),
            ("group_indices", self.group_indices),
            ("dcp_sharded", self.dcp_sharded),
            ("kv_caches_base_addr", self.kv_caches_base_addr),
            ("block_strides", self.block_strides),
            ("block_lens", self.block_lens),
            ("block_shapes", self.block_shapes),
            ("block_size_scales", self.block_size_scales),
        )
        for field_name, values in per_layer_fields:
            if len(values) != num_layers:
                raise ValueError(
                    f"Mooncake transfer metadata field {field_name!r} has {len(values)} layers, expected {num_layers}."
                )

        nested_per_layer_fields: tuple[tuple[str, Sequence[Sequence[object]]], ...] = (
            ("block_strides", self.block_strides),
            ("block_lens", self.block_lens),
            ("block_shapes", self.block_shapes),
            ("block_size_scales", self.block_size_scales),
        )
        for layer_index, layer_name in enumerate(self.layer_names):
            num_addrs = len(self.kv_caches_base_addr[layer_index])
            for field_name, per_layer_values in nested_per_layer_fields:
                values = per_layer_values[layer_index]
                if len(values) != num_addrs:
                    raise ValueError(
                        f"Mooncake transfer metadata for layer {layer_name!r} "
                        f"has {len(values)} {field_name}, expected {num_addrs}."
                    )
        unknown_mla_layouts = sorted(set(self.mla_cache_layouts) - set(self.layer_names))
        if unknown_mla_layouts:
            raise ValueError(f"Mooncake mla_cache_layouts references unknown layers: {unknown_mla_layouts}")


def validate_mla_cache_layouts(
    local: MooncakeTransferMetadata,
    remote: "MooncakeTransferMetadataGroups",
    *,
    require_remote_layers_covered: bool = False,
    reject_partial_coverage_with_mla_layouts: bool = False,
) -> None:
    """Reject mismatched MLA cache layouts or uncovered remote layers before transfer.

    When ``require_remote_layers_covered`` is True (PP=1 Push without KVPP),
    every layer published by the remote decode peer must exist in ``local``'s
    transferable owner set so Push cannot silently skip a missing layer and
    still report completion. When ``reject_partial_coverage_with_mla_layouts``
    is True (PP>1 or KVPP Push where one producer rank cannot prove global
    coverage), fail closed if either peer declares non-default MLA layouts
    while keeping legacy PP/KVPP Push unchanged.
    """
    local_layers = set(local.layer_names)
    remote_layers: dict[str, str | None] = {}
    for pp in remote.metadata_by_pp_rank.values():
        pp_layouts = getattr(pp, "mla_cache_layouts", None) or {}
        for name in pp.layer_names:
            layout = pp_layouts.get(name)
            if name in remote_layers and remote_layers[name] != layout:
                raise ValueError(
                    f"Mooncake remote metadata has conflicting MLA layouts for layer {name!r}: "
                    f"{remote_layers[name]!r} vs {layout!r}"
                )
            remote_layers[name] = layout
        for name, layout in pp_layouts.items():
            if name in remote_layers and remote_layers[name] != layout:
                raise ValueError(
                    f"Mooncake remote metadata has conflicting MLA layouts for layer {name!r}: "
                    f"{remote_layers[name]!r} vs {layout!r}"
                )
            remote_layers.setdefault(name, layout)

    local_layouts = getattr(local, "mla_cache_layouts", None) or {}
    has_mla_layouts = bool(local_layouts) or any(remote_layers.values())

    if reject_partial_coverage_with_mla_layouts and has_mla_layouts:
        raise ValueError(
            "Mooncake Push with non-default MLA cache layouts currently requires PP=1 without KVPP "
            "so each producer rank can verify full remote layer coverage before transfer."
        )

    if require_remote_layers_covered:
        missing = sorted(set(remote_layers) - local_layers)
        if missing:
            raise ValueError(f"Mooncake producer metadata is missing layers required by remote decode: {missing}")

    if not has_mla_layouts:
        return

    for name in sorted(local_layers & set(remote_layers)):
        local_layout = local_layouts.get(name)
        remote_layout = remote_layers.get(name)
        if local_layout != remote_layout:
            raise ValueError(
                f"Mooncake MLA cache layout mismatch for layer {name!r}: "
                f"local={local_layout!r}, remote={remote_layout!r}"
            )


@dataclass(frozen=True)
class MooncakeTPTransferMetadata:
    """TP-private connection and KV-cache address information."""

    te_rpc_port: int
    # PP-union layer indices physically owned by this TP rank. The address
    # table remains aligned with the PP-union layer order; unowned entries are
    # empty lists.
    layer_indices: list[int]
    kv_caches_base_addr: list[list[int]]
    local_ip: str
    handshake_port: int


@dataclass(frozen=True)
class MooncakePCPTransferMetadata:
    """Worker metadata for one PCP rank across its TP ranks."""

    metadata_by_tp_rank: dict[int, MooncakeTPTransferMetadata]


@dataclass(frozen=True)
class MooncakePPTransferMetadata:
    """Metadata shared by all PCP replicas belonging to one PP rank."""

    block_size: int
    # Token stripe width used by this worker's CP slot mapping.
    cp_kv_cache_interleave_size: int
    num_blocks: int
    layer_names: list[str]
    layer_dcp_sizes: list[int]
    layer_block_sizes: list[int]
    group_indices: list[int]
    block_strides: list[list[int]]
    block_lens: list[list[int]]
    block_shapes: list[list[tuple[int, ...]]]
    block_size_scales: list[list[int]]
    dcp_sharded: list[bool]
    metadata_by_pcp_rank: dict[int, MooncakePCPTransferMetadata]
    indexer_replication_sizes: list[int]
    hisparse_host_layers: tuple[str, ...] = ()
    nhd_layers: tuple[str, ...] = ()
    kv_transforms: dict[str, str] = field(default_factory=dict)
    mla_cache_layouts: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_layer_dcp_sizes(self.layer_names, self.layer_dcp_sizes)
        unknown_mla_layouts = sorted(set(self.mla_cache_layouts) - set(self.layer_names))
        if unknown_mla_layouts:
            raise ValueError(f"Mooncake PP mla_cache_layouts references unknown layers: {unknown_mla_layouts}")

    @cached_property
    def layer_name_to_index(self) -> dict[str, int]:
        """Local lookup cache for this immutable metadata snapshot; not a wire field."""
        return {name: index for index, name in enumerate(self.layer_names)}


@dataclass(frozen=True)
class MooncakeTransferMetadataGroups:
    """PP-grouped worker transfer metadata exposed by one DP scheduler."""

    engine_id: str
    scheduler_host: str
    scheduler_port: int
    pp_size: int
    pcp_size: int
    dcp_size: int
    tp_size: int
    use_kv_pp: bool
    metadata_by_pp_rank: dict[int, MooncakePPTransferMetadata]


@dataclass
class ReqMeta:
    """Request metadata required by the initial Mooncake pull path."""

    local_block_ids: BlockIds
    local_num_prompt_tokens: int
    num_external_tokens: int
    num_computed_tokens: int
    remote_block_ids: BlockIds
    remote_host: str
    remote_port: int
    remote_engine_id: str
    remote_request_id: str
    remote_num_prompt_tokens: int
    local_full_block_ids: BlockIds
    do_virtual: bool = False


@dataclass(frozen=True)
class PushReqMeta:
    """D allocation snapshot, installed before consuming completion messages."""

    request_id: str
    local_block_ids: tuple[tuple[int, ...], ...]
    num_computed_tokens: int
    num_external_tokens: int
    do_virtual: bool = False
    retained_window_start: int | None = None


@dataclass(frozen=True)
class PushSendReqMeta:
    """P source blocks and the prefill range scheduled for this step.

    num_computed_tokens includes the cached prefix. Locally resident prefixes
    are ready immediately; external prefixes and new tokens need layer events.
    """

    # Full D request ID, also used by completion messages.
    request_id: str
    local_block_ids: tuple[tuple[int, ...], ...]
    num_prompt_tokens: int
    num_computed_tokens: int
    num_scheduled_tokens: int
    remote_engine_id: str
    remote_host: str
    remote_port: int
    remote_block_ids: tuple[tuple[int, ...], ...]
    remote_num_computed_tokens: int
    remote_num_external_tokens: int
    remote_worker_addresses: tuple[tuple[int, int, int, str], ...]
    # External prefix adopted on P, distinct from D's requested transfer range.
    num_external_tokens: int = 0
    retained_window_start: int | None = None
    retained_window_groups: tuple[int, ...] = ()


class MooncakeConnectorMetadata(KVConnectorMetadata):
    """Scheduler-to-worker metadata for Mooncake KV transfers."""

    def __init__(self) -> None:
        self.requests: dict[str, ReqMeta] = {}
        self.push_requests: dict[str, PushReqMeta] = {}
        self.push_send_requests: dict[str, PushSendReqMeta] = {}
        # P request ID -> D completion routing, including pre-dispatch aborts.
        self.push_aborted_requests: dict[str, dict[str, Any]] = {}
        # D request ID -> whether the failed metaserver call never dispatched P.
        self.push_failed_requests: dict[str, bool] = {}
        self.requests_to_send: dict[str, float] = {}
        self.reqs_in_batch: set[str] = set()

    def add_new_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        local_num_prompt_tokens: int,
        num_external_tokens: int,
        kv_transfer_params: dict[str, Any],
        local_full_block_ids: BlockIds | None = None,
    ) -> None:
        self.requests[request_id] = ReqMeta(
            local_block_ids=local_block_ids,
            local_num_prompt_tokens=local_num_prompt_tokens,
            num_external_tokens=num_external_tokens,
            num_computed_tokens=kv_transfer_params.get("num_computed_tokens", 0),
            remote_block_ids=kv_transfer_params["remote_block_ids"],
            remote_host=kv_transfer_params["remote_host"],
            remote_port=kv_transfer_params["remote_port"],
            remote_engine_id=kv_transfer_params["remote_engine_id"],
            remote_request_id=kv_transfer_params["remote_request_id"],
            remote_num_prompt_tokens=kv_transfer_params["remote_num_prompt_tokens"],
            local_full_block_ids=local_full_block_ids or tuple(),
            do_virtual=kv_transfer_params.get("do_virtual", False),
        )

    def add_new_push_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        num_external_tokens: int,
        kv_transfer_params: dict[str, Any],
    ) -> None:
        self.push_requests[request_id] = PushReqMeta(
            request_id=request_id,
            local_block_ids=tuple(tuple(group) for group in local_block_ids),
            num_computed_tokens=kv_transfer_params["num_computed_tokens"],
            num_external_tokens=num_external_tokens,
            do_virtual=kv_transfer_params.get("do_virtual", False),
            retained_window_start=kv_transfer_params.get("retained_window_start"),
        )

    def add_new_push_send_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        num_prompt_tokens: int,
        num_computed_tokens: int,
        num_scheduled_tokens: int,
        kv_transfer_params: dict[str, Any],
        num_external_tokens: int = 0,
    ) -> None:
        """Snapshot one scheduled P chunk for the layerwise worker."""
        self.push_send_requests[request_id] = PushSendReqMeta(
            request_id=kv_transfer_params["remote_request_id"],
            local_block_ids=tuple(tuple(group) for group in local_block_ids),
            num_prompt_tokens=num_prompt_tokens,
            num_computed_tokens=num_computed_tokens,
            num_scheduled_tokens=num_scheduled_tokens,
            num_external_tokens=num_external_tokens,
            remote_engine_id=kv_transfer_params["remote_engine_id"],
            remote_host=kv_transfer_params["remote_host"],
            remote_port=kv_transfer_params["remote_port"],
            remote_block_ids=tuple(tuple(group) for group in kv_transfer_params["remote_block_ids"]),
            remote_num_computed_tokens=kv_transfer_params["remote_num_computed_tokens"],
            remote_num_external_tokens=kv_transfer_params["remote_num_external_tokens"],
            retained_window_start=kv_transfer_params.get("retained_window_start"),
            retained_window_groups=tuple(kv_transfer_params.get("retained_window_groups", ())),
            remote_worker_addresses=tuple(tuple(worker) for worker in kv_transfer_params["remote_worker_addresses"]),
        )


__all__ = [
    "MooncakeConnectorMetadata",
    "MooncakePCPTransferMetadata",
    "MooncakePPTransferMetadata",
    "MooncakeTPTransferMetadata",
    "MooncakeTransferMetadata",
    "MooncakeTransferMetadataGroups",
    "PushReqMeta",
    "PushSendReqMeta",
    "ReqMeta",
]
