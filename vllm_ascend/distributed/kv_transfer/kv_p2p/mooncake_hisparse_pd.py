# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Push Main into mapped Source and Indexer into NPU KV using Mooncake.

Reuse HiSparse's page/layout planner. Only local Main address selection and
registration differ from the MemFabric/URMA transport. Local CPU metadata stays
unchanged; only TE registration and Push handshake targets use device addresses.
"""

from __future__ import annotations

from dataclasses import replace

from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparseDestinationCaches,
    _HiSparsePushDestination,
    _HiSparsePushLayoutWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeTransferMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MooncakeAscendTransport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import as_kv_cache_tensors
from vllm_ascend.hisparse.host_pool import MappedHostTensor


class _MooncakeHiSparseDestination(_HiSparseDestinationCaches):
    """Bind allocator-owned mappings once; consumers never reconstruct views."""

    def _prepare_destination_caches(self, caches, transfer_group_ids):
        super()._prepare_destination_caches(caches, transfer_group_ids)
        self._host_mappings: dict[int, MappedHostTensor] = {}
        host_groups = transfer_group_ids.intersection(self.kv_cache_config.host_group_ids)
        for group_id in host_groups:
            for name in self.kv_cache_config.kv_cache_groups[group_id].layer_names:
                for cache in as_kv_cache_tensors(caches[name]):
                    mapping = MappedHostTensor.from_tensor(cache)
                    if not hasattr(mapping.tensor, "_mooncake_segment"):
                        raise ValueError("Mooncake HiSparse PD requires a Mooncake-owned CPU Source mapping")
                    self._host_mappings[cache.untyped_storage().data_ptr()] = mapping

    def _set_host_handshake_layout(self) -> None:
        super()._set_host_handshake_layout()
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        bases = [list(parts) for parts in metadata.kv_caches_base_addr]
        for index, name in enumerate(metadata.layer_names):
            if name in metadata.hisparse_host_layers:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                bases[index] = [MappedHostTensor.from_tensor(cache).address_of(cache) for cache in parts]
        # P must receive DVA targets, while Core/DMA retain their real CPU views.
        self.xfer_handshake_metadata = replace(metadata, kv_caches_base_addr=bases)


class MooncakeHiSparsePushSourceWorker(_MooncakeAscendTransport, _HiSparsePushLayoutWorker):
    """Layerwise P HBM -> D Main Host/Indexer HBM using Mooncake WRITE."""


class MooncakeHiSparsePushWorker(
    _MooncakeHiSparseDestination, _HiSparsePushDestination, MooncakeHiSparsePushSourceWorker
):
    """Decode target selection shared with MemFabric, Mooncake MR/handshake."""
