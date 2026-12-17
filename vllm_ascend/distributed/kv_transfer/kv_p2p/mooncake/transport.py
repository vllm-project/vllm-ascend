# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Transport adapters for HiSparse PD workers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (
    MEMFABRIC_ROLE_DECODE,
    MEMFABRIC_ROLE_PREFILL,
    MemfabricBackend,
    global_memfabric_te,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te

if TYPE_CHECKING:
    from vllm_ascend.hisparse.host_pool import MappedHostTensor


class _MemFabricTransport(MooncakeBaseConnectorWorker):
    def _get_transfer_engine(self, device_name: str | None) -> MemfabricBackend:
        extra = self.kv_transfer_config.kv_connector_extra_config or {}
        protocol = extra.get("memfabric_transfer_protocol", "device_urma")
        global_memfabric_te.configure(
            role=MEMFABRIC_ROLE_DECODE if self.kv_transfer_config.is_kv_consumer else MEMFABRIC_ROLE_PREFILL,
            device_id=torch.npu.current_device(),
            transfer_protocol=protocol,
            # The target of the transfer publishes the MemFabric session.
            store_server_role=MEMFABRIC_ROLE_DECODE if extra.get("use_layerwise") else MEMFABRIC_ROLE_PREFILL,
        )
        return global_memfabric_te.get_transfer_engine(self.side_channel_host)

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        global_memfabric_te.register_buffer(ptrs, lengths)


class _MooncakeAscendTransport(MooncakeBaseConnectorWorker):
    """Register existing device aliases without another ACL HostRegister.

    Push sources are local-only; Decode destinations must be remotely writable.
    The shared segment, not TransferEngine, owns the Host-to-device mapping.
    """

    _host_mappings: dict[int, MappedHostTensor]

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        device_ptrs, device_lengths, locations, accessible = [], [], [], []
        registered_host_pools: set[int] = set()
        for ptr, length in zip(ptrs, lengths, strict=True):
            if length < 0:
                raise ValueError("Mooncake registration length must be nonnegative")
            for base, size in getattr(self, "_host_pool_regions", {}).items():
                if ptr < base + size and base < ptr + length:
                    if ptr < base or ptr + length > base + size:
                        raise ValueError("Mooncake registration partially overlaps HiSparse Source")
                    if base not in registered_host_pools:
                        mapping = self._host_mappings[base]
                        device_ptrs.append(mapping.device_address(base, size))
                        device_lengths.append(size)
                        locations.append(f"npu:{mapping.device.index}")
                        accessible.append(True)
                        registered_host_pools.add(base)
                    break
            else:
                device_ptrs.append(ptr)
                device_lengths.append(length)
                locations.append(f"npu:{torch.npu.current_device()}")
                accessible.append(self.kv_transfer_config.is_kv_consumer)
        # One process-wide batch also preserves Main/Indexer sleep/wake tracking.
        global_te.register_buffer(device_ptrs, device_lengths, locations=locations, remote_accessible=accessible)
