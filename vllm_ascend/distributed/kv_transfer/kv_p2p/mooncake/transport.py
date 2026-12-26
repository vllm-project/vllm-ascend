# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MemFabric transport shared by Mooncake Pull and Push workers."""

import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (
    MEMFABRIC_ROLE_BOTH,
    MEMFABRIC_ROLE_DECODE,
    MEMFABRIC_ROLE_PREFILL,
    MemfabricBackend,
    global_memfabric_te,
)


class _MemFabricTransport(MooncakeBaseConnectorWorker):
    def _get_transfer_engine(self, device_name: str | None) -> MemfabricBackend:
        extra = self.kv_transfer_config.kv_connector_extra_config or {}
        protocol = extra.get("memfabric_transfer_protocol", "device_urma")
        is_producer = bool(getattr(self.kv_transfer_config, "is_kv_producer", False))
        is_consumer = bool(getattr(self.kv_transfer_config, "is_kv_consumer", False))
        if is_producer and is_consumer:
            role = MEMFABRIC_ROLE_BOTH
        elif is_consumer:
            role = MEMFABRIC_ROLE_DECODE
        else:
            role = MEMFABRIC_ROLE_PREFILL
        global_memfabric_te.configure(
            role=role,
            device_id=torch.npu.current_device(),
            transfer_protocol=protocol,
            # The target of the transfer publishes the MemFabric session.
            store_server_role=MEMFABRIC_ROLE_DECODE if extra.get("use_layerwise") else MEMFABRIC_ROLE_PREFILL,
        )
        return global_memfabric_te.get_transfer_engine(self.side_channel_host)

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        global_memfabric_te.register_buffer(ptrs, lengths)
