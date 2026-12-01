# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Facade for the heterogeneous PD connector (Ascend NPU Prefill -> GPU Decode).

Decode runs *upstream* vLLM's ``MooncakeConnector`` unchanged, so only the
Prefill node needs this connector. It follows the Mooncake V2 shape: the facade
only selects a role implementation, and both implementations derive from the
shared V2 base classes so cache registration, transfer-engine lifecycle, spec
mapping and statistics behave like every other Ascend Mooncake connector.
"""

from typing import TYPE_CHECKING, cast

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import (
    MooncakeBaseConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.scheduler import (
    MooncakeHeterogeneousConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.worker import (
    MooncakeHeterogeneousConnectorWorker,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

__all__ = ["MooncakeHeterogeneousConnector"]


class MooncakeHeterogeneousConnector(MooncakeBaseConnector):
    """Prefill-side connector for Ascend NPU -> GPU Decode KV transfer."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        transfer_config = vllm_config.kv_transfer_config
        assert transfer_config is not None
        if not transfer_config.is_kv_producer:
            raise ValueError(
                "MooncakeHeterogeneousConnector implements the prefill (kv_producer) side only; the decode node must "
                "run upstream vLLM's MooncakeConnector with kv_role='kv_consumer'."
            )
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = self._create_scheduler(vllm_config, kv_cache_config)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = self._create_worker(vllm_config, kv_cache_config)
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def _create_scheduler(
        self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig"
    ) -> MooncakeHeterogeneousConnectorScheduler:
        return MooncakeHeterogeneousConnectorScheduler(vllm_config, str(self.engine_id), kv_cache_config)

    def _create_worker(
        self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig"
    ) -> MooncakeHeterogeneousConnectorWorker:
        return MooncakeHeterogeneousConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """Keep the model runner's natural layout.

        Unlike the same-vendor connectors this one does not move raw cache bytes:
        the worker converts to the decoder's fused layout while building the
        transfer, so forcing HND here would change the NPU layout for no benefit.
        """
        return None

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict) -> bool:
        """KV is pushed in one shot, so no piecewise graph split is needed."""
        return False

    def shutdown(self) -> None:
        # The worker owns the adapter socket and the bootstrap server; the base
        # facade only stops the scheduler.
        if self.connector_worker is not None:
            cast(MooncakeHeterogeneousConnectorWorker, self.connector_worker).shutdown()
        super().shutdown()
