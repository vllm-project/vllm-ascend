# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Mooncake connector facades.

The connector classes in this module bridge vLLM's KV connector interface to
the scheduler-side and worker-side Mooncake implementations. Transfer and
scheduling details belong in those implementations rather than in this facade.

``MooncakeConnector`` remains an alias for the pull-based connector.
``MooncakeConnectorV2`` selects pull or layerwise push from extra configuration.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.logger import logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.core.kv_cache_interface import (
    PartialKVHandoffDescriptor,
    resolve_partial_kv_handoff_descriptor,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    is_partial_kv_handoff_params,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    MooncakePullConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import MooncakePushConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import (
    MooncakeKVConnectorStats,
    MooncakePromMetrics,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import MooncakeKVCacheMixin

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


def _uses_memfabric(transfer: KVTransferConfig) -> bool:
    extra_config = transfer.kv_connector_extra_config or {}
    return transfer.kv_connector == "MooncakeConnectorV2" and extra_config.get("transfer_backend") == "memfabric"


class MooncakeBaseConnector(MooncakeKVCacheMixin, KVConnectorBase_V1, SupportsHMA):
    """Common facade for the Mooncake scheduler and worker implementations."""

    supports_partial_kv_handoff: bool = False

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None

        self._partial_kv_handoff: PartialKVHandoffDescriptor | None = resolve_partial_kv_handoff_descriptor(
            kv_cache_config, vllm_config
        )
        transfer = vllm_config.kv_transfer_config
        if self._partial_kv_handoff is not None and self._partial_kv_handoff.strict_outbound:
            if (
                type(self) is not MooncakePullConnector
                or transfer.kv_connector != "MooncakeConnectorV2"
                or _uses_memfabric(transfer)
                or (transfer.is_kv_consumer and transfer.is_kv_producer)
                or not getattr(getattr(vllm_config, "cache_config", None), "swa_bounded_replay", False)
            ):
                raise ValueError(
                    "Strict partial-KV handoff requires direct Mooncake V2 pull with a dedicated role "
                    "and SWA bounded replay."
                )

        self.engine_id: EngineId = transfer.engine_id
        self.kv_cache_config = kv_cache_config
        self.kv_transfer_config = transfer
        self.connector_scheduler: MooncakeBaseConnectorScheduler | None = None
        self.connector_worker: MooncakeBaseConnectorWorker | None = None
        self._local_decode_benchmark = self.kv_transfer_config.get_from_extra_config("local_decode_benchmark", False)
        if not isinstance(self._local_decode_benchmark, bool):
            raise ValueError("Mooncake local_decode_benchmark must be a boolean")
        if self._local_decode_benchmark:
            if self.kv_transfer_config.kv_role != "kv_consumer":
                raise ValueError("Mooncake local_decode_benchmark requires kv_role='kv_consumer'")
            if role == KVConnectorRole.SCHEDULER:
                logger.warning(
                    "Mooncake local_decode_benchmark is enabled. All requests use virtual prefill. "
                    "No prompt KV is transferred from a producer. Generated text is not valid for inference."
                )

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """Keep the backend layout for declared TP1 peers; use HND for head sharding."""
        if vllm_config.model_config is None:
            logger.warning_once(
                "Unable to detect the current vLLM model config; falling back to the default KV cache layout."
            )
            return None

        if vllm_config.model_config.use_mla:
            # MLA has no separate head dimension, so HND versus NHD does not
            # affect its transfer layout.
            return None

        transfer = vllm_config.kv_transfer_config
        if transfer is not None and vllm_config.parallel_config.tensor_parallel_size == 1:
            topology = transfer.kv_connector_extra_config or {}
            if all(topology.get(side, {}).get("tp_size") == 1 for side in ("prefill", "decode")):
                # Equal TP1 peers transfer whole pages; keep the backend's default layout.
                return None

        logger.info_once("MooncakeConnector is setting the KV cache layout to HND for direct D2D transfer.")
        return "HND"

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        # A virtual receive writes no KV. Reporting a restored group would
        # skip zeroing recycled blocks and incorrectly mark its SWA window as loaded.
        params = getattr(request, "kv_transfer_params", None)
        if params is not None and params.get("do_virtual") is True:
            return ()
        # vLLM's scheduler uses this for skip_zeroing_group_ids and for the
        # bounded SWA replay-window check: a full P/D transfer restores every
        # transfer group, while a partial-KV handoff restores only transferable
        # global groups so rebuild groups replay locally.
        if is_partial_kv_handoff_params(params):
            descriptor = getattr(self, "_partial_kv_handoff", None)
            if descriptor is None:
                descriptor = resolve_partial_kv_handoff_descriptor(
                    self._kv_cache_config, getattr(self, "_vllm_config", None)
                )
            transfer = getattr(self, "kv_transfer_config", None)
            is_kv_both = bool(transfer is not None and transfer.is_kv_consumer and transfer.is_kv_producer)
            vllm_config = getattr(self, "_vllm_config", None)
            has_bounded_replay = bool(getattr(getattr(vllm_config, "cache_config", None), "swa_bounded_replay", False))
            if descriptor is not None and (descriptor.strict_outbound or (is_kv_both and has_bounded_replay)):
                return descriptor.transferable_group_ids
        return self._kv_cache_config.transfer_group_ids

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        if self._local_decode_benchmark:
            # Replace routing before lease validation or proxy dispatch. The scheduler
            # mutates these fields, so never share them across requests in a batch.
            request.kv_transfer_params = {
                "do_remote_prefill": True,
                "do_virtual": True,
                # Pull metadata requires a block table and peer fields even for
                # virtual receives. The worker completes them before any lookup.
                "remote_block_ids": tuple([0] for _ in self.kv_cache_config.kv_cache_groups),
                "remote_engine_id": self.engine_id,
                "remote_request_id": request.request_id,
                "remote_num_prompt_tokens": request.num_prompt_tokens,
                "remote_host": "",
                "remote_port": 0,
            }
        self.connector_scheduler.on_new_request(request)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def set_xfer_handshake_metadata(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Set worker handshake metadata on the scheduler."""
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    def set_xfer_handshake_metadata_pp_aware(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Set PP-aware worker handshake metadata on the scheduler."""
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata_from_workers(metadata)

    ############################################################
    # Worker-side methods
    ############################################################

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Return requests whose receive and send operations have finished."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_results()

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return block IDs whose Mooncake KV load failed."""
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(cls, data: dict[str, Any] | None = None) -> KVConnectorStats:
        return MooncakeKVConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return MooncakePromMetrics(vllm_config, metric_types, labelnames, per_engine_labelvalues)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not load KV cache layer by layer."""

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """MooncakeConnector does not save KV cache explicitly."""

    def wait_for_save(self) -> None:
        """MooncakeConnector does not save KV cache explicitly."""

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Return this worker's out-of-band transfer handshake metadata."""
        assert self.connector_worker is not None
        return self.connector_worker.get_handshake_metadata()


class MooncakePullConnector(MooncakeBaseConnector):
    """Pull-based Mooncake KV transfer connector."""

    supports_partial_kv_handoff: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = self._create_scheduler(vllm_config, kv_cache_config)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = self._create_worker(vllm_config, kv_cache_config)
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def validate_inbound_kv_transfer_request(self, request: Any) -> None:
        """Validate inbound remote-prefill parameters before scheduler admission."""
        if getattr(self, "_local_decode_benchmark", False):
            # Local decode benchmark intentionally replaces incoming routing with
            # synthetic virtual metadata in on_new_request(); do not reject or
            # release original routing before that override runs.
            return
        if isinstance(self.connector_scheduler, MooncakePullConnectorScheduler):
            self.connector_scheduler.validate_inbound_request(request)

    def _create_scheduler(
        self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig"
    ) -> MooncakePullConnectorScheduler:
        return MooncakePullConnectorScheduler(vllm_config, str(self.engine_id), kv_cache_config)

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig") -> MooncakePullConnectorWorker:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        if _uses_memfabric(transfer):
            return _MemFabricPullWorker(vllm_config, str(self.engine_id), kv_cache_config)
        return MooncakePullConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)


class MooncakePushConnector(MooncakeBaseConnector):
    """Layerwise Push facade with role-specific initialization."""

    requires_full_blocks_on_update_after_alloc = True
    supports_composite_kv_saves = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)

        transfer_config = vllm_config.kv_transfer_config
        assert transfer_config is not None
        self.is_producer = transfer_config.is_kv_producer
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = MooncakePushConnectorScheduler(vllm_config, str(self.engine_id), kv_cache_config)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = self._create_worker(vllm_config, kv_cache_config)
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig") -> MooncakePushConnectorWorker:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        if not _uses_memfabric(transfer):
            return MooncakePushConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)

        from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
            _HiSparsePushWorker,
            _MemFabricPushWorker,
        )

        if transfer.is_kv_consumer and kv_cache_config.hisparse_host_num_blocks is not None:
            return _HiSparsePushWorker(vllm_config, str(self.engine_id), kv_cache_config)
        return _MemFabricPushWorker(vllm_config, str(self.engine_id), kv_cache_config)

    @property
    def supports_layerwise_buffer_reuse(self) -> bool:
        return (
            isinstance(self.connector_worker, MooncakePushConnectorWorker)
            and self.connector_worker.supports_layerwise_buffer_reuse
        )

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: "AttentionMetadata", **kwargs: Any
    ) -> None:
        assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
        self.connector_worker.save_kv_layer(layer_name)

    def wait_for_save(self) -> None:
        assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
        self.connector_worker.wait_for_save()

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
        self.connector_worker.wait_for_layer_reuse(layer_idx)

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
            self.connector_worker.shutdown()
        super().shutdown()


class MooncakeConnectorV2(MooncakeBaseConnector):
    """Select pull by default, or layerwise push via extra configuration."""

    def __new__(
        cls,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> MooncakeBaseConnector:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        return cls._get_connector_cls(transfer)(vllm_config, role, kv_cache_config)

    @staticmethod
    def _get_connector_cls(transfer: KVTransferConfig, *, use_hisparse: bool = False) -> type[MooncakeBaseConnector]:
        extra_config = transfer.kv_connector_extra_config or {}
        layerwise = extra_config.get("use_layerwise", False)
        if use_hisparse:
            from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
                _HiSparseMooncakePullConnector,
                _HiSparseMooncakePushConnector,
            )

            return _HiSparseMooncakePushConnector if layerwise else _HiSparseMooncakePullConnector
        return MooncakePushConnector if layerwise else MooncakePullConnector


# Backward compatibility: MooncakeConnector is the pull-based connector.
MooncakeConnector = MooncakePullConnector


__all__ = [
    "MooncakeBaseConnector",
    "MooncakeConnector",
    "MooncakeConnectorV2",
    "MooncakePullConnector",
    "MooncakePushConnector",
]
