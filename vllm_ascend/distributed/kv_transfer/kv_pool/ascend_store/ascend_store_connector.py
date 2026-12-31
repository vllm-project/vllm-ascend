import threading
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import torch
import zmq
from vllm.config import VllmConfig
from vllm.distributed.kv_events import (
    KVCacheEvent,
    KVConnectorKVEvents,
    KVEventAggregator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.attention.backend import AttentionMetadata  # type: ignore
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder
from vllm.v1.worker import mamba_utils

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    get_layerwise_data_plane,
    get_layerwise_protocol,
    validate_layerwise_topology,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendStoreKVConnectorWorkerMetadata,
    is_kv_save_role,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import (
    AscendStoreKVConnectorStats,
    AscendStorePromMetrics,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import (
    KVPoolScheduler,
    get_zmq_rpc_path_lookup,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.prefill_reuse import SlotBarrier

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata


_LOOKUP_SHUTDOWN_POLL_MS = 100


class AscendStoreKVEvents(KVConnectorKVEvents):
    def __init__(self, num_workers: int) -> None:
        self._aggregator = KVEventAggregator(num_workers)

    def add_events(self, events: list[KVCacheEvent]) -> None:
        self._aggregator.add_events(events)

    def aggregate(self) -> "AscendStoreKVEvents":
        """
        Aggregate KV events and retain only common events.
        """
        common_events = self._aggregator.get_common_events()
        self._aggregator.clear_events()
        self._aggregator.add_events(common_events)
        self._aggregator.reset_workers()
        return self

    def increment_workers(self, count: int = 1) -> None:
        self._aggregator.increment_workers(count)

    def get_all_events(self) -> list[KVCacheEvent]:
        return self._aggregator.get_all_events()

    def get_number_of_workers(self) -> int:
        return self._aggregator.get_number_of_workers()

    def clear_events(self) -> None:
        self._aggregator.clear_events()
        self._aggregator.reset_workers()

    def __repr__(self) -> str:
        return f"<AscendStoreKVEvents events={self.get_all_events()}>"


class AscendStoreConnector(KVConnectorBase_V1, SupportsHMA):
    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """
        AscendStore requires PIECEWISE CUDA graph mode when layerwise
        operations are enabled.
        """
        return extra_config.get("use_layerwise", False)

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig | None = None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self.kv_role = vllm_config.kv_transfer_config.kv_role

        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.use_layerwise = extra_config.get("use_layerwise", False)
        self.consumer_is_to_put = extra_config.get("consumer_is_to_put", False)
        self.memcache_dp_init_barrier = extra_config.get("memcache_dp_init_barrier", True)
        self.backend_name = extra_config.get("backend", "mooncake").lower()
        self.layerwise_protocol = get_layerwise_protocol(self.backend_name)
        self.layerwise_data_plane = get_layerwise_data_plane(self.layerwise_protocol)
        self.use_block_key_layerwise = self.use_layerwise and self.layerwise_data_plane == "block_key"
        validate_layerwise_topology(self.layerwise_protocol, vllm_config.parallel_config, self.use_layerwise)

        connector_name = vllm_config.kv_transfer_config.kv_connector
        if connector_name == "MooncakeConnectorStoreV1":
            logger.warning(
                "It is recommended to use the AscendStoreConnector, "
                "as the MoonCakeStoreConnector will be removed in the future."
            )

        self._kv_cache_events: AscendStoreKVEvents | None = None

        self._current_step_has_real_forward = False
        self._mamba_copy_bufs = None
        # Handle to the (V2) mamba hybrid model state while its per-layer
        # align pre-copy is deferred behind this connector's layerwise loads.
        self._mamba_state: Any = None
        self.requires_mamba_state_copy_after_layer_load = self.use_layerwise
        # Opt in only for synchronous bulk loads, not background retrieval.
        self.requires_mamba_state_copy_after_load = not self.use_layerwise and not extra_config.get("load_async", False)

        self.connector_scheduler: KVPoolScheduler | None = None
        self.connector_worker: KVPoolWorker | None = None
        self.dspark_prefix_cache_enabled = False

        if role == KVConnectorRole.SCHEDULER:
            assert kv_cache_config is not None
            self.connector_scheduler = KVPoolScheduler(vllm_config, self.use_layerwise, kv_cache_config)
        else:
            self.connector_worker = KVPoolWorker(
                vllm_config,
                self.use_layerwise,
                kv_cache_config,
                memcache_dp_init_barrier=self.memcache_dp_init_barrier,
            )
            assert self.connector_worker is not None
            if not self.use_layerwise and vllm_config.parallel_config.rank == 0:
                self.lookup_server = LookupKeyServer(self.connector_worker, vllm_config)

    def shutdown(self):
        """Stop store users before closing the backend's native resources."""
        try:
            if self.connector_scheduler is not None:
                client = self.connector_scheduler.client
                try:
                    if client is not None:
                        client.close()
                finally:
                    self.connector_scheduler.store_scheduler.close()
        finally:
            if hasattr(self, "lookup_server"):
                self.lookup_server.close()
            if self.connector_worker is not None:
                self.connector_worker.shutdown()

    def configure_dspark_prefix_cache(self, vllm_config: VllmConfig) -> bool:
        """Opt the SFA DSpark producer into joint external prefix reuse.

        MultiConnector passes the parent config because a store child's config
        alone does not identify its SFA PD sibling. Other serving paths do not
        change their keys or layerwise hook layout.
        """
        if not self.use_layerwise or self.layerwise_data_plane != "gva" or self.kv_role != "kv_producer":
            return False
        keys = DSparkPrefixKeys.from_config(vllm_config)
        if keys is None:
            return False
        self.dspark_prefix_cache_enabled = True
        if self.connector_scheduler is not None:
            self.connector_scheduler.dspark_prefix_keys = keys
            # Retain a final prompt block for safe target/auxiliary recompute.
            self.connector_scheduler.use_eagle = True
        if self.connector_worker is not None:
            self.connector_worker.configure_dspark_prefix_cache(keys)
        return True

    def restore_dspark_prefix(self, metadata: Any, request_id: str, offset: int, block_ids: Any) -> int:
        assert self.connector_worker is not None
        cache = self.connector_worker.dspark_prefix_cache
        request = next((request for request in metadata.requests if request.req_id == request_id), None)
        if cache is None or request is None:
            raise RuntimeError("DSpark prefix hit has no registered draft cache or load metadata")
        return cache.restore(request, offset, block_ids)

    def save_dspark_prefix(self, metadata: Any, request_id: str, through_tokens: int, block_ids: Any) -> None:
        assert self.connector_worker is not None
        cache = self.connector_worker.dspark_prefix_cache
        request = next((request for request in metadata.requests if request.req_id == request_id), None)
        if cache is not None and request is not None:
            cache.save(request, through_tokens, block_ids)

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def set_xfer_handshake_metadata_pp_aware(
        self,
        metadata: dict[tuple[int, int], "KVConnectorHandshakeMetadata"],
    ) -> None:
        """Ignore P/D handshake metadata because AscendStore handles PP via pool keys."""
        pass

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side connectors output.
        """
        if self.connector_scheduler is not None:
            self.connector_scheduler.update_connector_output(connector_output)

        # Get the KV events
        kv_cache_events = connector_output.kv_cache_events
        if not kv_cache_events or not isinstance(kv_cache_events, AscendStoreKVEvents):
            return

        if self._kv_cache_events is None:
            self._kv_cache_events = kv_cache_events
        else:
            self._kv_cache_events.add_events(kv_cache_events.get_all_events())
            self._kv_cache_events.increment_workers(kv_cache_events.get_number_of_workers())
        return

    def take_events(self) -> Iterable["KVCacheEvent"]:
        """
        Take the KV cache events from the connector.

        Yields:
            New KV cache events since the last call.
        """
        if self._kv_cache_events is not None:
            self._kv_cache_events.aggregate()
            kv_cache_events = self._kv_cache_events.get_all_events()
            yield from kv_cache_events
            self._kv_cache_events.clear_events()
            self._kv_cache_events = None

    ############################################################
    # Worker Side Methods
    ############################################################
    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        """Pure forwarder: the layerwise transfer gate is evaluated by the worker.

        The connector must not derive the gate itself — the copy here was
        dropped by #14465 while this method still read it (crashing
        MultiConnector init), and restored by #15291. Gating at the
        data-plane consumer, where the flag is already derived, makes that
        class of regression structurally impossible and supersedes the
        connector-side flag entirely.
        """
        if self.connector_worker is None:
            return False
        return self.connector_worker.set_external_slot_release_waiter(waiter)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def bind_prefill_slots(self, provider: Callable[[], SlotBarrier]) -> bool:
        worker = self.connector_worker
        if worker is None or not worker.use_block_key_layerwise:
            return False
        if not is_kv_save_role(worker.kv_role, worker.consumer_is_to_put):
            raise ValueError("The Prefill Store must be configured to save KV")
        if (
            worker.use_mamba
            or len(worker.cacheable_group_ids) != worker.num_kv_cache_groups
            or any(family not in ("default", "c1") for family in worker.kv_cache_group_families)
        ):
            raise ValueError("Prefill snapshot ranges require dense, uncompressed token pages in every group")
        self._validate_prefill_snapshot_spec(worker.vllm_config)
        writers = worker._extra_config.get("layerwise_prefill_put_writers", 1)
        if type(writers) is not int or not 1 <= writers <= worker.tp_size:
            raise ValueError("layerwise_prefill_put_writers must be an integer between 1 and Prefill TP")
        if writers > 1 and (
            not worker.use_mla
            or worker.hf_config is None
            or worker.hf_config.model_type != "glm_moe_dsa"
            or worker.put_step != worker.tp_size
            or (worker.pp_size, worker.pcp_size, worker.dcp_size) != (1, 1, 1)
        ):
            raise ValueError("Multiple Prefill Store PUT writers require replicated GLM DSA KV without PP or CP")
        worker.layerwise_prefill_put_writers = writers
        worker.prefill_slot_provider = provider
        return True

    def configure_prefill_snapshots(self) -> None:
        scheduler = self.connector_scheduler
        if scheduler is not None and scheduler.use_block_key_layerwise:
            self._validate_prefill_snapshot_spec(scheduler.vllm_config)
            scheduler.prefill_snapshots = True

    @staticmethod
    def _validate_prefill_snapshot_spec(config: VllmConfig) -> None:
        # The CPU drafter takes the token immediately after a partial chunk.
        # The padded backup can instead select the end of the request.
        spec = config.speculative_config
        if spec is not None and (
            spec.method != "mtp"
            or spec.num_speculative_tokens != 1
            or not spec.disable_padded_drafter_batch
            or config.scheduler_config.async_scheduling
        ):
            raise ValueError("Prefill snapshots with MTP require one synchronous draft step and CPU next-token IDs")

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        """Fence the previous save before this step can reuse KV blocks.

        This hook is temporarily reused for deferred KV cache save
        synchronization and will be replaced by a dedicated mechanism.
        """
        assert self.connector_worker is not None
        self.connector_worker.wait_for_previous_save()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.use_layerwise:
            assert self.connector_worker is not None
            # Layerwise hooks need this step's tasks before target forward.
            # If scheduler_output.has_sync_kv_loads is False (e.g. save-only
            # steps), V1 calls start_load_kv after target forward, before MTP.
            # Target hooks have advanced current_layer by then, so preparing
            # the step there would reset the current layer before MTP.
            self._mamba_copy_bufs = None
            self.connector_worker.prepare_layerwise_step(connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        if not self.use_layerwise:
            self._mamba_copy_bufs = None
        metadata = self._get_connector_metadata()
        self._current_step_has_real_forward = forward_context is not None
        logger.debug(
            "KV pool connector start_load_kv metadata_requests=%d specs=%s",
            len(metadata.requests),
            [
                (
                    request.req_id,
                    None if request.load_spec is None else request.load_spec.can_load,
                    None if request.load_spec is None else request.load_spec.vllm_cached_tokens,
                    None if request.load_spec is None else request.load_spec.kvpool_cached_tokens,
                )
                for request in metadata.requests
            ],
        )
        self.connector_worker.start_load_kv(metadata)

    def restore_prefill_step(self, request_ids: Iterable[str], send_layer: Callable[[int], None]) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        covered = {
            request.req_id
            for request in metadata.requests
            if request.load_spec
            and request.load_spec.restore_only
            and request.prefill_history == request.target_token_len
        }
        if covered != set(request_ids) or len(covered) != len(metadata.requests):
            raise RuntimeError("Restore-only Prefill requires complete Store coverage for every request")
        self.connector_worker.restore_prefill_step(send_layer)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self.use_layerwise:
            return
        assert self.connector_worker is not None
        self.connector_worker.wait_for_layer_load()
        if self._mamba_copy_bufs is not None:
            mamba_utils.do_mamba_copy_block_for_layer(
                self._mamba_copy_bufs,
                layer_name,
            )
        # Mamba state copy must run AFTER this layer's load finishes,
        # otherwise the copy would race with the in-flight layerwise load and
        # read half-loaded state. The model state no-ops for non-mamba layers
        # and for layers whose copy already ran.
        if self._mamba_state is not None:
            self._mamba_state.do_mamba_copy_for_layer(layer_name)

    def prepare_mamba_state_copy(self, mamba_state_or_copy_bufs) -> bool:
        """Take over the mamba align pre-copy for this step.

        The V1 model runner passes its mamba copy buffers; each layer's copy
        is then executed from :meth:`wait_for_layer_load` via
        ``mamba_utils.do_mamba_copy_block_for_layer``. The V2 model runner
        passes its mamba hybrid model state from ``preprocess_state``; each
        layer's copy is executed from :meth:`wait_for_layer_load` right after
        that layer's KV load (conv/ssm state included) completes.
        """
        if not self.requires_mamba_state_copy_after_layer_load:
            return False
        if hasattr(mamba_state_or_copy_bufs, "do_mamba_copy_for_layer"):
            self._mamba_state = mamba_state_or_copy_bufs
        else:
            mamba_utils.prepare_mamba_copy_by_layer(mamba_state_or_copy_bufs)
            self._mamba_copy_bufs = mamba_state_or_copy_bufs
        return True

    def finish_mamba_state_copy(self) -> None:
        if self._mamba_copy_bufs is not None:
            try:
                mamba_utils.finish_mamba_copy_by_layer(self._mamba_copy_bufs)
            finally:
                self._mamba_copy_bufs = None
        self._mamba_state = None

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: "AttentionMetadata", **kwargs
    ) -> None:
        if not self.use_layerwise:
            return

        if not is_kv_save_role(self.kv_role, self.consumer_is_to_put):
            # A load-only consumer does not publish KV.
            return
        assert self.connector_worker is not None
        self.connector_worker.save_kv_layer(self._get_connector_metadata())

    def wait_for_save(self):
        if not is_kv_save_role(self.kv_role, self.consumer_is_to_put):
            # Don't do save if the role is kv_consumer
            return

        if self.use_layerwise:
            return

        assert self.connector_worker is not None
        self.connector_worker.wait_for_save(self._get_connector_metadata())

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        if self._current_step_has_real_forward:
            try:
                self.connector_worker.ensure_store_initialized()
            finally:
                self._current_step_has_real_forward = False
        done_sending, done_recving = self.connector_worker.get_finished(finished_req_ids, metadata)
        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return KV block IDs that failed to load on the worker."""
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_kv_cache_events(self) -> AscendStoreKVEvents | None:
        """
        Get the KV connector kv cache events collected during the last interval.
        """
        assert self.connector_worker is not None
        events = self.connector_worker.get_kv_events()
        if not events:
            return None

        ascend_store_kv_events = AscendStoreKVEvents(num_workers=1)
        ascend_store_kv_events.add_events(events)
        return ascend_store_kv_events

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_kv_cache_manager(kv_cache_manager)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)

    def has_pending_push_work(self) -> bool:
        return bool(self.connector_scheduler and self.connector_scheduler.sending_events)

    def build_connector_worker_meta(self) -> AscendStoreKVConnectorWorkerMetadata | None:
        assert self.connector_worker is not None
        return self.connector_worker.build_connector_worker_meta()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.get_stats()
        if self.connector_worker is not None:
            return self.connector_worker.get_stats()
        return None

    @classmethod
    def build_kv_connector_stats(cls, data: dict[str, Any] | None = None) -> KVConnectorStats:
        return AscendStoreKVConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return AscendStorePromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )


class LookupKeyServer:
    def __init__(
        self,
        pool_worker: KVPoolWorker,
        vllm_config: "VllmConfig",
    ):
        self.decoder = MsgpackDecoder()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,
        )

        self.pool_worker = pool_worker
        self.running = True

        def process_request():
            while self.running:
                if not self.socket.poll(timeout=_LOOKUP_SHUTDOWN_POLL_MS):
                    continue
                if not self.running:
                    break
                all_frames = self.socket.recv_multipart(copy=False)
                token_len = int.from_bytes(all_frames[0], byteorder="big")
                kv_group_ids = self.decoder.decode([all_frames[1]])
                hbm_hit_tokens = int.from_bytes(all_frames[2], byteorder="big")
                hashes_str = self.decoder.decode(all_frames[3:])
                result = self.pool_worker.lookup_scheduler(
                    token_len,
                    hashes_str,
                    kv_group_ids,
                    use_layerwise=False,
                    hbm_hit_tokens=hbm_hit_tokens,
                )
                logger.debug(
                    "KV pool lookup response token_len=%d groups=%s hit_tokens=%d",
                    token_len,
                    kv_group_ids,
                    result,
                )
                response = result.to_bytes(4, "big")
                self.socket.send(response)

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        self.thread.join()
        self.socket.close(linger=0)
        self.ctx.term()
