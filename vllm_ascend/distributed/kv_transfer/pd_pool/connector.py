# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pool-backed CPD facade; ordinary pool code owns layouts and MemCache I/O."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyServer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import transfers_mtp_cache
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
    shared_pool_uses_layerwise,
    validate_shared_pool,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDMetadata
from vllm_ascend.distributed.kv_transfer.pd_pool.scheduler import PoolPDScheduler
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker


class LayerwisePoolConnector(KVConnectorBase_V1, SupportsHMA):
    """Layerwise or bulk P writes and prefix-aware D reads in one shared pool."""

    _poll_pd_receive = False

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        # The local pool can start before a producer is selected. PD receives
        # carry their producer's Store topology independently of this default.
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        extra.setdefault("store_tp_size", vllm_config.parallel_config.tensor_parallel_size)
        if role == KVConnectorRole.SCHEDULER:
            logger.warning_once(
                "LayerwisePoolConnector is experimental. MemCache handoff soft pins are currently mocked."
            )
        validate_shared_pool(vllm_config, kv_cache_config, worker=role != KVConnectorRole.SCHEDULER)
        self.scheduler: PoolPDScheduler | None = None
        self.worker: PoolPDWorker | None = None
        self.lookup_server = None
        self._mamba_state = None
        handoff_ttl_s = vllm_config.kv_transfer_config.kv_connector_extra_config.get("handoff_ttl_s", 600)
        if type(handoff_ttl_s) not in (int, float) or not 5 <= handoff_ttl_s <= 3600:
            raise ValueError("Pool PD handoff_ttl_s must be between 5 and 3600 seconds")
        layerwise = shared_pool_uses_layerwise(vllm_config)
        # Use the same MRV2 extension points as ordinary AscendStore. The
        # runner owns checkpoint src/dst selection and the actual state copy.
        self.requires_mamba_state_copy_after_layer_load = layerwise
        self.requires_mamba_state_copy_after_load = not layerwise
        if role == KVConnectorRole.SCHEDULER:
            pool_scheduler = KVPoolScheduler(vllm_config, False, kv_cache_config)
            groups = pool_scheduler.shared_groups
            assert groups is not None
            self.target_groups = tuple(groups["target_groups"])
            self.prefix_groups = tuple(groups["prefix_groups"])
            _, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
            self.scheduler = PoolPDScheduler(
                pool_scheduler,
                need_truncate=groups["stateful"],
                request_hash_block_size=hash_block_size,
                hash_lookahead=vllm_config.num_hash_lookahead_tokens,
                handoff_ttl_s=handoff_ttl_s,
                local_tp=vllm_config.parallel_config.tensor_parallel_size,
                store_tp=vllm_config.kv_transfer_config.kv_connector_extra_config["store_tp_size"],
                handoff_schema=groups["handoff_schema"],
                transfer_mtp=transfers_mtp_cache(vllm_config),
                mtp_tokens=getattr(vllm_config.speculative_config, "num_speculative_tokens", 0),
            )
        else:
            pool = KVPoolWorker(vllm_config, False, kv_cache_config)
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config
            self.worker = PoolPDWorker(
                pool,
                extra_config=extra if layerwise and pool.kv_role == "kv_producer" else None,
                background_receive=pool.kv_role == "kv_consumer" and extra.get("background_pd_receive", True),
            )
            self.worker.handoff_store_tp = extra["store_tp_size"]
            self._poll_pd_receive = (
                extra.get("poll_pd_receive") is True
                and self.worker.receiver is not None
                and not pool.save_decode_cache
                and not layerwise
            )
            if vllm_config.parallel_config.rank == 0:
                self.lookup_server = LookupKeyServer(pool, vllm_config)

    def _get_scheduler(self) -> PoolPDScheduler:
        assert self.scheduler is not None
        return self.scheduler

    def _get_worker(self) -> PoolPDWorker:
        assert self.worker is not None
        return self.worker

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        # A PD handoff supplies the exact recurrent and circular state even
        # when attention has a longer local hit. Ordinary pool prefix loads
        # still require the cache groups to agree on a common boundary.
        config = self._kv_transfer_config
        return config.kv_role == "kv_consumer" and not config.kv_connector_extra_config.get("enable_lookup", False)

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config):
        return False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return None if vllm_config.model_config.use_mla else "HND"

    def get_loaded_kv_cache_group_ids(self, request):
        # Ordinary prefix loads do not restore request-lifetime rings. Retain
        # the selected PD load kind after allocation clears do_remote_prefill;
        # the scheduler also queries this contract when async receive ends.
        if request.request_id in self._get_scheduler().pd_load_requests:
            return self.target_groups
        return self.prefix_groups

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self._get_scheduler().get_num_new_matched_tokens(request, num_computed_tokens)

    def on_new_request(self, request):
        self._get_scheduler().on_new_request(request)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self._get_scheduler().update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        return self._get_scheduler().build_connector_meta(scheduler_output)

    def request_finished(self, request, block_ids):
        return self._get_scheduler().request_finished(request, (block_ids,))

    def request_finished_all_groups(self, request, block_ids):
        return self._get_scheduler().request_finished(request, block_ids)

    def bind_gpu_block_pool(self, block_pool):
        self._get_scheduler().pool.bind_gpu_block_pool(block_pool)

    def update_connector_output(self, output):
        self._get_scheduler().update_connector_output(output)

    def build_connector_worker_meta(self):
        # Pool saves pin committed Mamba checkpoints until every worker has
        # acknowledged publication. Forward the existing event protocol so
        # those references are released even after a request is cancelled.
        worker = self._get_worker()
        if worker.publication is None:
            return worker.pool.build_connector_worker_meta()
        meta, worker.prior_meta = worker.prior_meta, None
        return meta

    def has_pending_push_work(self):
        return bool(self.scheduler and self.scheduler.pool.has_pending_push_work())

    def register_kv_caches(self, caches):
        self._get_worker().pool.register_kv_caches(caches)

    def bind_connector_metadata(self, connector_metadata):
        if not isinstance(connector_metadata, PoolPDMetadata):
            raise TypeError("LayerwisePoolConnector requires PoolPDMetadata")
        super().bind_connector_metadata(connector_metadata)
        self._get_worker().prepare(connector_metadata)

    def start_load_kv(self, forward_context, **kwargs):
        self._get_worker().start_load(self._connector_metadata)

    def wait_for_layer_load(self, layer_name):
        # PD receives gate admission of the new request. Only ordinary P
        # prefix loads have per-layer work on the current forward.
        worker = self._get_worker()
        if worker.transfer.layerwise:
            worker.load_layer(layer_name)
            if self._mamba_state is not None:
                self._mamba_state.do_mamba_copy_for_layer(layer_name)

    def prepare_mamba_state_copy(self, model_state):
        if not self.requires_mamba_state_copy_after_layer_load:
            return False
        if not callable(getattr(model_state, "do_mamba_copy_for_layer", None)):
            raise TypeError("Pool PD requires the MRV2 deferred Mamba state-copy interface")
        self._mamba_state = model_state
        return True

    def finish_mamba_state_copy(self):
        self._mamba_state = None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        worker = self._get_worker()
        if worker.transfer.layerwise:
            worker.save_layer(layer_name)

    def prepare_prefix_block_reuse(self, step):
        worker = self._get_worker()
        if worker.publication is not None and (
            step.preempted_req_ids
            or step.scheduled_new_reqs  # MRv2 also re-admits preempted requests here.
            or worker.protected.intersection(step.finished_req_ids)
            or not step.total_num_scheduled_tokens
        ):
            worker.join_prefix()

    def bind_prefix_output(self, output):
        publication = self._get_worker().publication
        if publication is None:
            return
        if not hasattr(output, "take_kv_transfer_results"):
            publication.result()
            return
        take = output.take_kv_transfer_results

        def after_publication(result):
            publication.result()
            if take is not None:
                take(result)

        output.take_kv_transfer_results = after_publication

    def wait_for_save(self):
        self._get_worker().finish()

    @property
    def supports_transfer_polling(self) -> bool:
        return self._poll_pd_receive

    def get_transfer_results(self, finished_req_ids):
        return self._get_worker().take_results(finished_req_ids)

    def get_finished(self, finished_req_ids):
        result = self._get_worker().take_results(finished_req_ids)
        return result.finished_sending, result.finished_recving

    def get_block_ids_with_load_errors(self):
        # Block IDs alone do not identify a hybrid cache group. Report the
        # entire failed request through failed_recving instead; the scheduler
        # applies its configured fail/recompute policy across all groups.
        return set()

    def shutdown(self):
        try:
            if self.scheduler is not None:
                pool = self.scheduler.pool
                try:
                    if pool.client is not None:
                        pool.client.close()
                finally:
                    pool.store_scheduler.close()
        finally:
            try:
                if self.lookup_server is not None:
                    self.lookup_server.close()
            finally:
                if self.worker is not None:
                    self.worker.shutdown()
        super().shutdown()
