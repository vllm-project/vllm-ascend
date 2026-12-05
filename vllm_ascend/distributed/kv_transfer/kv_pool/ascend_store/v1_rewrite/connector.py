# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from torch import Tensor
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.logger import logger

from .backend import open_backend
from .backend.mooncake import MooncakeBackend
from .config import resolve_config
from .metadata import LookupTemplates, StepPlan, WorkerReport
from .scheduler import KVPoolScheduler
from .transfer.layout import build_transfer_layout
from .worker import KVPoolWorker

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    from .backend.memcache import MemcacheBackend


class AscendStoreRewriteConnector(KVConnectorBase_V1, SupportsHMA):
    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        return KVCacheAccess.REGISTERS

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        return bool(extra_config.get("use_layerwise", False))

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig):
        super().__init__(vllm_config, role, kv_cache_config)
        parallel = vllm_config.parallel_config
        if parallel.distributed_executor_backend == "external_launcher" and parallel.world_size > 1:
            raise NotImplementedError("AscendStore requires one scheduler to collect all worker transfer results")
        if (
            vllm_config.attention_config.hisparse_config is not None
            or kv_cache_config.hisparse_host_num_blocks is not None
            or any(group.host_resident or group.role == "hisparse_source" for group in kv_cache_config.kv_cache_groups)
        ):
            raise NotImplementedError("HiSparse host ownership requires the AscendStoreConnector integration")
        config = self._config = resolve_config(vllm_config, kv_cache_config)
        self.use_layerwise = config["use_layerwise"]
        self.requires_mamba_state_copy_after_layer_load = self.use_layerwise
        self.requires_mamba_state_copy_after_load = not self.use_layerwise and not config["load_async"]
        self.supports_attention_prefetch_gate = self.use_layerwise
        self.supports_composite_kv_loads = self.use_layerwise
        self.supports_composite_kv_saves = self.use_layerwise
        self._scheduler = (
            KVPoolScheduler(vllm_config, kv_cache_config, config) if role == KVConnectorRole.SCHEDULER else None
        )
        self._worker: KVPoolWorker | None = None
        self._lookup_backend: MemcacheBackend | MooncakeBackend | None = None
        self._handshake: LookupTemplates | None = None
        self._slot_waiter: Callable[[int], None] | None = None

    def register_kv_caches(self, kv_caches: Mapping[str, Tensor | Sequence[Tensor]]) -> None:
        assert self.role == KVConnectorRole.WORKER
        if self._worker is not None:
            raise RuntimeError("AscendStore KV caches are already registered")
        model, cache, config = self._vllm_config, self._kv_cache_config, self._config
        views = kv_caches
        if getattr(model.cache_config, "use_kda_recoverssm", False):
            views = _persistent_state_views(model, cache, kv_caches)
        lookup, layout = build_transfer_layout(model, cache, views, config)
        hybrid = len(cache.kv_cache_groups) > 1 and not model.scheduler_config.disable_hybrid_kv_cache_manager
        backend = open_backend(model, cache, config)
        worker = KVPoolWorker(backend, cache, layout, config, backend.set_device, align_device=hybrid)
        try:
            if self._slot_waiter is not None:
                worker.set_external_slot_release_waiter(self._slot_waiter)
        except BaseException:
            worker.close()
            raise
        self._worker = worker
        groups = get_pp_group(), get_pcp_group(), get_tp_group()
        if config["enable_lookup"] and all(group.rank_in_group == 0 for group in groups):
            self._handshake = LookupTemplates(lookup)

    def on_kv_cache_ready(self) -> None:
        if self._worker is not None:
            self._worker.on_kv_cache_ready()

    def unregister_kv_caches(self) -> None:
        if self._worker is not None:
            self._worker.unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        if self._worker is not None:
            self._worker.restore_kv_caches()

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        return self._handshake

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        if not self._config["enable_lookup"]:
            return
        reports = [item for item in metadata.values() if isinstance(item, LookupTemplates)]
        if len(reports) != 1:
            raise ValueError("AscendStore expected lookup key templates from exactly one worker")
        assert self._scheduler is not None
        self._scheduler.bind_lookup(reports[0].groups, self._metadata_backend().lookup)

    def _metadata_backend(self) -> MemcacheBackend | MooncakeBackend:
        if self._lookup_backend is None:
            self._lookup_backend = open_backend(
                self._vllm_config, self._kv_cache_config, self._config, metadata_only=True
            )
        return self._lookup_backend

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        assert self._scheduler is not None
        self._scheduler.bind_kv_cache_manager(kv_cache_manager)

    def may_load_async(self, request: Request) -> bool:
        return self._config["load_async"] and self._config["enable_lookup"] and not request.skip_reading_external_kv

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        assert self._scheduler is not None
        return self._scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        assert self._scheduler is not None
        self._scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> StepPlan:
        assert self._scheduler is not None
        return self._scheduler.build_connector_meta(scheduler_output)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self._scheduler is not None
        self._scheduler.update_connector_output(connector_output)

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, None]:
        assert self._scheduler is not None
        return self._scheduler.request_finished(request)

    def request_finished_all_groups(self, request: Request, block_ids: tuple[list[int], ...]) -> tuple[bool, None]:
        assert self._scheduler is not None
        return self._scheduler.request_finished(request)

    def register_finished_partial_tail(
        self, request: Request, block_ids: tuple[list[int], ...], partial_tail_offloads: list[tuple[int, int, int]]
    ) -> bool:
        assert self._scheduler is not None
        return self._scheduler.register_finished_partial_tail(request, block_ids, partial_tail_offloads)

    def has_pending_push_work(self) -> bool:
        return self._scheduler is not None and self._scheduler.has_pending_push_work()

    def has_pending_block_frees(self) -> bool:
        return self._scheduler is not None and self._scheduler.has_pending_block_frees()

    def reset_cache(self) -> bool | None:
        if self._scheduler is None or self._config["backend"] != "mooncake":
            return None
        if self.use_layerwise:
            return False
        pool = self._kv_cache_manager.block_pool if self._kv_cache_manager is not None else None
        if not self._scheduler.prepare_reset(pool):
            return False
        try:
            backend = self._metadata_backend()
            assert isinstance(backend, MooncakeBackend)
            return backend.reset_store()
        except Exception:
            logger.exception("AscendStore could not reset the Mooncake store")
            return False

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        if self.role != KVConnectorRole.WORKER or not self.use_layerwise:
            return False
        self._slot_waiter = waiter
        if self._worker is not None:
            self._worker.set_external_slot_release_waiter(waiter)
        return True

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        assert self._worker is not None
        self._worker.handle_preemptions()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        assert self._worker is not None
        if not isinstance(connector_metadata, StepPlan):
            raise TypeError(f"Expected AscendStore StepPlan, got {type(connector_metadata).__name__}")
        super().bind_connector_metadata(connector_metadata)
        try:
            self._worker.bind_step(connector_metadata)
        except BaseException:
            self.clear_connector_metadata()
            raise

    def clear_connector_metadata(self) -> None:
        try:
            if self._worker is not None:
                self._worker.clear_step()
        finally:
            super().clear_connector_metadata()

    def reset_capture_state(self) -> None:
        self.clear_connector_metadata()

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        assert self._worker is not None
        self._worker.start_load()

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.use_layerwise and self.has_connector_metadata():
            assert self._worker is not None
            self._worker.wait_for_layer_load(layer_name)

    def wait_for_layer_load_ready(self, layer_name: str) -> None:
        if self.use_layerwise and self.has_connector_metadata():
            assert self._worker is not None
            self._worker.wait_for_layer_load_ready(layer_name)

    def finish_forward(self) -> None:
        if self.use_layerwise and self.has_connector_metadata():
            assert self._worker is not None
            self._worker.finish_forward()

    def prepare_mamba_state_copy(self, state: AscendMambaHybridModelState) -> bool:
        return self._worker is not None and self._worker.prepare_mamba_state_copy(state)

    def finish_mamba_state_copy(self) -> None:
        if self._worker is not None:
            self._worker.finish_mamba_state_copy()

    def save_kv_layer(self, layer_name: str, kv_layer: Tensor, attn_metadata: Any, **kwargs: Any) -> None:
        if self.use_layerwise and self.has_connector_metadata():
            assert self._worker is not None
            self._worker.save_layer(layer_name)

    def wait_for_save(self) -> None:
        assert self._worker is not None
        if sys.exc_info()[1] is not None:
            # The runner also finalizes after an interrupted forward. Its KV is incomplete.
            self.clear_connector_metadata()
            return
        self._worker.wait_for_save()

    def drain_queued_saves(self) -> None:
        if self._worker is not None:
            self._worker.handle_preemptions()

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        assert self._worker is not None
        return self._worker.get_transfer_results(finished_req_ids)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results(finished_req_ids)
        return results.finished_sending, results.finished_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self._worker is not None
        return self._worker.get_block_ids_with_load_errors()

    def build_connector_worker_meta(self) -> WorkerReport | None:
        assert self._worker is not None
        return self._worker.build_connector_worker_meta()

    def shutdown(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
            super().clear_connector_metadata()
        self._slot_waiter = None
        self._scheduler = None
        if self._lookup_backend is not None:
            self._lookup_backend.close_client()
            self._lookup_backend = None


def _persistent_state_views(
    model: VllmConfig, cache: KVCacheConfig, kv_caches: Mapping[str, Tensor | Sequence[Tensor]]
) -> Mapping[str, Tensor | Sequence[Tensor]]:
    """RecoverSSM transfers persistent state and leaves speculative verification records local."""
    from vllm.model_executor.model_loader.utils import get_model_cls
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    states = {
        name: spec
        for group in cache.transfer_groups
        for name, spec in group.kv_cache_specs.items()
        if isinstance(spec, MambaSpec) and name in kv_caches
    }
    if not states:
        return kv_caches
    for group in cache.transfer_groups:
        params = group.manager_config.params
        if isinstance(params, MambaManager.Params) and params.num_speculative_blocks:
            raise ValueError("RecoverSSM pooling requires zero speculative state blocks")
    model_cls = get_model_cls(model.model_config)
    functions = model_cls.get_mamba_state_copy_funcs({spec.mamba_type for spec in states.values()})
    views = dict(kv_caches)
    for name, spec in states.items():
        value = views[name]
        tensors = (value,) if isinstance(value, Tensor) else value
        count = len(functions[spec.mamba_type])
        if len(tensors) < count:
            raise ValueError(f"RecoverSSM needs {count} persistent state tensors for {name}, got {len(tensors)}")
        views[name] = tensors[:count]
    return views
