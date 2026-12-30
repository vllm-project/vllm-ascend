# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side request gating for asynchronous embedding Store GET."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, Any

from vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    ECMooncakeScheduler,
)
from vllm.distributed.ec_transfer.ec_connector.utils import collect_ec_item_metadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import (
    AscendECMooncakeConnectorMetadata,
    AscendECMooncakeWorkerMetadata,
)
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING or not vllm_version_is("0.36.0"):
    from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import bypasses_encoder
    from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import TensorSpec
else:
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import TensorSpec


class _StoreGetState(Enum):
    """Describe GET progress, terminal outcomes, and detached request ownership."""

    PENDING = auto()
    HIT = auto()
    MISS = auto()
    FAILED = auto()
    ABANDONED = auto()


def store_transport(config: Any) -> bool:
    extra = config.ec_transfer_config.ec_connector_extra_config
    mode = extra.get("transfer_mode", "direct") if isinstance(extra, dict) else "direct"
    if mode not in ("direct", "store"):
        raise ValueError(f"Unknown ECMooncake transfer_mode: {mode}")
    if mode == "store" and extra.get("cross_encoder_cache"):
        raise ValueError("cross_encoder_cache is only supported in direct mode")
    return mode == "store"


class AscendECMooncakeScheduler(ECMooncakeScheduler):
    """Defer a request while its asynchronous Store GET runs on the worker."""

    _store_transport = False

    def __init__(self, vllm_config: Any) -> None:
        """Initialize asynchronous GET admission budgets and request waiters."""
        super().__init__(vllm_config)
        if not vllm_version_is("0.36.0"):
            # The NPU worker installs its own Store before start_services, so
            # it never starts the upstream StoreLoadWorker. Only dispatch GETs
            # through Ascend's ensure_cache_available / AsyncStoreGetExecutor.
            self._store_loading = None
        ec_config = vllm_config.ec_transfer_config
        assert ec_config is not None
        extra = ec_config.ec_connector_extra_config
        self._store_transport = store_transport(vllm_config)
        self._store_get_enabled = self._cross_encoder_cache
        configured_bytes = int(extra.get("ascend_store_get_async_bytes", 2 * 1024**3))
        self._store_get_max_bytes = configured_bytes if configured_bytes > 0 else 0
        self._store_get_bytes = 0
        self._store_get_states: dict[str, _StoreGetState] = {}
        self._store_get_sizes: dict[str, int] = {}
        self._store_get_waiters: dict[str, set[str]] = {}
        self._store_get_to_dispatch: dict[str, TensorSpec] = {}
        self._store_get_to_consume: set[str] = set()
        self._store_get_to_recompute: set[str] = set()
        self._store_get_to_discard: set[str] = set()

    def has_cache_item(self, identifier: str) -> bool:
        if self._store_transport:
            return self._is_consumer
        return super().has_cache_item(identifier)

    def update_state_after_free(self, request: Any, index: int) -> None:
        if not self._store_transport:
            super().update_state_after_free(request, index)

    def _release_store_get(self, identifier: str) -> None:
        """Remove GET bookkeeping and return its admission byte budget."""
        self._store_get_bytes -= self._store_get_sizes.pop(identifier)
        del self._store_get_states[identifier]
        self._store_get_waiters.pop(identifier, None)

    def ensure_cache_available(self, request: Any, num_computed_tokens: int) -> bool:
        """Admit uncached images and gate requests until their GETs resolve."""
        if self._store_transport:
            return True
        upstream_ready = super().ensure_cache_available(request, num_computed_tokens)
        if not self._store_get_enabled or not self._is_producer:
            return upstream_ready

        store_ready = True
        for index, feature in enumerate(request.mm_features):
            if feature.mm_position.offset + feature.mm_position.length <= num_computed_tokens:
                continue
            identifier = feature.identifier
            if feature.modality != "image" or identifier in self._local_cache:
                continue
            if not vllm_version_is("0.36.0") and bypasses_encoder(self._vllm_config, feature.modality):
                continue
            state = self._store_get_states.get(identifier)
            if state in (_StoreGetState.PENDING, _StoreGetState.ABANDONED):
                # An abandoned GET is still in flight. A new waiter reuses it
                # without a second dispatch or releasing its byte budget.
                self._store_get_states[identifier] = _StoreGetState.PENDING
                self._store_get_waiters[identifier].add(request.request_id)
                store_ready = False
                continue
            if state is not None:
                self._store_get_waiters[identifier].add(request.request_id)
                continue

            spec = self._encoder_output_spec(request, index)
            if self._store_get_bytes + spec.nbytes > self._store_get_max_bytes:
                # Bypassed items retain the existing synchronous Store path.
                continue
            self._store_get_states[identifier] = _StoreGetState.PENDING
            self._store_get_sizes[identifier] = spec.nbytes
            self._store_get_waiters[identifier] = {request.request_id}
            self._store_get_bytes += spec.nbytes
            self._store_get_to_dispatch[identifier] = spec
            store_ready = False
        return upstream_ready and store_ready

    def update_state_after_alloc(self, request: Any, index: int) -> None:
        """Mark terminal results for worker consumption after cache allocation."""
        if self._store_transport:
            if self._is_consumer:
                feature = request.mm_features[index]
                dtype = self._model_config.dtype
                vision = getattr(self._model_config.hf_config, "vision_config", None)
                width = getattr(vision, "out_hidden_size", None) or self._model_config.get_hidden_size()
                width *= 1 + len(getattr(vision, "deepstack_visual_indexes", None) or ())
                shape = (request.get_num_encoder_embeds(index), width)
                spec = TensorSpec(shape, str(dtype), shape[0] * width * dtype.itemsize)
                self._store_candidates.append((request.request_id, feature.identifier, spec))
            return
        super().update_state_after_alloc(request, index)
        identifier = request.mm_features[index].identifier
        state = self._store_get_states.get(identifier)
        if state in (
            _StoreGetState.HIT,
            _StoreGetState.MISS,
            _StoreGetState.FAILED,
        ):
            self._store_get_to_consume.add(identifier)
            if state is not _StoreGetState.HIT:
                self._store_get_to_recompute.add(identifier)
            self._release_store_get(identifier)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> AscendECMooncakeConnectorMetadata:
        """Transfer queued GET commands to the worker for this scheduler step."""
        base = super().build_connector_meta(scheduler_output)
        metadata = AscendECMooncakeConnectorMetadata(
            **vars(base),
            store_get_requests=self._store_get_to_dispatch,
            store_get_consume=self._store_get_to_consume,
            store_get_recompute=self._store_get_to_recompute,
            store_get_discard=self._store_get_to_discard,
        )
        self._store_get_to_dispatch = {}
        self._store_get_to_consume = set()
        self._store_get_to_recompute = set()
        self._store_get_to_discard = set()
        return metadata

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        """Apply worker outcomes and discard completed GETs with no waiters."""
        super().update_connector_output(connector_output)
        metadata = connector_output.ec_connector_worker_meta
        if not isinstance(metadata, AscendECMooncakeWorkerMetadata):
            return
        outcomes = (
            (metadata.store_get_hits, _StoreGetState.HIT),
            (metadata.store_get_misses, _StoreGetState.MISS),
            (metadata.store_get_failures, _StoreGetState.FAILED),
        )
        for identifiers, state in outcomes:
            for identifier in identifiers:
                current = self._store_get_states.get(identifier)
                if current is _StoreGetState.PENDING:
                    self._store_get_states[identifier] = state
                elif current is _StoreGetState.ABANDONED:
                    self._store_get_to_discard.add(identifier)
                    self._release_store_get(identifier)

    def request_finished(self, request: Any) -> tuple[bool, dict[str, Any] | None]:
        """Detach a request while retaining ownership of any running GET."""
        if self._store_transport:
            if not self._is_producer or not request.mm_features:
                return False, None
            items = collect_ec_item_metadata(request.mm_features, self._metadata_resolver)
            return False, items or None
        result = super().request_finished(request)
        for feature in request.mm_features:
            identifier = feature.identifier
            state = self._store_get_states.get(identifier)
            if state is None:
                continue
            waiters = self._store_get_waiters[identifier]
            waiters.discard(request.request_id)
            if waiters:
                continue
            if identifier in self._store_get_to_dispatch:
                del self._store_get_to_dispatch[identifier]
                self._release_store_get(identifier)
            elif state in (_StoreGetState.PENDING, _StoreGetState.ABANDONED):
                self._store_get_states[identifier] = _StoreGetState.ABANDONED
            else:
                self._store_get_to_discard.add(identifier)
                self._release_store_get(identifier)
        return result

    def has_pending_push_work(self) -> bool:
        """Keep scheduling while upstream pushes or asynchronous GETs need work."""
        # Terminal GET states may be gone before their commands reach the worker.
        return (
            super().has_pending_push_work()
            or bool(self._store_get_to_dispatch)
            or bool(self._store_get_to_consume)
            or bool(self._store_get_to_discard)
            or any(
                state in (_StoreGetState.PENDING, _StoreGetState.ABANDONED) for state in self._store_get_states.values()
            )
        )
