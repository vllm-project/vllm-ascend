# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse core cache admission; let the Worker allocate NPU receive buffers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import bypasses_encoder
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler import ECMooncakeScheduler
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import StoreLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.loading import StoreLoadScheduler
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import _MOONCAKE_TENSOR_HEADER
from vllm.utils.math_utils import round_up


class AscendStoreLoadScheduler(StoreLoadScheduler):
    _pool_bytes: int

    def select_loads(self, identifiers: list[str]) -> set[str]:
        """Reject objects which cannot fit one aligned NPU pool lease."""
        return {
            key
            for key in super().select_loads(identifiers)
            if round_up(_MOONCAKE_TENSOR_HEADER.size + self._specs[key].nbytes, 256) <= self._pool_bytes
        }

    def metadata(self) -> dict[str, StoreLoadSpec]:
        """Dispatch admitted hits; the Worker pool alone chooses real addresses."""
        return {
            entry.load_id: StoreLoadSpec(entry.identifier, self._specs[entry.identifier], 0, entry.request_id)
            for entry in self.take_loads()
        }


class AscendECMooncakeScheduler(ECMooncakeScheduler):
    """Keep Manager reservations and core lookup; dispatch to the NPU pool."""

    _store_loading: StoreLoadScheduler | None

    def __init__(self, vllm_config: Any) -> None:
        super().__init__(vllm_config)
        config = MooncakeECConfig.from_vllm_config(vllm_config)
        self._pool_bytes = config.pool_size
        self._step_pool_sizes: dict[str, int] = {}
        if self._store_loading is not None:
            loading = AscendStoreLoadScheduler(
                config.store_read_buffer_bytes, self._describe_store_input, self._lookup_store
            )
            loading._pool_bytes = config.pool_size
            self._store_loading = loading

    def _pool_input_bytes(self, request: Any, index: int) -> int:
        """Match Worker payload/header alignment without shrinking the encoder cache."""
        modality = request.mm_features[index].modality
        if bypasses_encoder(self._vllm_config, modality):
            return 0
        output = self._encoder_output_spec(request, index)
        size = round_up(output.nbytes, 256)
        if size > self._pool_bytes:
            raise ValueError("EC encoder output exceeds the fixed NPU pool; increase ec_buffer_size")
        if self._cross_encoder_cache and modality == "image":
            with_header = round_up(output.nbytes + _MOONCAKE_TENSOR_HEADER.size, 256)
            if with_header <= self._pool_bytes:
                size = with_header
        return size

    def plan_pool_inputs(self, manager: Any, request: Any, plan: Callable[[], Any]) -> Any:
        """Apply this step's fixed pool budget during core input selection.

        The Scheduler plans on one thread. Scope the additional cache-admission
        check to this call, including Store reservations, and restore the manager
        before returning. Keep only selected encodes and newly prepared GETs;
        encodes deferred by a GET do not consume the step's pool budget.
        """
        planned = dict(self._step_pool_sizes)
        previous_loads = set(self._store_loading._entries) if self._store_loading is not None else set()
        can_allocate = manager.can_allocate
        previous_override = vars(manager).get("can_allocate")

        def fits(req: Any, index: int, *args: Any, **kwargs: Any) -> bool:
            key = req.mm_features[index].identifier
            size = self._pool_input_bytes(req, index)
            if key not in planned and sum(planned.values()) + size > self._pool_bytes:
                return False
            if not can_allocate(req, index, *args, **kwargs):
                return False
            planned[key] = size
            return True

        manager.can_allocate = fits
        try:
            result = plan()
        finally:
            if previous_override is None:
                del manager.can_allocate
            else:
                manager.can_allocate = previous_override
        selected = {request.mm_features[i].identifier for i in [*result[0], *result[3]]}
        if self._store_loading is not None:
            selected.update(self._store_loading._entries.keys() - previous_loads)
        self._step_pool_sizes.update({key: planned[key] for key in selected if key in planned})
        return result

    def build_connector_meta(self, scheduler_output: Any) -> Any:
        """Reset the fixed per-step budget after dispatch, not on pool releases."""
        metadata = super().build_connector_meta(scheduler_output)
        self._step_pool_sizes.clear()
        return metadata

    def reset(self) -> None:
        super().reset()
        self._step_pool_sizes.clear()
