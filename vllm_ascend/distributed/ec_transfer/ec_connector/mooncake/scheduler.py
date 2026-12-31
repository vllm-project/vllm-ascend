# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse core cache admission; let the Worker allocate NPU receive buffers."""

from __future__ import annotations

from typing import Any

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
        if self._store_loading is not None:
            loading = AscendStoreLoadScheduler(
                config.store_read_buffer_bytes, self._describe_store_input, self._lookup_store
            )
            loading._pool_bytes = config.pool_size
            self._store_loading = loading
