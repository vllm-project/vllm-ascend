# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep group capacity accounting while downstream owns NPU receive leases."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler import ECMooncakeScheduler
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import StoreLoadScheduler


class _PoolStoreLoadScheduler(StoreLoadScheduler):
    def _dispatch(self) -> None:
        """Dispatch FIFO tasks without assigning a CPU or NPU memory address."""
        for entry in self._entries.values():
            if entry.spec.offset < 0:
                # A nonnegative marker distinguishes dispatched tasks from
                # cancellable queued tasks; the pool alone chooses addresses.
                entry.spec = replace(entry.spec, offset=0)
                self._starts[entry.load_id] = entry.spec


class AscendECMooncakeScheduler(ECMooncakeScheduler):
    """Reuse shared-group admission; let the existing pool provide receive space."""

    _store_loading: StoreLoadScheduler | None

    def __init__(self, vllm_config: Any) -> None:
        super().__init__(vllm_config)
        config = MooncakeECConfig.from_vllm_config(vllm_config)
        if self._store_loading is not None:
            self._store_loading = _PoolStoreLoadScheduler(
                min(config.store_read_buffer_bytes, config.pool_size), config.store_max_pending_items
            )
