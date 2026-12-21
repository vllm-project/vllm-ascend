# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""HiSparse-specific UMBP worker adaptations for Ascend KV cache views."""

from __future__ import annotations

from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import (
    UMBPStoreConnectorWorker,
)


class HiSparseUMBPStoreConnectorWorker(UMBPStoreConnectorWorker):
    """Keep Ascend tuple KV caches out of the generic layout planner."""

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        if self.layout is not None and self.layout.regions:
            layout_caches = {
                layer_name: cache[0] if isinstance(cache, (tuple, list)) else cache
                for layer_name, cache in kv_caches.items()
            }
            self.layout.register_kv_caches(layout_caches)
        self.runtime.register_buffers(kv_caches)
