# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""NPU pool reads using the core asynchronous Worker lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING, Literal

import torch
from vllm.distributed.ec_transfer.ec_connector.async_loading import ECAsyncLoadWorker
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import StoreLoadSpec, make_embedding_key
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import EmbeddingStoreOperationError
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_client import (
        AscendMooncakeEmbeddingStoreClient,
    )

_GetPayloadCallback = Callable[[dict[str, torch.Tensor]], list[Future[None]]]


class AscendStoreLoadWorker(ECAsyncLoadWorker):
    """Override device I/O; reuse core submit, progress, reset and shutdown."""

    def __init__(
        self,
        client: AscendMooncakeEmbeddingStoreClient,
        namespace: str,
        on_payloads: Callable[[str], _GetPayloadCallback] | None = None,
    ) -> None:
        super().__init__(thread_name_prefix="ec-store-get")
        self._client, self._namespace = client, namespace
        self._on_payloads = on_payloads

    def load(self, spec: StoreLoadSpec, device: torch.device | str) -> tuple[str, torch.Tensor] | Literal[False]:
        key = make_embedding_key(self._namespace, spec.identifier)
        callback = self._on_payloads(spec.identifier) if self._on_payloads is not None else None
        try:
            with self._client.pool_get_scope(callback):
                tensors = self._client.load_tensors_ready({key: spec.output}, device)
        except (EmbeddingStoreOperationError, OSError):
            logger.warning("Store GET failed; falling back to encoder", exc_info=True)
            return False
        tensor = tensors.get(key)
        return False if tensor is None else (spec.identifier, tensor)
