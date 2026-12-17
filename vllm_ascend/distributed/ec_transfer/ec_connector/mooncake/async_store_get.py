# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Downstream pool GET execution with the core group's completion identifiers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import TensorSpec, make_embedding_key
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import StoreLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import EmbeddingStoreOperationError
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import AscendDeferredStoreBackend
    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_client import (
        AscendMooncakeEmbeddingStoreClient,
    )

_GetPayloadCallback = Callable[[dict[str, torch.Tensor]], list[Future[None]]]


@dataclass(frozen=True)
class _StoreGetResult:
    tensors: dict[str, torch.Tensor | None]
    failures: set[str]


class AsyncStoreGetExecutor:
    """Read through the existing NPU pool and direct-P2P callback on one FIFO worker."""

    def __init__(self, *, enabled: bool, device: str) -> None:
        self.enabled = enabled
        self._device = device
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ec-mooncake-store-get") if enabled else None
        )
        self._pending: dict[str, tuple[StoreLoadSpec, Future[_StoreGetResult]]] = {}
        self._store_client: AscendMooncakeEmbeddingStoreClient | None = None
        self._closed = False

    def _load_batch(
        self,
        store: AscendDeferredStoreBackend,
        expected: dict[str, TensorSpec],
        *,
        on_payloads: _GetPayloadCallback | None = None,
        lookup_hints: Mapping[str, bool] | None = None,
    ) -> _StoreGetResult:
        """Check existence and load hits with a callback scoped to this job."""
        identifiers = {make_embedding_key(store.namespace, identifier): identifier for identifier in expected}
        client = store.store_client
        try:
            hints = {} if lookup_hints is None else lookup_hints
            unknown = [key for key, identifier in identifiers.items() if identifier not in hints]
            fresh = dict(zip(unknown, client.batch_exists(unknown), strict=True))
            exists = [
                hints[identifier] if identifier in hints else fresh[key] for key, identifier in identifiers.items()
            ]
            hits = {
                pool_key: expected[identifier]
                for (pool_key, identifier), hit in zip(identifiers.items(), exists, strict=True)
                if hit
            }
            # Each background job carries its own callback while waiting for
            # pool space; a foreground operation cannot replace that callback.
            callback_scope = client.pool_get_scope(on_payloads) if hits and on_payloads is not None else nullcontext()
            with callback_scope:
                loaded = client.load_tensors_ready(hits, self._device)
        except (EmbeddingStoreOperationError, OSError):
            logger.warning(
                "Asynchronous Store GET failed; falling back to encoder",
                exc_info=True,
            )
            return _StoreGetResult({}, set(expected))

        tensors = {identifier: loaded.get(pool_key) for pool_key, identifier in identifiers.items()}
        return _StoreGetResult(tensors, set())

    def dispatch(
        self,
        store: AscendDeferredStoreBackend,
        loads: Mapping[str, StoreLoadSpec],
        *,
        on_payloads: _GetPayloadCallback | None = None,
        lookup_hints: Mapping[str, bool] | None = None,
    ) -> None:
        """Submit capacity-bounded FIFO batches while retaining per-image load IDs."""
        if not loads:
            return
        if self._closed or self._executor is None:
            raise RuntimeError("Store GET executor is closed or disabled")
        client = store.store_client
        self._store_client = client
        fresh: dict[str, tuple[str, StoreLoadSpec]] = {}
        for load_id, spec in loads.items():
            if load_id in self._pending:
                if self._pending[load_id][0] != spec:
                    raise ValueError("Conflicting Store load ID")
                continue
            if spec.identifier in fresh:
                raise ValueError("Duplicate Store image in dispatched loads")
            fresh[spec.identifier] = load_id, spec
        expected = {identifier: spec.output for identifier, (_, spec) in fresh.items()}
        for batch in client.iter_get_batches(expected):
            future = self._executor.submit(
                self._load_batch,
                store,
                batch,
                on_payloads=on_payloads,
                lookup_hints={
                    identifier: lookup_hints[identifier] for identifier in batch if identifier in lookup_hints
                }
                if lookup_hints
                else None,
            )
            for identifier in batch:
                load_id, spec = fresh[identifier]
                self._pending[load_id] = spec, future

    def poll(
        self,
        encoder_cache: dict[str, torch.Tensor] | None = None,
        on_loaded: Callable[[torch.Tensor, str], None] | None = None,
    ) -> tuple[dict[str, bool], set[str]]:
        """Publish only fully copied targets, and report each terminal load once."""
        if self._store_client is not None:
            self._store_client._check_healthy()
        rejected: dict[str, bool] = {}
        copied: set[str] = set()
        for load_id, (spec, future) in tuple(self._pending.items()):
            if not future.done():
                break
            result = future.result()
            tensor = result.tensors.get(spec.identifier)
            if tensor is None:
                rejected[load_id] = False
            elif encoder_cache is None:
                continue
            else:
                encoder_cache[spec.identifier] = tensor
                if on_loaded is not None:
                    on_loaded(tensor, spec.identifier)
                copied.add(load_id)
            del self._pending[load_id]
        return rejected, copied

    def reset(self) -> None:
        """Drain jobs at the caller's paused, fully drained reset boundary."""
        for _, future in self._pending.values():
            future.result()
        self._pending.clear()
        if self._store_client is not None:
            self._store_client._check_healthy()

    def close(self) -> None:
        """Join every GET before P2P, copy tracking or the shared pool is retired."""
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
        self.reset()
