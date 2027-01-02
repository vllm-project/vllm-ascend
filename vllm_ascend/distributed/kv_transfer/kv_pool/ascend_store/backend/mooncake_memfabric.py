# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Whole-block transfers from registered HiSparse tensors through a Store-owned TENT engine."""

import os
from typing import Any

from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import require_aligned_batch_results
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    DEVICE_BUFFER_ALIGNMENT,
    BufferDescriptor,
    MemoryLocation,
)


class MooncakeMemFabricBackend(MooncakeBackend):
    direct_registration_alignment = DEVICE_BUFFER_ALIGNMENT
    layerwise_data_plane = None

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        # MemFabric does not use the HIXL configuration validated by MooncakeBackend.
        raise ValueError(
            "HiSparse with mooncake_memfabric is disabled because a timed-out PUT can overwrite "
            "another pool object (kvcache-ai/Mooncake#4491)."
        )

    def _configure_transfer_engine(self, extra_config: dict[str, Any] | None) -> None:
        # Store setup sets the engine role that selects MF_STORE_PROTOCOL.
        self._use_store_independent_te = True
        self._use_fabric_mem = False
        self._buffers: list[BufferDescriptor] = []
        if self.config.enable_ssd_offload or self.config.enable_ssd_prefetch:
            raise ValueError("MemFabric whole-block transfers require a memory-only Store")

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if self.store is None or self._buffers:
            raise RuntimeError("Register all MemFabric buffers once on an open Store")
        if {b.memory_location for b in buffers} != {MemoryLocation.HOST, MemoryLocation.DEVICE}:
            raise ValueError("HiSparse requires a Host Source and a Device Indexer registration")
        ordered = sorted(buffers, key=lambda b: b.address)
        end = 0
        for b in ordered:
            if b.address % self.direct_registration_alignment or b.size_bytes % self.direct_registration_alignment:
                raise ValueError("MemFabric registration address and size must be 2 MiB aligned")
            if b.address < end:
                raise ValueError("Overlapping MemFabric registration ranges")
            end = b.address + b.size_bytes
        try:
            for b in ordered:
                result = self.store.register_buffer(b.address, b.size_bytes)
                if result != 0:
                    raise RuntimeError(f"Registering {b.memory_location.value} with MemFabric failed: {result}")
                self._buffers.append(b)
        except Exception:
            try:
                self.close()
            except Exception:
                logger.exception("MemFabric Store teardown also failed after registration failure")
            raise

    def close(self) -> None:
        # The pool worker joins its transfer threads before calling close.
        if self.store is None:
            return
        try:
            for b in reversed(self._buffers):
                result = self.store.unregister_buffer(b.address)
                if result != 0:
                    raise RuntimeError(f"Unregistering {b.memory_location.value} from MemFabric failed: {result}")
        finally:
            store = self.store
            self.store = None
            self._buffers.clear()
            result = store.close()
            if result != 0:
                raise RuntimeError(f"Closing the MemFabric Store failed: {result}")

    def release_for_recovery(self) -> None:
        """Unregister MemFabric buffers and close the store before a rebuild."""
        self.close()

    def _transfer(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        put: bool,
    ) -> list[int]:
        """Submit one address/size vector per key, using ranges from the caller's registered buffers."""
        if not keys:
            return []
        store = self.store
        if store is None:
            raise RuntimeError("Open the Mooncake Store before submitting a transfer")
        try:
            if put:
                config = self._build_replicate_config()
                # Group ids are best-effort: an unparsable key degrades to
                # ungrouped inside _compute_group_ids instead of raising,
                # because any exception here ends the worker below.
                group_ids = self._compute_group_ids(keys)
                self._apply_group_ids(config, group_ids)
                raw = store.batch_put_from_multi_buffers(keys, addrs, sizes, config)
            else:
                raw = store.batch_get_into_multi_buffers(keys, addrs, sizes)
            values = require_aligned_batch_results("MemFabric Store transfer", keys, raw)
            if any(value < 0 or (put and value != 0) for value in values):
                raise RuntimeError(f"Unconfirmed MemFabric transfer results: {values}")
        except Exception:
            # Raising would let the worker recycle these addresses while DMA may
            # still be pending. The live-serving admission check stays in force.
            logger.exception("MemFabric transfer completion unknown; terminating the worker before buffer reuse")
            os._exit(1)
        return values

    def put(self, keys, addrs, sizes, session_ids=None, *, memory_location: MemoryLocation | None = None) -> list[bool]:
        # session_ids (per-key session affinity) is a MemCache-only placement hint.
        values = self._transfer(keys, addrs, sizes, put=True)
        return [True] * len(values)

    def get(self, keys, addrs, sizes, *, memory_location: MemoryLocation | None = None) -> list[int]:
        values = self._transfer(keys, addrs, sizes, put=False)
        return [0 if size == sum(parts) else -1 for size, parts in zip(values, sizes)]
