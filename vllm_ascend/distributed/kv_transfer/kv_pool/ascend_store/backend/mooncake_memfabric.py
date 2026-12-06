# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Whole-block transfers from registered HiSparse tensors through a Store-owned TENT engine."""

import json
import os
from bisect import bisect_right
from pathlib import Path
from typing import Any

from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import require_aligned_batch_results
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    DEVICE_BUFFER_ALIGNMENT,
    BufferDescriptor,
    MemoryLocation,
)


def _validate_trans_config() -> None:
    from mooncake import engine

    if os.getenv("MC_USE_TENT") != "1" or not getattr(engine, "SUPPORT_TENT", False):
        raise ValueError("MemFabric requires a TENT build and MC_USE_TENT=1")
    protocol = os.getenv("MF_STORE_PROTOCOL") or os.getenv("MF_PROTOCOL")
    if protocol not in {"device_rdma", "device_urma"} or "MC_FORCE_TCP" in os.environ:
        raise ValueError("Select device_rdma or device_urma for the Store and unset MC_FORCE_TCP")
    source = os.getenv("MC_TENT_CONF")
    if not source:
        raise ValueError("Set MC_TENT_CONF to a MemFabric Trans configuration")
    config = json.loads(source if source.lstrip().startswith("{") else Path(source).read_text(encoding="utf-8"))
    transports = config.get("transports", {})
    fabric = transports.get("memfabric", {})
    if fabric.get("enable") is not True or fabric.get("gva", {}).get("enabled", False):
        raise ValueError("Enable MemFabric Trans and disable GVA to register external HiSparse buffers")
    if config.get("use_legacy_transport_selection") or transports.get("force_tcp") or transports.get("force_fabric"):
        raise ValueError("TENT transport overrides conflict with MemFabric selection")
    policy = config.get("policy")
    if not isinstance(policy, list) or len(policy) != 1 or not isinstance(policy[0], dict):
        raise ValueError("Configure one TENT memory policy for MemFabric")
    rule = {k: v for k, v in policy[0].items() if k != "name"}
    if rule != {"segment_type": "memory", "transports": ["memfabric"]}:
        raise ValueError("The TENT memory policy must select only memfabric for both DDR and HBM")


class MooncakeMemFabricBackend(MooncakeBackend):
    direct_registration_alignment = DEVICE_BUFFER_ALIGNMENT
    strict_get_results = True
    layerwise_data_plane = None

    def _configure_transfer_engine(self, extra_config: dict[str, Any] | None, contribute_memory: bool) -> None:
        # Store setup sets the engine role that selects MF_STORE_PROTOCOL.
        self._use_store_independent_te = True
        self._use_fabric_mem = False
        self._buffers: list[BufferDescriptor] = []
        self._starts: list[int] = []
        if self.config.enable_ssd_offload or self.config.enable_ssd_prefetch:
            raise ValueError("MemFabric whole-block transfers require a memory-only Store")
        if contribute_memory:
            _validate_trans_config()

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
            self._starts = [b.address for b in ordered]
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
            self._starts.clear()
            result = store.close()
            if result != 0:
                raise RuntimeError(f"Closing the MemFabric Store failed: {result}")

    def _check_slices(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], location: MemoryLocation | None
    ) -> None:
        if self.store is None or not self._buffers:
            raise RuntimeError("Register the Host and Device buffers before submitting transfers")
        if len(keys) != len(addrs) or len(keys) != len(sizes):
            raise ValueError("Expected one address and size vector per key")
        for addresses, lengths in zip(addrs, sizes):
            if not addresses or len(addresses) != len(lengths):
                raise ValueError("Each transfer range needs an address and size")
            for ptr, length in zip(addresses, lengths):
                index = bisect_right(self._starts, ptr) - 1
                if index < 0:
                    raise ValueError("Transfer starts outside registered memory")
                b = self._buffers[index]
                if b.memory_location is not location or length <= 0 or ptr + length > b.address + b.size_bytes:
                    raise ValueError("Transfer exceeds the registered range for its memory location")

    def _transfer(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        location: MemoryLocation | None,
        *,
        put: bool,
    ) -> list[int]:
        self._check_slices(keys, addrs, sizes, location)
        if not keys:
            return []
        try:
            if put:
                raw = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, self._build_replicate_config())
            else:
                raw = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            values = require_aligned_batch_results("MemFabric Store transfer", keys, raw)
            if any(value < 0 or (put and value != 0) for value in values):
                raise RuntimeError(f"Unconfirmed MemFabric transfer results: {values}")
        except Exception:
            # Raising would let the worker recycle these addresses while DMA may
            # still be pending. The live-serving admission check stays in force.
            logger.exception("MemFabric transfer completion unknown; terminating the worker before buffer reuse")
            os._exit(1)
        return values

    def put(self, keys, addrs, sizes, *, memory_location: MemoryLocation | None = None) -> list[bool]:
        values = self._transfer(keys, addrs, sizes, memory_location, put=True)
        return [value == 0 for value in values]

    def get(self, keys, addrs, sizes, *, memory_location: MemoryLocation | None = None) -> list[int]:
        values = self._transfer(keys, addrs, sizes, memory_location, put=False)
        return [0 if size == sum(parts) else -1 for size, parts in zip(values, sizes)]
