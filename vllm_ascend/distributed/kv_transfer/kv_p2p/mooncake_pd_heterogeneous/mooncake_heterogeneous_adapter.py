# SPDX-License-Identifier: Apache-2.0
"""Adapter between the Mooncake connector and heterogeneous KV converters."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_pd_heterogeneous.mooncake_heterogeneous import (
    DSA_CANONICAL_KV_DIM,
    HETEROGENEOUS_STAGING_BATCH_BLOCKS,
    HETEROGENEOUS_STAGING_BUFFER_COUNT,
    HeterogeneousKVCacheTransfer,
    HeterogeneousPeerMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_pd_heterogeneous.mooncake_layout import (
    LAYOUT_METADATA_VERSION,
    KVCacheConverter,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_pd_heterogeneous.model_layouts.deepseek_v4 import (
    DEEPSEEK_V4_FLASH_FP8_PACKED,
    DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
)

STAGING_ALIGNMENT_BYTES = 2 * 1024 * 1024
DSA_INDEXER_KEY_BYTES = 128
MAX_PEER_ENGINE_ENTRIES = 16_000


@dataclass(frozen=True)
class HeterogeneousStagingAllocation:
    """Keep the backing allocation alive and describe its registered view."""

    storage: torch.Tensor
    buffers: list[torch.Tensor]
    registered_base_addr: int
    registered_size_bytes: int


class HeterogeneousKVTransferAdapter:
    """Own converter construction, staging allocation, and peer adaptation."""

    def __init__(
        self,
        engine: Any,
        kv_caches: dict[str, Any],
        group_block_sizes: list[int],
        staging_buffer: torch.Tensor | list[torch.Tensor] | None,
    ) -> None:
        self._converters: dict[str, KVCacheConverter] = {}
        self._peer_metadata: OrderedDict[str, dict[int, HeterogeneousPeerMetadata]] = OrderedDict()
        self._peer_metadata_lock = threading.Lock()
        if staging_buffer is not None:
            self._converters[DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8] = HeterogeneousKVCacheTransfer(
                engine, kv_caches, group_block_sizes, staging_buffer
            )

    @staticmethod
    def create_staging_allocation(
        *,
        kv_role: str,
        heterogeneous_enabled: bool,
        layout_kind: str,
        tensor_layouts: list[Any],
        group_block_sizes: list[int],
        kv_caches: dict[str, Any],
        use_compress: bool,
    ) -> HeterogeneousStagingAllocation | None:
        """Allocate aligned device buffers only for a supported FP8 consumer."""
        has_fp8_layout = any(layout.dtype == "torch.float8_e4m3fn" for layout in tensor_layouts)
        if not (
            kv_role == "kv_consumer"
            and heterogeneous_enabled
            and layout_kind == DEEPSEEK_V4_FLASH_FP8_PACKED
            and has_fp8_layout
            and use_compress
        ):
            return None

        if not kv_caches:
            raise RuntimeError("Heterogeneous KV staging allocation requires registered KV caches")
        first_cache = next(iter(kv_caches.values()))
        first_tensor = first_cache[0] if isinstance(first_cache, (tuple, list)) else first_cache
        max_group_block_size = max(group_block_sizes)
        canonical_bytes = (
            max_group_block_size * HETEROGENEOUS_STAGING_BATCH_BLOCKS * DSA_CANONICAL_KV_DIM * torch.bfloat16.itemsize
        )
        indexer_raw_bytes = (
            max_group_block_size * HETEROGENEOUS_STAGING_BATCH_BLOCKS * (DSA_INDEXER_KEY_BYTES + torch.float16.itemsize)
        )
        staging_size = canonical_bytes + indexer_raw_bytes
        total_staging_size = staging_size * HETEROGENEOUS_STAGING_BUFFER_COUNT
        storage = torch.empty(
            total_staging_size + STAGING_ALIGNMENT_BYTES,
            dtype=torch.uint8,
            device=first_tensor.device,
        )
        staging_offset = (-storage.data_ptr()) % STAGING_ALIGNMENT_BYTES
        aligned_staging = storage[staging_offset : staging_offset + total_staging_size]
        if aligned_staging.data_ptr() % STAGING_ALIGNMENT_BYTES != 0:
            raise RuntimeError(
                f"Heterogeneous KV staging region is not aligned: "
                f"addr=0x{aligned_staging.data_ptr():x}, alignment={STAGING_ALIGNMENT_BYTES}"
            )
        buffers = [
            aligned_staging[index * staging_size : (index + 1) * staging_size]
            for index in range(HETEROGENEOUS_STAGING_BUFFER_COUNT)
        ]
        return HeterogeneousStagingAllocation(
            storage=storage,
            buffers=buffers,
            registered_base_addr=aligned_staging.data_ptr(),
            registered_size_bytes=aligned_staging.numel(),
        )

    def supports(self, converter_key: str | None) -> bool:
        return converter_key in self._converters

    def register_peer(
        self,
        engine_id: str,
        remote_port: int,
        *,
        base_addrs: list[int],
        block_strides: list[int],
        tensor_layouts: list[Any],
        group_block_sizes: list[int],
        transfer_port: int,
    ) -> None:
        if not tensor_layouts:
            raise RuntimeError(
                "Heterogeneous KV transfer requires per-group tensor metadata; "
                f"the producer must advertise metadata_version >= {LAYOUT_METADATA_VERSION}."
            )
        peer = HeterogeneousPeerMetadata(
            base_addrs=base_addrs,
            block_strides=block_strides,
            tensor_layouts=tensor_layouts,
            group_block_sizes=group_block_sizes,
            transfer_port=transfer_port,
        )
        with self._peer_metadata_lock:
            peers_by_port = self._peer_metadata.get(engine_id)
            if peers_by_port is None:
                peers_by_port = {}
                self._peer_metadata[engine_id] = peers_by_port
                if len(self._peer_metadata) > MAX_PEER_ENGINE_ENTRIES:
                    self._peer_metadata.popitem(last=False)
            peers_by_port[remote_port] = peer

    def transfer(
        self,
        converter_key: str | None,
        req_meta: dict[str, Any],
        engine_id: str,
        remote_port: int,
    ) -> None:
        converter = self._converters.get(converter_key) if converter_key is not None else None
        if converter is None:
            raise RuntimeError("Heterogeneous KV route has no registered converter instance.")
        with self._peer_metadata_lock:
            peer = self._peer_metadata.get(engine_id, {}).get(remote_port)
        if peer is None:
            raise RuntimeError("Heterogeneous KV transfer requires per-group tensor metadata from the peer handshake.")
        converter.transfer(req_meta, peer)
