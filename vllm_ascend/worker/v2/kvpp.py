# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_placement import (
    bundle_bytes,
    get_kvpp_allocation_plan,
)
from vllm_ascend.distributed.kvpp import BroadcastKVPPTransport
from vllm_ascend.distributed.parallel_state import get_kvpp_group

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.block_table import AscendBlockTables
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


def _uses_layerwise_store(transfer: Any) -> bool:
    if transfer is None:
        return False
    extra_config = getattr(transfer, "kv_connector_extra_config", None) or {}
    connectors = (
        extra_config.get("connectors", [])
        if transfer.kv_connector == "MultiConnector"
        else [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra_config}]
    )
    return any(
        connector.get("kv_connector") == "AscendStoreConnector"
        and (connector.get("kv_connector_extra_config") or {}).get("use_layerwise", False)
        for connector in connectors
    )


class KVPPBlockTable:
    """Mirror the single full-attention group without reading the device table back."""

    def __init__(
        self, shape: tuple[int, int], block_size: int, capacity: int, device: torch.device, packed_blocks: int
    ) -> None:
        self._rows: npt.NDArray[np.int64] = np.zeros(shape, dtype=np.int64)
        self._block_size = block_size
        self._capacity = capacity
        self._ids = torch.empty(packed_blocks, dtype=torch.long, device=device)
        self._key: tuple[bytes, bytes] | None = None
        self._count = 0

    def update(self, row: int, end: int, ids: Sequence[int], overwrite: bool, redirect: bool) -> None:
        if not overwrite and not len(ids):
            return
        # Replacing a request can shorten its row or reuse the same slot and counts.
        self._key = None
        if overwrite:
            self._rows[row].fill(0)
        self._rows[row, end - len(ids) : end] = 0 if redirect else ids

    def select(self, batch: Any) -> torch.Tensor:
        """Return sorted physical IDs covering the global batch's prior KV."""
        n = batch.num_reqs
        rows = batch.idx_mapping_np[:n]
        history = batch.num_computed_tokens_np[:n]
        counts = (history + self._block_size - 1) // self._block_size
        # All writes invalidate the key. Decode can reuse IDs until a request
        # crosses a block boundary, even though the contents change every step.
        key = rows.tobytes(), counts.tobytes()
        if key == self._key:
            return self._ids[: self._count]

        width = int(counts.max(initial=0))
        if width > self._rows.shape[1] or np.any(history < 0) or np.any((rows < 0) | (rows >= self._rows.shape[0])):
            raise ValueError("Invalid KVPP request history or block table row.")
        # All group members see the same scheduler assignments. Sorting the
        # union also makes the wire order independent of local batch ordering.
        valid = np.arange(width) < counts[:, None]
        ids = np.unique(self._rows[rows, :width][valid])
        if ids.size and (ids[0] <= 0 or ids[-1] >= self._capacity):
            raise ValueError("KVPP history contains a null or out-of-range physical block.")
        if ids.size > self._ids.numel():
            raise ValueError("KVPP history exceeds the planned active block workspace.")
        self._ids[: ids.size].copy_(torch.from_numpy(ids))
        self._count = ids.size
        self._key = key
        return self._ids[: self._count]


def block_views(
    raw: torch.Tensor, bundle: tuple[str, ...], specs: dict[str, Any], caches: dict[str, Any], capacity: int
) -> list[torch.Tensor]:
    """Expose each bundle as zero-copy [physical block, bytes] views."""
    views = []
    cursor = 0
    for name in bundle:
        spec = specs[name]
        end = cursor + capacity * spec.page_size_bytes
        cache = caches[name]
        parts = (cache,) if isinstance(cache, torch.Tensor) else cache
        if not parts or parts[0].data_ptr() != raw.data_ptr() + cursor:
            raise ValueError(f"Unexpected KVPP cache offset for {name}.")
        if getattr(spec, "contiguous_cache_components", False):
            # Each component spans all blocks, including any indexer scales.
            for part in parts:
                if not part.is_contiguous() or part.shape[0] % capacity or part.data_ptr() != raw.data_ptr() + cursor:
                    raise ValueError(f"Invalid KVPP component layout for {name}.")
                views.append(raw[cursor : cursor + part.nbytes].view(capacity, -1))
                cursor += part.nbytes
            if cursor != end:
                raise ValueError(f"Incomplete KVPP component span for {name}.")
        else:
            # A manager page may contain several consecutive kernel blocks.
            for part in parts:
                slots, remainder = divmod(part.shape[0], capacity)
                if remainder or slots * part.stride(0) * part.element_size() != spec.page_size_bytes:
                    raise ValueError(f"Invalid KVPP block stride for {name}.")
            views.append(raw[cursor:end].view(capacity, -1))
            cursor = end
    if cursor != raw.numel():
        raise ValueError("Invalid KVPP layer bundle size.")
    return views


class KVPPRuntime:
    """Bind contiguous cache storage to the shared layer prefetch scheduler."""

    def __init__(self, scheduler: KVPPScheduler | None = None, tables: AscendBlockTables | None = None) -> None:
        self.scheduler = scheduler
        self._tables = tables

    @classmethod
    def create_from_kv_cache(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        static_forward_context: dict[str, Any],
        kv_caches: dict[str, Any] | None = None,
        block_tables: Any = None,
    ) -> KVPPRuntime:
        config = KVPPConfig.from_vllm_config(vllm_config)
        if config.size <= 1:
            return cls()
        if kv_caches is None:
            kv_caches = {
                name: static_forward_context[name].kv_cache
                for group in kv_cache_config.kv_cache_groups
                for name in group.layer_names
            }
        group = get_kvpp_group()
        plan = get_kvpp_allocation_plan(kv_cache_config)
        if plan is None:
            raise ValueError("KVPP requires an initialized KVPP allocation plan on kv_cache_config.")
        if not plan.layer_owner_ranks:
            return cls()
        views: dict[str, list[torch.Tensor]] | None = None
        packed_blocks = 0
        if config.active_block_broadcast:
            if not hasattr(block_tables, "kvpp_blocks") or len(kv_cache_config.kv_cache_groups) != 1:
                raise ValueError("Active KVPP broadcast requires a single full-attention block table.")
            if plan.max_active_blocks is None:
                raise ValueError("Active KVPP broadcast requires a workspace budget.")
            packed_blocks = min(kv_cache_config.num_blocks, plan.max_active_blocks)
            views = {}
        layer_buffers = {}
        for name, bundle in plan.layer_bundles.items():
            if name not in plan.layer_owner_ranks:
                continue
            size = bundle_bytes(bundle, plan.logical_cache_spec, kv_cache_config.num_blocks)
            cache = kv_caches[name]
            first = cache if isinstance(cache, torch.Tensor) else cache[0]
            storage = first.untyped_storage()
            base = first.storage_offset() * first.element_size()
            # The allocator binds every component to this contiguous layer span.
            raw = torch.empty(0, dtype=torch.int8, device=first.device).set_(storage, base, (size,), (1,))
            layer_buffers[name] = raw
            if views is not None:
                views[name] = block_views(raw, bundle, plan.logical_cache_spec, kv_caches, kv_cache_config.num_blocks)
        if views is not None:
            block_tables.kvpp_blocks = KVPPBlockTable(
                block_tables.block_tables[0].gpu.shape,
                kv_cache_config.kv_cache_groups[0].block_size,
                kv_cache_config.num_blocks,
                block_tables.device,
                packed_blocks,
            )
        scheduler = KVPPScheduler(
            transport=BroadcastKVPPTransport(group, plan.layer_owner_ranks, layer_buffers, views, packed_blocks),
            attention_layer_names=tuple(layer_buffers),
            layerwise=_uses_layerwise_store(vllm_config.kv_transfer_config),
        )
        for name in layer_buffers:
            static_forward_context[name].impl.layerwise_kv_cache_hook = scheduler
        return cls(scheduler, block_tables if views is not None else None)

    def prepare_forward(self, has_history: bool, batch: AscendInputBatch | None = None) -> None:
        if self.scheduler is not None:
            if self._tables is not None:
                # Warmup writes to the null block, which never carries live KV.
                has_history = has_history and not self._tables.redirect_writes_to_null_block
                ids = None
                if has_history:
                    assert batch is not None and self._tables.kvpp_blocks is not None
                    ids = self._tables.kvpp_blocks.select(batch)
                self.scheduler.transport.block_ids = ids
            self.scheduler.schedule_forward(has_history)

    def complete_forward(self) -> None:
        if self.scheduler is not None:
            self.scheduler.complete_forward()


class KVPPScheduler:
    """Prefetch one layer ahead; Target execution ordinal selects scratch."""

    def __init__(
        self, transport: BroadcastKVPPTransport, attention_layer_names: tuple[str, ...], *, layerwise: bool = False
    ) -> None:
        self.layerwise = layerwise
        self.transport = transport
        self.attention_layer_names = attention_layer_names
        self._has_history = False
        self._next_attention_layer_index = 0
        self._prefetch_future: Future[None] | None = None
        self._npu_device_id = torch.npu.current_device()
        self._kv_transfer_stream = torch.npu.Stream()
        self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvpp-prefetch")

    def schedule_forward(self, has_history: bool) -> None:
        self._has_history = has_history
        self._next_attention_layer_index = 0
        if has_history and not self.layerwise:
            self.start_layer_prefetch(self.attention_layer_names[0])

    def start_layer_prefetch(self, layer_name: str) -> None:
        cache_ready = torch.npu.Event()
        cache_ready.record(torch.npu.current_stream())
        self._prefetch_future = self._prefetch_executor.submit(self.run_layer_prefetch, layer_name, cache_ready)

    def run_layer_prefetch(self, layer_name: str, cache_ready: Any) -> None:
        torch.npu.set_device(self._npu_device_id)
        if self.layerwise:
            get_kv_transfer_group().wait_for_layer_load_ready(layer_name)
        self.transport.prefetch(layer_name, cache_ready, self._kv_transfer_stream)

    def wait_for_layer(self, layer_name: str) -> None:
        if not self._has_history:
            return
        if self.layerwise and self._prefetch_future is None:
            self.start_layer_prefetch(layer_name)
        assert self._prefetch_future is not None
        self._prefetch_future.result()
        self._prefetch_future = None
        self._next_attention_layer_index += 1
        if self._next_attention_layer_index < len(self.attention_layer_names):
            self.start_layer_prefetch(self.attention_layer_names[self._next_attention_layer_index])

    def complete_forward(self) -> None:
        self._has_history = False
        self._next_attention_layer_index = 0
