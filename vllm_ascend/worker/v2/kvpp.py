# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_placement import (
    bundle_bytes,
    get_kvpp_allocation_plan,
)
from vllm_ascend.distributed.kvpp import BroadcastKVPPTransport
from vllm_ascend.distributed.parallel_state import get_kvpp_group
from vllm_ascend.worker.v2.kvpp_blocks import KVPPBlockTable, block_views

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
