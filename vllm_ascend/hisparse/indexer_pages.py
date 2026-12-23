# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense Indexer aliases at the HiSparse cache/metadata binding boundary."""

from __future__ import annotations

import inspect
import math
import weakref
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, get_type_hints

import torch

if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionBackend, AttentionMetadataBuilder


@dataclass(frozen=True)
class IndexerPages:
    """Describe rows without retaining a tensor, allocation or model owner."""

    blocks: int
    rows: int
    stride_rows: int
    kernel_rows: int
    width: int

    @property
    def pages_per_block(self) -> int:
        return self.rows // self.kernel_rows

    @property
    def bank_pages(self) -> int:
        return self.stride_rows // self.kernel_rows

    @property
    def physical_pages(self) -> int:
        return (self.blocks - 1) * self.bank_pages + self.pages_per_block

    @classmethod
    def from_cache(cls, cache: torch.Tensor, alignment: int) -> IndexerPages | None:
        if alignment <= 0:
            raise ValueError("HiSparse Indexer page alignment must be positive")
        if cache.ndim != 4 or cache.shape[1] != 1 or cache.is_contiguous():
            return None
        blocks, _, rows, width = cache.shape
        if min(blocks, rows, width) <= 0 or cache.stride(3) != 1 or cache.stride(2) != width:
            return None
        stride_rows, remainder = divmod(cache.stride(0), width)
        if remainder or stride_rows < rows:
            return None
        kernel_rows = math.gcd(rows, stride_rows)
        if kernel_rows < alignment or kernel_rows % alignment:
            return None
        plan = cls(blocks, rows, stride_rows, kernel_rows, width)
        if plan.physical_pages >= 2**31:
            return None
        end = cache.storage_offset() + ((blocks - 1) * stride_rows + rows) * width
        if end * cache.element_size() > cache.untyped_storage().nbytes():
            raise ValueError("HiSparse Indexer pages exceed their backing allocation")
        return plan

    def dense_view(self, cache: torch.Tensor) -> torch.Tensor:
        return cache.as_strided(
            (self.physical_pages, 1, self.kernel_rows, self.width),
            (self.kernel_rows * self.width, self.kernel_rows * self.width, self.width, 1),
        )

    def expand_table(self, table: torch.Tensor) -> torch.Tensor:
        children = torch.arange(self.pages_per_block, dtype=table.dtype, device=table.device)
        expanded = table.unsqueeze(-1) * self.bank_pages + children
        return expanded.masked_fill(table.unsqueeze(-1) < 0, -1).flatten(1)

    def transfer_view(self, cache: torch.Tensor) -> torch.Tensor:
        """Recover logical pages, preserving bound or allocator axis order."""
        if cache.ndim != 4 or cache.shape[-1] != self.width:
            raise ValueError("HiSparse Indexer transfer view has incompatible dimensions")
        shape = list(cache.shape)
        axis = 2 if shape[1] == 1 else 1
        if shape[3 - axis] != 1:
            raise ValueError("HiSparse Indexer pages require one key head")
        if shape[0] == self.blocks and shape[axis] == self.rows:
            return cache
        if shape[0] != self.physical_pages or shape[axis] != self.kernel_rows:
            raise ValueError("HiSparse Indexer transfer view is from another cache binding")
        shape[0], shape[axis] = self.blocks, self.rows
        strides = list(cache.stride())
        strides[0] = self.stride_rows * self.width
        return cache.as_strided(shape, strides)


def _has_compressed_page_metadata(builder: type[AttentionMetadataBuilder]) -> bool:
    try:
        metadata = get_type_hints(builder.build).get("return")
    except (NameError, TypeError):
        return False
    required = {"block_table", "slot_mapping", "common_slot_mapping", "storage_block_size", "compress_ratio"}
    parameters = inspect.signature(builder.build).parameters
    return (
        is_dataclass(metadata)
        and required.issubset({field.name for field in fields(metadata)})
        and {"common_attn_metadata", "fast_build"}.issubset(parameters)
    )


@lru_cache
def _page_backend(backend: type[AttentionBackend]) -> type[AttentionBackend]:
    """Cache classes only; a binding never enters this process-lifetime cache."""
    builder = backend.get_builder_cls()
    if not _has_compressed_page_metadata(builder):
        return backend

    class PageMetadataBuilder(builder):  # type: ignore[valid-type, misc]
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            self._indexer_logical_rows = self.storage_block_size
            context = vllm_config.compilation_config.static_forward_context
            self._indexer_layers = tuple(weakref.ref(context[name]) for name in layer_names)
            self._indexer_table_plan: IndexerPages | None = None
            self._indexer_tables: dict[tuple[torch.Size, torch.dtype, torch.device], torch.Tensor] = {}

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            plans = {getattr(layer(), "_ascend_hisparse_indexer_pages", None) for layer in self._indexer_layers}
            if len(plans) != 1:
                raise ValueError("Shared HiSparse Indexer metadata requires matching page geometry")
            plan = plans.pop()
            self.storage_block_size = self._indexer_logical_rows
            if plan != self._indexer_table_plan:
                self._indexer_tables.clear()
                self._indexer_table_plan = plan
            if plan is not None:
                if plan.rows != self._indexer_logical_rows or self.compress_ratio <= 1:
                    raise ValueError("HiSparse Indexer metadata does not match the bound compressed pages")
                self.storage_block_size = plan.kernel_rows
                expanded = plan.expand_table(common_attn_metadata.block_table_tensor)
                key = expanded.shape, expanded.dtype, expanded.device
                table = self._indexer_tables.get(key)
                if table is None:
                    table = expanded
                    self._indexer_tables[key] = table
                else:
                    # Replay retains the table pointer captured during warmup.
                    # Refresh its contents rather than returning a new tensor.
                    table.copy_(expanded)
                common_attn_metadata = common_attn_metadata.replace(block_table_tensor=table)
            # The existing slot builder and draft-update method now consume
            # the same physical table and row count as the bound read cache.
            return super().build(common_prefix_len, common_attn_metadata, fast_build=fast_build)

    class PageBackend(backend):  # type: ignore[valid-type, misc]
        @staticmethod
        def get_builder_cls():
            return PageMetadataBuilder

    return PageBackend


def install_indexer_page_adapter(layer: Any, spec: Any, alignment: int) -> None:
    """Wrap this cache owner's public binding hooks only for HiSparse."""
    if getattr(layer, "_ascend_hisparse_page_adapter", False):
        return
    if callable(getattr(layer, "get_kv_cache_zeroing_views", None)):
        return
    get_backend = getattr(layer.get_attn_backend, "__func__", None)
    bind_cache = getattr(layer.bind_kv_cache, "__func__", None)
    backend = layer.get_attn_backend()
    if get_backend is None or bind_cache is None or _page_backend(backend) is backend:
        return
    owner = weakref.ref(layer)

    def get_attn_backend():
        return _page_backend(get_backend(owner()))

    def bind_kv_cache(cache):
        current = owner()
        plan = IndexerPages.from_cache(cache, alignment) if isinstance(cache, torch.Tensor) else None
        if plan is not None:
            # Supported block sizes are expressed in original-token units.
            size = plan.kernel_rows * spec.tokens_per_state
            supported = get_backend(current).get_supported_kernel_block_sizes(spec)
            if not any(size == value if isinstance(value, int) else size % value.base == 0 for value in supported):
                plan = None
        current._ascend_hisparse_indexer_pages = plan
        bind_cache(current, plan.dense_view(cache) if plan is not None else cache)

    def get_kv_cache_zeroing_views():
        current = owner()
        cache = current.kv_cache
        plan = getattr(current, "_ascend_hisparse_indexer_pages", None)
        if plan is None or not isinstance(cache, torch.Tensor) or cache.numel() == 0:
            return cache
        # The read alias spans other layers' pages. Recycling must zero this
        # layer's logical pages at their original bank stride, never that span.
        return plan.transfer_view(cache)

    layer.get_attn_backend = get_attn_backend
    layer.bind_kv_cache = bind_kv_cache
    layer.get_kv_cache_zeroing_views = get_kv_cache_zeroing_views
    layer._ascend_hisparse_page_adapter = True
