# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused LIM + Copy-SFA plumbing for Ascend HiSparse.

Layering (design doc §5):

- Core ``HiSparseCacheHandle`` / ``HiSparseRuntime`` stay the single owner of the
  source / resident / hot tables and ``request_state_indices``. This module only
  *aligns* them per batch (state row -> batch row) into persistent buffers; it
  never derives new residency information.
- ``AscendHiSparseFusedOps`` is created by ``AscendHiSparseBackend.create_cache_ops``
  and attached as ``cache_ops.fused``. The index-group leader owns one instance and
  followers share it, exactly like ``ResolverWorkspace``.
- ``sfa_hisparse.py`` only registers the indexer ``topk_selector`` and routes the
  ``copy_sfa`` branch; it contains no metadata derivation.
- Decode-only and mixed batches: decode rows are the prefix
  ``[0, num_decode_tokens)`` and go through LIM + Copy-SFA. In a mixed batch the
  prefill suffix keeps the ordinary Lightning-Indexer TopK (inside ``lim_select``)
  and the existing prefill attention path in ``AscendHiSparseImpl._execute_prefill``.

Operators (``VLLM_ASCEND_HISPARSE_FUSED`` turns the path on): the C8 kernels
``torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_manage`` and
``torch.ops._C_ascend.hisparse_fused_scatter_copy_quant_sparse_flash_attention``,
compiled into the vllm-ascend wheel together with their vendored custom-op tree
(one pip install); the csrc interface docs are the contract. Both read the Core-owned
``resident / hot_block_table`` and derive from them what the old interface took
as arguments: the hot budget is the number of leading non-null
``hot_block_table`` entries times ``kv_block_size``, an offloaded block is a null
``resident_block_table`` entry, and both tables share Core's null marker. The
plan shows LIM at most 255 hot columns per request, the
budget range the kernel takes (see plan_for_batch). LIM
works on source token ids, so it never needs the source table. The kernels own
the hot bookkeeping: ``cache_slots_pool`` (source token -> hot slot,
``CACHE_SLOT_NULL`` = not resident) is this module's buffer, written by LIM, not
Core's resolver state. ``request_state`` is replaced by ``is_first_fill``: 1 when
the kernel's per-request history cannot be extended (first LIM call, hot region
allocated or freed, rewound sequence), 0 when it can. ``num_valid_rows`` bounds
the real requests; graph padding appends the rest. ``dst_slot = -1`` means "no
hot slot" (null).

Host refill: Copy-SFA reads the host pool itself. LIM's request-level miss
plan (``miss_src_ids`` source token ids, ``miss_dst_slots`` hot slots,
``miss_counts``) is handed to the kernel as its ``copy_*`` lists together
with the host pool as a device-address view of its pinned registration: one
launch refills the hot slots from it and computes the attention. The kernels
are resolved once from the installed vllm-ascend extension (``_native_namespace``
publishes the vendored op package path before importing it) and bound at engine
init (create_fused_ops), never lazily mid-graph.
"""

from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.indexer import INDEXER_K_CACHE_SLOT, INDEXER_SCALE_CACHE_SLOT
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.utils import bootstrap_custom_op_env, vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
    from vllm_ascend.hisparse.plan_pipeline import AicpuPlanStream
    from vllm_ascend.hisparse.qlih_fe import EvictionStream, QlihFeGroup

# Mirror the kernel constants of sfa_kv_offload (kept local to avoid importing
# the KV-offload manager from the HiSparse package).
LIM_TOPK = 2048
# Upper bound on the query rows a single decode request may own: MTP gives a
# request several rows per step. plan_for_batch rejects a batch that exceeds it
# instead of deriving a per-request row count the kernels do not take.
LIM_MAX_QUERY_ROWS = 14
LIM_CACHE_BLOCK_SIZE = 128
# Capacity of the per-request union miss list: LIM writes [B, 32768] and
# Copy-SFA reads the same buffer as [B, 1, 32768].
LIM_UNION_ROWS = 32768
# ``cache_slots_pool`` entry of a source token without a hot copy.
CACHE_SLOT_NULL = -(2**31)

# Rows of the aligned block-table buffer: source, resident and hot tables.
_SOURCE_TABLE, _RESIDENT_TABLE, _HOT_TABLE = range(3)

# The pip-installed vllm-ascend extension registers the HiSparse kernels under
# this torch namespace; importing the package also publishes the CANN op
# package path (the vendored OPP tree built together with the extension).
_NATIVE_PACKAGE = "vllm_ascend.vllm_ascend_C"
_NATIVE_NAMESPACE = "_C_ascend"
_NATIVE_LIM = "hisparse_fused_quant_lightning_indexer_manage"
_NATIVE_COPY_SFA = "hisparse_fused_scatter_copy_quant_sparse_flash_attention"
_NATIVE_HOST_VIEW = "hisparse_c8_host_view"

# Dequant scale dtype the LIM kernel takes for each index-key dtype: the INT8
# C8 indexer (A3) stores FP16 scales, the FP8 E4M3FN one (A5) stores FP32.
_LIM_SCALE_DTYPES = {torch.int8: torch.float16, torch.float8_e4m3fn: torch.float32}
# Query heads the LIM kernel accepts.
_LIM_QUERY_HEADS = (32, 64)
# LIM reads at most this many hot pages per request (255 x 128 = 32,640 rows).
_LIM_MAX_HOT_PAGES = 32640 // LIM_CACHE_BLOCK_SIZE


def fused_ops_enabled() -> bool:
    """Bring-up switch; replace with an AscendConfig field once the kernel lands."""
    return os.environ.get("VLLM_ASCEND_HISPARSE_FUSED", "").lower() in (
        "1",
        "copy_sfa",
        "true",
    )


def host_block_table(cache: HiSparseCacheHandle) -> torch.Tensor | None:
    """The request-to-Host page table under either Core name.

    vLLM 0.35.0 calls it ``source_block_table``. vLLM main renamed it to
    ``host_block_table`` when ``swap_in`` became ``resolve_residency``.
    """
    if vllm_version_is("0.35.0"):
        return cache.source_block_table
    return cache.host_block_table


def _missing_native_ops(namespace: Any) -> list[str]:
    required = (_NATIVE_LIM, _NATIVE_COPY_SFA, _NATIVE_HOST_VIEW)
    return [name for name in required if not hasattr(namespace, name)]


def _stream_capturing() -> bool:
    """Whether the current stream is recording a graph (patchable in tests)."""
    return torch.npu.is_current_stream_capturing()


def _native_namespace() -> Any:
    """The kernels' torch namespace, importing their package once to register it."""
    namespace = getattr(torch.ops, _NATIVE_NAMESPACE)
    if _missing_native_ops(namespace):
        try:
            # The vendor directory must lead ASCEND_CUSTOM_OPP_PATH before the
            # extension imports: CANN scans tiling tables during device init
            # and cannot see paths appended after process start (EZ1008).
            bootstrap_custom_op_env()
            importlib.import_module(_NATIVE_PACKAGE)
        except ImportError as exc:
            raise RuntimeError(
                f"Ascend HiSparse fused LIM / Copy-SFA need the compiled vllm-ascend kernels: rebuild the "
                f"vllm-ascend wheel so that '{_NATIVE_PACKAGE}' registers torch.ops.{_NATIVE_NAMESPACE}. ({exc})"
            ) from exc
    return getattr(torch.ops, _NATIVE_NAMESPACE)


@dataclass
class FusedPlan:
    """Per-forward, group-level inputs shared by every layer of one index group."""

    num_decode_tokens: int
    num_prefill_tokens: int
    num_decodes: int
    block_size: int
    shared_rows: slice
    # How many of the decode requests are real; graph padding appends the rest.
    num_valid_rows: torch.Tensor
    # The cache_slots_pool row of every request (the scratch row for the ones
    # without residency).
    pool_entries: torch.Tensor
    is_first_fill: torch.Tensor
    query_ends: torch.Tensor
    seq_lens: torch.Tensor
    source_table: torch.Tensor
    resident_table: torch.Tensor
    hot_table: torch.Tensor
    copy_is_first_fill: torch.Tensor | None = None
    reuse_topk: bool = False
    pipeline: AicpuPlanStream | None = None
    eviction: EvictionStream | None = None


class _MTPReuse:
    """One draft layer's companion to Core's compacted logical TopK buffer.

    Core compacts sources after draft step 0. Select the same rows from LIM's
    destination slots before the next forward, using the device indices that
    account for rejected tokens. Keep all buffers stable across graph replays.
    """

    def __init__(self, last_token_indices: torch.Tensor, max_reqs: int):
        self.last_token_indices = last_token_indices
        device = last_token_indices.device
        self.slots = torch.full((max_reqs, 1, LIM_TOPK), -1, device=device, dtype=torch.int32)
        self.inactive = torch.ones(max_reqs, device=device, dtype=torch.bool)
        self.pending = torch.zeros(max_reqs, device=device, dtype=torch.int32)
        self.no_misses = torch.zeros_like(self.pending)
        self.bulk = torch.ones_like(self.pending)
        self.columns = torch.arange(LIM_TOPK, device=device, dtype=torch.int32)


def _same_view(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    # Core binds separate views of the same residency slice for each layer.
    # Comparing descriptors avoids a device reduction or a host synchronization.
    if a is None or b is None:
        return False
    return a is b or (
        a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
    )


def compatible_group_inputs(
    cache: HiSparseCacheHandle,
    leader: HiSparseCacheHandle,
    metadata: AscendSFAMetadata,
    leader_metadata: AscendSFAMetadata,
) -> bool:
    """Compare input views without reading stale per-forward state during lookahead."""
    runtime, first = cache.runtime, leader.runtime
    # Separate builders derive the same token mapping from the query boundaries
    # and padded extent. Their request-id buffers do not have to alias.
    return (
        not cache.draft_layer
        and metadata.num_decode_tokens == leader_metadata.num_decode_tokens
        and metadata.num_decodes == metadata.num_reqs == leader_metadata.num_decodes
        and metadata.block_size == leader_metadata.block_size
        and metadata.req_id_per_token is not None
        and leader_metadata.req_id_per_token is not None
        and metadata.req_id_per_token.shape == leader_metadata.req_id_per_token.shape
        and _same_view(metadata.query_start_loc, leader_metadata.query_start_loc)
        and _same_view(metadata.seq_lens, leader_metadata.seq_lens)
        and _same_view(host_block_table(cache), host_block_table(leader))
        and _same_view(cache.block_table, leader.block_table)
        and _same_view(runtime.hot_block_table, first.hot_block_table)
        and _same_view(runtime.request_state_indices, first.request_state_indices)
        and runtime.hot.block_size == first.hot.block_size
        and runtime.hot.attention_block_stride == first.hot.attention_block_stride
        and runtime.hot.attention_cache.stride() == first.hot.attention_cache.stride()
    )


class AscendHiSparseFusedOps:
    """Owns every fused-operator buffer and call for one HiSparse index group."""

    def __init__(
        self,
        *,
        device: torch.device,
        max_num_reqs: int,
        max_rows: int,
    ) -> None:
        self.device = device
        self.max_num_reqs = max_num_reqs
        self.max_rows = max_rows
        # Core's residency uses the block pool's null block id (0 unless a backend
        # relocates it); both kernels receive the same value as their null marker
        # (resident_hot_block_null_value for LIM, resident_block_null_value for
        # Copy-SFA). This must stay equal to the id Core writes into the resident
        # and hot tables (the block pool's null block): a real page must never
        # compare equal to it and every offloaded page or empty hot entry must.
        self.resident_null_block = 0
        self._native = None
        self._noncontig_logged = False
        # One-shot dump of every LIM argument's shape/dtype on the first real
        # call: the capture-time first invocation allocates ~1.31 GiB inside
        # the operator and this lets us diff our inputs against the upstream
        # call site's shapes for the kernel author.
        self._first_call_logged = False
        self._block_tables: torch.Tensor | None = None
        self._page_ids: torch.Tensor | None = None
        # cache_slots_pool: one row per state row plus a scratch row for the
        # requests without residency. Allocated by reserve_pool (before memory
        # profiling) or by the first LIM call; bound to its width by LIM.
        self.cache_slots: torch.Tensor | None = None
        self._pool_bound = False
        self.num_heads: int | None = None
        self.kv_lora_rank: int | None = None
        self.qk_rope_head_dim: int | None = None
        self.copy_out: torch.Tensor | None = None

        rows, reqs = max_rows, max_num_reqs
        # LIM outputs (per speculative step row) and per-request union miss lists.
        self.topk_src = torch.full((rows, 1, LIM_TOPK), -1, dtype=torch.int32, device=device)
        self.topk_dst = torch.full_like(self.topk_src, -1)
        self.topk_miss_counts = torch.zeros(rows, dtype=torch.int32, device=device)
        self.miss_src = torch.full((reqs, 1, LIM_UNION_ROWS), -1, dtype=torch.int32, device=device)
        self.miss_dst = torch.full_like(self.miss_src, -1)
        self.miss_counts = torch.zeros(reqs, dtype=torch.int32, device=device)
        # Aligned per-request metadata.
        self.pool_entries = torch.zeros(reqs, dtype=torch.int32, device=device)
        self.is_first_fill = torch.zeros(reqs, dtype=torch.int32, device=device)
        self.copy_is_first_fill = torch.zeros_like(self.is_first_fill)
        self.num_valid_rows = torch.zeros(1, dtype=torch.int32, device=device)
        # State rows whose request already ran a LIM call that advanced the
        # kernel's history. -1 means "never seen", i.e. the row's first LIM call
        # fills from scratch. The extra scratch slot absorbs the rows that do not
        # publish (padding, unbound) so the scatter stays unique.
        self._last_offload_pages = torch.full((reqs + 1,), -1, dtype=torch.int32, device=device)
        # The hot pages of the last LIM call per state row. Core changes those
        # ids only when it allocates or frees the region, so the kernel's own
        # bookkeeping (pool writes, misses, evictions) never trips it. A row is
        # incremental (is_first_fill=0) only if its region is unchanged column
        # by column and its sequence did not rewind. Both carry the same extra
        # scratch slot as _last_offload_pages; the pages are allocated at the first
        # plan, once the hot table width is known.
        self._last_hot_pages: torch.Tensor | None = None
        self._last_seq = torch.zeros(reqs + 1, dtype=torch.int32, device=device)
        self.query_ends = torch.ones(reqs, dtype=torch.int32, device=device)
        self.seq_lens = torch.ones(reqs, dtype=torch.int32, device=device)
        self._request_rows = torch.arange(reqs, dtype=torch.int32, device=device)
        # The host pool views Copy-SFA has opened, keyed by the registration,
        # the device address and the pool size: each layer reaches the pool
        # through its own runtime's registration, and the kernels bind a stable
        # tensor per address across graph capture and replay. A new binding
        # starts with different keys and retires the old entries (on_rebind).
        self._host_views: dict[tuple[Any, int, int], torch.Tensor] = {}
        # The plan of the forward in progress: built by the group leader,
        # reused by its followers (see plan_for_forward).
        self._plan_context: Any = None
        self._group_plan: FusedPlan | None = None
        self.mtp: _MTPReuse | None = None
        self.require_qlih_fe = False
        self.qlih_fe: QlihFeGroup | None = None

    # --------------------------------------------------------------- tables
    def configure_payload(
        self,
        *,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Bind the model's payload geometry once, from the attention implementation.

        ``dtype`` (the activation dtype) allocates the payload buffer on the first
        call, before profiling and graph capture, instead of on the first
        Copy-SFA call. It is never re-typified here: this runs on every layer's
        lookup, and a model whose activations differ re-typifies the buffer
        once, on its first eager Copy-SFA call before graph capture.
        """
        if self.num_heads is not None and self.num_heads != num_heads:
            raise RuntimeError("HiSparse fused ops head count changed after configuration")
        self.num_heads, self.kv_lora_rank, self.qk_rope_head_dim = (
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim,
        )
        if dtype is not None and self.copy_out is None:
            self._ensure_payload(dtype)

    def _ensure_payload(self, dtype: torch.dtype) -> torch.Tensor:
        """The Copy-SFA output in ``dtype``, allocated on first use.

        ``configure_payload`` primes it with the model activation dtype.
        A different eager query dtype can replace it before graph capture.
        """
        if self.copy_out is not None and self.copy_out.dtype == dtype:
            return self.copy_out
        assert self.num_heads is not None and self.kv_lora_rank is not None
        self.copy_out = torch.empty(
            (self.max_rows, self.num_heads, self.kv_lora_rank),
            dtype=dtype,
            device=self.device,
        )
        return self.copy_out

    def _page_ids_for(self, pages: int) -> torch.Tensor:
        """``[0, pages)``: the page counter the plan compares sequence lengths against."""
        if self._page_ids is None or self._page_ids.numel() < pages:
            self._page_ids = torch.arange(pages, dtype=torch.int32, device=self.device)
        return self._page_ids

    def _last_hot_pages_for(self, hot_pages: int) -> torch.Tensor:
        """The hot pages each state row showed at its last LIM call."""
        if self._last_hot_pages is None:
            self._last_hot_pages = torch.full(
                (self.max_num_reqs + 1, hot_pages),
                self.resident_null_block,
                dtype=torch.int32,
                device=self.device,
            )
        elif self._last_hot_pages.shape[1] != hot_pages:
            raise RuntimeError("HiSparse fused ops hot table width changed after the first plan")
        return self._last_hot_pages

    def bind_block_tables(self, pages: int, source_pages: int, hot_pages: int) -> None:
        """Fix the table geometry before graph capture.

        ``pages`` and ``source_pages`` are the resident and source tables' widths
        (blocks per request); ``hot_pages`` is the hot region's width.
        """
        self._page_ids_for(pages)
        self._last_hot_pages_for(hot_pages)
        self._block_table_buffer(pages, source_pages, hot_pages)

    def reserve_pool(self, index_blocks: int) -> None:
        """Allocate cache_slots_pool before memory profiling.

        ``index_blocks`` is the index table width the model config implies. The
        first LIM call may still replace the pool with the width its index
        table actually has. From then on the width is fixed: a captured graph
        holds the pool's address.
        """
        self._pool(index_blocks)
        self._pool_bound = False

    def _pool(self, index_blocks: int) -> torch.Tensor:
        """The persistent cache_slots_pool: one entry per source token the index table spans."""
        width = index_blocks * LIM_CACHE_BLOCK_SIZE
        if self.cache_slots is None or (self.cache_slots.shape[1] != width and not self._pool_bound):
            if self.cache_slots is not None:
                logger.warning_once(
                    "[hisparse] reserved cache_slots_pool for %d index blocks, got %d; reallocating",
                    self.cache_slots.shape[1] // LIM_CACHE_BLOCK_SIZE,
                    index_blocks,
                    scope="local",
                )
            shape = (self.max_num_reqs + 1, width)
            if self.qlih_fe is not None and torch.npu.is_current_stream_capturing():
                # A captured fill would erase committed maps on every replay.
                # QLIH ignores the old mapping on first fill and FE initializes
                # the entire row before the next selection can read it.
                self.cache_slots = torch.empty(shape, dtype=torch.int32, device=self.device)
            else:
                self.cache_slots = torch.full(shape, CACHE_SLOT_NULL, dtype=torch.int32, device=self.device)
        elif self.cache_slots.shape[1] != width:
            raise RuntimeError("HiSparse fused ops index block table width changed after the first LIM call")
        self._pool_bound = True
        return self.cache_slots

    def _block_table_buffer(self, pages: int, source_pages: int, hot_pages: int) -> torch.Tensor:
        """The persistent ``[3, reqs, width]`` copies of the Core block tables.

        The source, resident and hot tables share one width, the v2 interface's
        ``KV_MAX_BLOCKS``: the kernels may stride every table's rows with it.
        """
        width = max(pages, source_pages, hot_pages)
        if self._block_tables is None:
            # First (warm-up) forward: fixed geometry from then on.
            self._block_tables = torch.zeros((3, self.max_num_reqs, width), dtype=torch.int32, device=self.device)
        elif self._block_tables.shape[2] != width:
            raise RuntimeError("HiSparse fused ops block table width changed after binding")
        return self._block_tables

    # ------------------------------------------------------------------ plan
    def bind_mtp(self, last_token_indices: torch.Tensor) -> None:
        """Bind the speculator's stable row mapping for a single shared MTP layer."""
        if last_token_indices.ndim != 1 or last_token_indices.device != self.topk_src.device:
            raise ValueError("HiSparse MTP requires a device vector of last-token indices")
        self.mtp = _MTPReuse(last_token_indices, self.max_num_reqs)

    def invalidate_request_rows(self, rows: torch.Tensor) -> None:
        """Fence recycled pool rows before the first forward of a new admission."""
        self._last_offload_pages.index_fill_(0, rows, -1)

    @staticmethod
    def _page_stride(cache: HiSparseCacheHandle, layer_name: str) -> int:
        hot_view = cache.runtime.hot
        view = hot_view.attention_cache
        block_stride = hot_view.attention_block_stride * view.stride(1)
        view_stride = view.stride(0)
        page_stride, remainder = divmod(block_stride, view_stride) if view_stride > 0 else (0, 0)
        if hot_view.block_size != LIM_CACHE_BLOCK_SIZE or page_stride < 1 or remainder:
            raise RuntimeError(
                f"Incompatible HiSparse fused KV layout for layer={layer_name}: block_size={hot_view.block_size}, "
                f"physical_stride_rows={hot_view.attention_block_stride}, view_stride={view.stride()}"
            )
        return page_stride

    def _stage_tables(
        self,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        requests: slice,
        state_rows: torch.Tensor,
        layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather one request range into the persistent Copy-SFA tables."""
        runtime = leader.runtime
        host_table = host_block_table(cache)
        assert cache.block_table is not None and host_table is not None
        assert runtime.hot_block_table is not None
        # Core exposes either a dense alias spanning padding or the original
        # strided pages. Copy-SFA already uses the view's stride(0) in bytes.
        # Convert block IDs to view pages exactly once. For a 576-row physical
        # stride and a 128-row strided view the IDs stay unchanged.
        page_stride = self._page_stride(cache, layer_name)
        tables = self._block_table_buffer(
            cache.block_table.shape[1], host_table.shape[1], runtime.hot_block_table.shape[1]
        )
        source = tables[_SOURCE_TABLE, requests]
        resident = tables[_RESIDENT_TABLE, requests]
        hot = tables[_HOT_TABLE, requests]
        # Each Core table keeps its own width: copy it into the leading columns
        # and leave the padding null. The hot table uses the same null marker as
        # the resident table.
        source.fill_(self.resident_null_block)
        resident.fill_(self.resident_null_block)
        hot.fill_(self.resident_null_block)
        source_pages = host_table.shape[1]
        resident_pages = cache.block_table.shape[1]
        hot_pages = runtime.hot_block_table.shape[1]
        source[:, :source_pages].copy_(host_table[requests])
        resident[:, :resident_pages].copy_(cache.block_table.index_select(0, state_rows))
        hot[:, :hot_pages].copy_(runtime.hot_block_table[requests])
        if page_stride > 1:
            # Only the dense alias needs scaled IDs. The null marker (0) stays zero.
            resident[:, :resident_pages].mul_(page_stride)
            hot[:, :hot_pages].mul_(page_stride)
        return source, resident, hot

    def prepare_mtp_reuse(
        self,
        cache: HiSparseCacheHandle,
        metadata: AscendSFAMetadata,
        logical: torch.Tensor,
        plan: FusedPlan | None,
    ) -> None:
        """Save step-0 slots and prepare a one-shot refill for prefill rows.

        The decode prefix has already run LIM. The prefill suffix ran ordinary
        TopK, so its selected host-only rows have no slot yet. Assign them
        consecutive temporary slots. Step 0 invalidates LIM history for every
        prefill request, so its next selection will rebuild the hot region.
        """
        mtp = self.mtp
        if mtp is None:
            raise RuntimeError("HiSparse MTP draft step 0 requires shared TopK indices")
        count, decodes = metadata.num_reqs, metadata.num_decodes
        if count > self.max_num_reqs or count > mtp.last_token_indices.numel():
            raise RuntimeError(f"HiSparse MTP batch exceeds the draft row capacity ({count=})")
        runtime = cache.runtime
        if runtime.request_state_indices is None or metadata.query_start_loc is None:
            raise RuntimeError("HiSparse MTP requires request state indices and query boundaries")
        # Draft capture buckets can have different padding from step 0.
        mtp.inactive.fill_(True)
        padding = metadata.query_start_loc[:count] >= metadata.query_start_loc[-1:]
        mtp.inactive[:count].copy_((runtime.request_state_indices[:count] < 0) | padding)
        mtp.pending.zero_()
        if decodes:
            if plan is None or plan.reuse_topk:
                raise RuntimeError("HiSparse MTP step 0 has no LIM selection for the decode prefix")
            # Padding may point beyond the selected prefix. Its rows are never
            # consumed, but the gather also has to be safe during capture.
            rows = mtp.last_token_indices[:decodes].clamp(0, plan.num_decode_tokens - 1).long()
            mtp.slots[:decodes].copy_(self.topk_dst[plan.shared_rows].index_select(0, rows))
        if not metadata.num_prefills:
            return

        if cache.block_table is None or host_block_table(cache) is None or runtime.hot_block_table is None:
            raise RuntimeError("HiSparse MTP prefill requires bound residency and hot tables")
        if metadata.block_size != LIM_CACHE_BLOCK_SIZE:
            raise RuntimeError(f"HiSparse MTP requires block_size={LIM_CACHE_BLOCK_SIZE}")
        if runtime.hot_block_table.shape[1] * metadata.block_size < LIM_TOPK:
            raise RuntimeError("HiSparse MTP prefill requires a hot region large enough for one TopK")
        prefill = slice(decodes, count)
        rows = mtp.last_token_indices[prefill].clamp(0, logical.shape[0] - 1).long()
        src = logical.index_select(0, rows).to(torch.int32)
        states = runtime.request_state_indices[prefill].clamp_min(0)
        source, resident, hot = self._stage_tables(cache, cache, prefill, states, "MTP prefill")
        inactive = mtp.inactive[prefill, None]
        source.masked_fill_(inactive, self.resident_null_block)
        resident.masked_fill_(inactive, self.resident_null_block)
        pages = (src.clamp_min(0) // metadata.block_size).long()
        valid = ~inactive & (src >= 0) & (src < metadata.seq_lens[prefill, None])
        missing = valid & (resident.gather(1, pages.clamp_max(resident.shape[1] - 1)) == self.resident_null_block)
        hot.masked_fill_(~missing.any(dim=1, keepdim=True), self.resident_null_block)
        ranks = missing.cumsum(dim=1, dtype=torch.int32) - 1
        mtp.slots[prefill, 0].copy_(ranks.masked_fill(~missing, -1))
        mtp.pending[prefill].copy_(ranks[:, -1] + 1)
        # Keep the copy list dense without a variable-length nonzero or a
        # device-to-host sync. Non-misses write distinct unused suffix slots.
        indices = torch.where(missing, ranks, LIM_TOPK + mtp.columns)
        self.miss_src[prefill, 0].scatter_(1, indices.long(), src)
        self.miss_dst[prefill, 0, :LIM_TOPK].copy_(mtp.columns)

    def plan_for_batch(
        self,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        attn_metadata: AscendSFAMetadata | None,
        *,
        layer_name: str = "<unknown>",
        reuse_topk: bool = False,
        pipeline: AicpuPlanStream | None = None,
    ) -> FusedPlan | None:
        """Plan the decode prefix or fail before mixing two incompatible hot caches."""
        runtime = leader.runtime
        if attn_metadata is None:
            return None
        host_table = host_block_table(cache)
        tokens = int(attn_metadata.num_actual_tokens)
        num_decode = int(attn_metadata.num_decode_tokens)
        num_prefill = tokens - num_decode
        num_reqs = attn_metadata.num_reqs
        num_decodes = attn_metadata.num_decodes
        num_prefills = attn_metadata.num_prefills
        if reuse_topk and (
            not cache.draft_layer or self.mtp is None or num_prefills or num_prefill or num_decode > num_decodes
        ):
            raise RuntimeError(
                f"HiSparse MTP TopK reuse requires a bound single-query draft decode (layer={layer_name})"
            )
        if num_decode == 0:
            if cache.runtime.is_group_leader:
                # A prefill-only step can recycle a row without a decode plan.
                self._last_offload_pages.fill_(-1)
            return None
        if cache.dummy_batch and pipeline is None:
            raise RuntimeError(f"HiSparse fused decode received a dummy cache for layer={layer_name}")
        if (cache.draft_layer or leader.draft_layer) and self.mtp is None:
            raise RuntimeError(
                f"HiSparse MTP draft layer has no shared TopK binding (layer={layer_name}). "
                "Resolver fallback is disabled."
            )
        # Prefer the longest decode span measured on the scheduler's CPU boundaries.
        longest = getattr(attn_metadata, "max_decode_query_len", 0) or -(-num_decode // max(num_decodes, 1))
        if (
            num_decode < 0
            or num_decodes <= 0
            or num_decodes > self.max_num_reqs
            or num_prefill < 0
            or num_decode > self.max_rows
            or longest > (4 if self.qlih_fe is not None else LIM_MAX_QUERY_ROWS)
            or num_reqs != num_decodes + num_prefills
            or attn_metadata.block_size != LIM_CACHE_BLOCK_SIZE
            or attn_metadata.req_id_per_token is None
            or attn_metadata.query_start_loc is None
            or cache.block_table is None
            or host_table is None
            or runtime.hot_block_table is None
            or runtime.request_state_indices is None
            # PCP shards the prefill query rows across ranks; the ordinary
            # decode/prefill split above does not describe that layout.
            or getattr(attn_metadata, "uses_pcp_sharded_layout", False)
            or getattr(attn_metadata, "pcp_has_global_prefill", False)
        ):
            raise RuntimeError(
                f"Unsupported HiSparse fused decode for {layer_name}: {num_decode=}, {num_decodes=}, "
                f"{longest=}, block_size={attn_metadata.block_size}. Check bound tables and PCP layout."
            )
        # Every layer of the group shares one LIM result, so all of them must
        # land on the same rows: read this layer's runtime swap step without
        # consuming it (the resolver consumes it in swap_in), and the followers
        # read exactly what the leader's LIM wrote.
        layer_runtime = cache.runtime
        step = layer_runtime._swap_step if pipeline is None else 0
        shared_rows = slice(step * num_decode, (step + 1) * num_decode)
        if shared_rows.stop > layer_runtime.max_swap_rows:
            raise RuntimeError(f"HiSparse fused decode exceeds swap rows for {layer_name}: {shared_rows=}")
        # No request is scheduled or moved between draft iterations. The
        # step-0 graph already staged all three tables, including prefill.
        if reuse_topk:
            tables = self._block_tables
            if tables is None or self.mtp is None:
                raise RuntimeError(f"HiSparse MTP requires step-0 tables and slots (layer={layer_name})")
            return FusedPlan(
                num_decode_tokens=num_decode,
                num_prefill_tokens=0,
                num_decodes=num_decodes,
                block_size=attn_metadata.block_size,
                shared_rows=shared_rows,
                num_valid_rows=self.num_valid_rows,
                pool_entries=self.pool_entries[:num_decodes],
                is_first_fill=self.mtp.no_misses[:num_decodes],
                copy_is_first_fill=self.mtp.bulk[:num_decodes],
                query_ends=attn_metadata.query_start_loc[1 : num_decodes + 1].to(torch.int32),
                seq_lens=attn_metadata.seq_lens[:num_decodes].to(torch.int32),
                source_table=tables[_SOURCE_TABLE, :num_decodes],
                resident_table=tables[_RESIDENT_TABLE, :num_decodes],
                hot_table=tables[_HOT_TABLE, :num_decodes],
                reuse_topk=True,
            )
        block = attn_metadata.block_size
        if pipeline is None:
            source, resident, hot = self._prepare_torch(cache, leader, attn_metadata, layer_name)
        else:
            tables = self._block_tables
            if tables is None or cache is not leader or num_prefill or num_prefills:
                raise RuntimeError(f"HiSparse AICPU requires a bound decode leader (layer={layer_name})")
            self._load_native().hisparse_prepare_plan(
                attn_metadata.query_start_loc[: num_decodes + 1],
                attn_metadata.req_id_per_token,
                attn_metadata.seq_lens[:num_decodes],
                runtime.request_state_indices,
                host_table,
                cache.block_table,
                runtime.hot_block_table,
                self._last_hot_pages_for(runtime.hot_block_table.shape[1]),
                self._last_offload_pages,
                self._last_seq,
                tables,
                self.num_valid_rows,
                self.pool_entries[:num_decodes],
                self.query_ends[:num_decodes],
                self.seq_lens[:num_decodes],
                self.is_first_fill[:num_decodes],
                self.copy_is_first_fill[:num_decodes],
                self._page_stride(cache, layer_name),
            )
            source = tables[_SOURCE_TABLE, :num_decodes]
            resident = tables[_RESIDENT_TABLE, :num_decodes]
            hot = tables[_HOT_TABLE, :num_decodes]
        return FusedPlan(
            num_decode_tokens=num_decode,
            num_prefill_tokens=num_prefill,
            num_decodes=num_decodes,
            block_size=block,
            shared_rows=shared_rows,
            num_valid_rows=self.num_valid_rows,
            pool_entries=self.pool_entries[:num_decodes],
            is_first_fill=self.is_first_fill[:num_decodes],
            copy_is_first_fill=self.copy_is_first_fill[:num_decodes],
            query_ends=self.query_ends[:num_decodes],
            seq_lens=self.seq_lens[:num_decodes],
            source_table=source,
            resident_table=resident,
            hot_table=hot,
            pipeline=pipeline,
        )

    def _prepare_torch(
        self,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        attn_metadata: AscendSFAMetadata,
        layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the same plan on the current stream for mixed batches and the Torch backend."""
        runtime = leader.runtime
        num_decodes = attn_metadata.num_decodes
        block = attn_metadata.block_size
        request_state_indices = runtime.request_state_indices
        # LIM/Copy-SFA take per-decode-request rows; decode requests are the
        # first num_decodes requests. With MTP a request owns several query rows,
        # so gather its first token row for every per-request input.
        req_starts = attn_metadata.query_start_loc[:num_decodes]
        # req_id_per_token spans the padded input extent (padding maps to the
        # last request); index that extent, because a padded request starts at
        # the last valid token, which is past the sliced rows.
        last_row = attn_metadata.req_id_per_token.shape[0] - 1
        req_ids_req = attn_metadata.req_id_per_token.index_select(0, req_starts.to(torch.long).clamp_max(last_row))
        # Padding tokens map to the last request (metadata builder); the clamp
        # keeps unbound ids in range.
        raw_state_rows = request_state_indices.index_select(0, req_ids_req.clamp_min(0).to(torch.long))
        # The bound rows are the requests of this forward. Graph padding
        # appends rows after them and the connector leaves their
        # request_state_indices at -1; under FULL graphs those rows also carry
        # a query length each (model_runner._pad_query_start_loc_for_fia), so
        # the query boundaries cannot tell them apart. Unbound rows own no
        # residency: null every table entry so the kernels find neither
        # resident pages nor a hot budget for them, and send their pool entries
        # to the scratch row instead of state row 0.
        # A capture forward records kernel bindings only: request_state_indices
        # is allocated all -1 and the connector first writes it on a real
        # scheduled step, so the capture batch is naturally unbound (null
        # tables, zero valid rows, history scatters on the scratch slot) and
        # every replay re-derives the real rows from this live buffer, as the
        # resolver's own graph input does. The masking must stay input-derived:
        # an op baked at capture time (e.g. zeros_like here) replays forever
        # and would null every real decode.
        # A repeated end can alias the last real token when a graph has no
        # extra token storage. Such a row never owns a second copy of its state.
        active_valid = (raw_state_rows >= 0) & (
            req_starts < attn_metadata.query_start_loc[num_decodes : num_decodes + 1]
        )
        state_rows = raw_state_rows.clamp_min(0)
        state_rows_i64 = state_rows.to(torch.long)
        source, resident, hot = self._stage_tables(cache, leader, slice(0, num_decodes), state_rows, layer_name)
        resident_pages = cache.block_table.shape[1]
        hot_pages = runtime.hot_block_table.shape[1]
        seq_lens = attn_metadata.seq_lens[:num_decodes].to(torch.int32)
        # Core unpins a page only once the request holds a hot region
        # (HiSparseCoordinator._unpin_page), so an offloaded page within the
        # sequence means the request has one. A request without a region never
        # has its hot table row rewritten by the gather (it writes
        # [0, num_blocks)), so the row is masked to the null marker everywhere.
        pages = (seq_lens + block - 1) // block
        valid_page = self._page_ids_for(resident_pages)[None, :resident_pages] < pages[:, None]
        offloaded_pages = ((resident[:, :resident_pages] == self.resident_null_block) & valid_page).sum(dim=1)
        has_hot = active_valid & (offloaded_pages > 0)
        # Below capacity, LIM appends newly offloaded pages to the existing
        # dense prefix. Keep the full region visible so it can distinguish
        # this state from a cache that needs ranked eviction.
        capacity = min(hot_pages, _LIM_MAX_HOT_PAGES)
        hot.masked_fill_(~has_hot[:, None], self.resident_null_block)
        if capacity < hot_pages:
            hot[:, capacity:hot_pages].fill_(self.resident_null_block)
        no_residency = ~active_valid[:, None]
        resident.masked_fill_(no_residency, self.resident_null_block)
        source.masked_fill_(no_residency, self.resident_null_block)
        self.pool_entries[:num_decodes].copy_(torch.where(active_valid, state_rows, self.max_num_reqs).to(torch.int32))
        # The kernels take the active requests as the prefix [0, num_valid_rows).
        self.num_valid_rows.copy_(active_valid.sum(dim=0, dtype=torch.int32).reshape(1))
        self.seq_lens[:num_decodes].copy_(seq_lens)
        # Copy-SFA reads the active range from the cumulative query ends alone.
        # Rows past the prefix repeat the last bound end, i.e. own no query
        # row, instead of the padded lengths the model runner writes for FULL
        # graphs.
        ends = attn_metadata.query_start_loc[1 : num_decodes + 1].to(torch.int32)
        last_end = ends.gather(0, (self.num_valid_rows - 1).clamp_min(0).to(torch.long))
        padded_ends = torch.where(self._request_rows[:num_decodes] < self.num_valid_rows, ends, last_end)
        self.query_ends[:num_decodes].copy_(padded_ends * (self.num_valid_rows > 0))
        # Compare the ordered pages, not just the first page or their sum.
        # New and resumed request owners are invalidated separately by V2.
        last_pages = self._last_hot_pages_for(hot_pages).index_select(0, state_rows_i64)
        region_kept = (last_pages == hot[:, :hot_pages]).all(dim=1)
        last_seq = self._last_seq.index_select(0, state_rows_i64)
        previous = self._last_offload_pages.index_select(0, state_rows_i64)
        # Restart on shrinkage or the transition to ranked eviction.
        extend = (previous <= offloaded_pages) & ((previous >= capacity) | (offloaded_pages < capacity))
        ready = active_valid & (previous >= 0) & region_kept & (last_seq <= seq_lens) & extend
        self.is_first_fill[:num_decodes].copy_((active_valid & ~ready).to(torch.int32))
        # Dense appends can touch rows outside this query's TopK. Complete
        # their transfer before attention without restarting LIM's history.
        partial = has_hot & (offloaded_pages < capacity)
        self.copy_is_first_fill[:num_decodes].copy_((active_valid & ~ready) | partial)
        # Publish the rows whose LIM call advances the kernel's history: mark
        # them seen and keep their pages. The other rows go to the scratch slot
        # so state rows are written exactly once.
        scratch = torch.full_like(state_rows_i64, self.max_num_reqs)
        index = torch.where(active_valid, state_rows_i64, scratch)
        self._last_offload_pages.fill_(-1)
        self._last_offload_pages.scatter_(0, index, offloaded_pages.to(torch.int32))
        self._last_hot_pages_for(hot_pages).scatter_(0, index[:, None].expand(-1, hot_pages), hot[:, :hot_pages])
        self._last_seq.scatter_(0, index, seq_lens)
        return source, resident, hot

    def plan_for_forward(
        self,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        attn_metadata: AscendSFAMetadata | None,
        *,
        layer_name: str = "<unknown>",
        reuse_topk: bool = False,
    ) -> FusedPlan | None:
        """Share the leader's plan only within the current forward context."""
        if attn_metadata is None:
            return None
        context = get_forward_context()
        if context is not self._plan_context:
            self._plan_context = context
            self._group_plan = None
        if cache.runtime.is_group_leader:
            self._group_plan = self.plan_for_batch(
                cache, leader, attn_metadata, layer_name=layer_name, reuse_topk=reuse_topk
            )
        if attn_metadata.num_decode_tokens and self._group_plan is None:
            raise RuntimeError(f"HiSparse fused decode is missing its leader plan for {layer_name}")
        return self._group_plan

    def on_rebind(self) -> None:
        """Start the kernel history over for a new binding of the leader's cache.

        The buffers were allocated before memory profiling and outlive a cache
        rebind, but the new HBM allocation starts empty. With the same page
        ids and a sequence that did not rewind, a carried-over history would
        pass the plan's readiness checks and report a steady state over that
        empty cache. The host pool views go with it: an eager forward of the
        new binding must not be served a view that still belongs to the old
        pool's registration and geometry.
        """
        self._last_offload_pages.fill_(-1)
        if self._last_hot_pages is not None:
            self._last_hot_pages.fill_(self.resident_null_block)
        self._host_views.clear()

    # ------------------------------------------------------------------- LIM
    def lim_select(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run LIM on decode rows and ordinary TopK on prefill rows."""
        decode = self._lim_decode(plan, cache, query, weights, indexer, indexer_metadata, query_scale)
        if plan.num_prefill_tokens == 0:
            return decode
        prefill = self._prefill_topk(plan, query, weights, indexer, indexer_metadata, query_scale)
        return torch.cat((decode, prefill), dim=0)

    def _prefill_topk(
        self,
        plan: FusedPlan,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Ordinary Lightning-Indexer TopK for the prefill suffix of a mixed batch."""
        start = plan.num_decode_tokens
        end = start + plan.num_prefill_tokens
        n_head, head_dim = indexer.n_head, indexer.head_dim
        q = query.view(-1, n_head, head_dim)[start:end]
        q_scale = None if query_scale is None else query_scale.view(-1, n_head)[start:end]
        prefill_meta = SimpleNamespace(block_table=indexer_metadata.block_table[plan.num_decodes :])
        # actual_seq_lengths_query holds the cumulative query ends of the whole
        # batch (query_start_loc[1:]); rebase the prefill suffix onto its own
        # token origin, as _try_c8_resident_prefill does for its attention call.
        prefill_query_ends = indexer_metadata.actual_seq_lengths_query[plan.num_decodes :] - start
        logical = DeviceOperator.indexer_select_post_process(
            q,
            q_scale,
            q.shape if query_scale is not None else None,
            weights[start:end],
            indexer.k_cache.kv_cache,
            INDEXER_K_CACHE_SLOT,
            INDEXER_SCALE_CACHE_SLOT,
            prefill_meta,
            prefill_query_ends,
            indexer_metadata.actual_seq_lengths_key[plan.num_decodes :],
            indexer.enable_sparse_li_c8,
            getattr(indexer, "enable_sparse_li_c4", False),
            getattr(indexer, "use_torch_npu_lightning_indexer", False),
            topk=indexer.topk_tokens,
        )
        if isinstance(logical, tuple):
            logical = logical[0]
        if logical.ndim == 2:
            logical = logical.unsqueeze(1)
        return logical.to(torch.int32)

    def _lim_decode(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run the fused LIM on the decode prefix."""
        if not indexer.enable_sparse_li_c8:
            raise ValueError("Ascend HiSparse fused LIM requires the C8 Lightning Indexer")
        if query_scale is None:
            raise ValueError("Ascend HiSparse fused LIM requires the indexer's query dequant scale")
        n_head = indexer.n_head
        if n_head not in _LIM_QUERY_HEADS:
            raise ValueError(f"Ascend HiSparse fused LIM requires 32 or 64 index heads, got {n_head}")
        native = self._load_native()
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        requests = slice(None, plan.num_decodes)
        index_cache = indexer.k_cache.kv_cache[INDEXER_K_CACHE_SLOT].view(-1, LIM_CACHE_BLOCK_SIZE, 1, 128)
        # The kernel takes BF16 weights and, per index-key dtype, one scale
        # dtype: FP16 scales for the INT8 C8 indexer (A3), FP32 for the FP8
        # E4M3FN one (A5). The query shares the key dtype.
        scale_dtype = _LIM_SCALE_DTYPES.get(index_cache.dtype)
        if scale_dtype is None:
            raise ValueError(
                f"Ascend HiSparse fused LIM requires INT8 or FP8 E4M3FN index keys, got {index_cache.dtype}"
            )
        if query.dtype != index_cache.dtype:
            raise ValueError(
                f"Ascend HiSparse fused LIM requires a {index_cache.dtype} query for {index_cache.dtype} "
                f"index keys, got {query.dtype}"
            )
        key_scale = indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT]
        if key_scale.dim() == 4:
            key_scale = key_scale.squeeze(2)
        if tuple(key_scale.shape) != tuple(index_cache.shape[:3]):
            raise ValueError(
                f"Ascend HiSparse fused LIM requires index key scales of shape {tuple(index_cache.shape[:3])}, "
                f"got {tuple(key_scale.shape)}"
            )
        if key_scale.dtype != scale_dtype:
            raise ValueError(
                f"Ascend HiSparse fused LIM requires {scale_dtype} index key scales for "
                f"{index_cache.dtype} index keys, got {key_scale.dtype}"
            )
        # The scale view is dense inside a page and strided between pages; the
        # kernel reads that page stride itself, so it is passed as it is and
        # a contiguous() here would copy the whole pool on every call.
        # The indexer may still hold the query scale in another dtype (deferred cast).
        query_scale = query_scale.view(-1, n_head)[:tokens].to(scale_dtype).contiguous()
        index_table = indexer_metadata.block_table[: plan.num_decodes].contiguous()
        # A5 LIM takes a uint32 row stride, so the BF16 slice after the
        # projected key can be read in place. A3 requires packed weights.
        index_weights = weights[:tokens]
        if not (is_950() and index_weights.stride(1) == 1 and n_head <= index_weights.stride(0) <= 0xFFFFFFFF):
            index_weights = index_weights.contiguous()
        lim_args = dict(
            index_weights=index_weights,
            query_dequant_scale=query_scale,
            query=query.view(-1, n_head, 128)[:tokens].contiguous(),
            index_key_dequant_scale=key_scale,
            index_key_cache=index_cache,
            index_block_table=index_table,
            kv_block_size=plan.block_size,
            resident_hot_block_null_value=self.resident_null_block,
            resident_block_table=plan.resident_table,
            hot_block_table=plan.hot_table,
            actual_seq_lengths_query=plan.query_ends,
            actual_seq_lengths_key=plan.seq_lens,
            num_valid_rows=plan.num_valid_rows,
            is_first_fill=plan.is_first_fill,
            req_pool_entries=plan.pool_entries,
            cache_slots_pool=self._pool(index_table.shape[1]),
            topk_src_ids=self.topk_src[rows],
            topk_dst_slots=self.topk_dst[rows],
            topk_miss_counts=self.topk_miss_counts[rows],
            # LIM writes the union lists as [B, 32768]; Copy-SFA reads the same
            # buffer as [B, 1, 32768].
            miss_src_ids=self.miss_src[requests, 0],
            miss_dst_slots=self.miss_dst[requests, 0],
            miss_counts=self.miss_counts[: plan.num_decodes],
        )
        # One-shot bring-up diagnostics, kept at debug level: the kernel
        # adapter rejects non-contiguous inputs without naming them, and the
        # shape dump lets us diff inputs against the upstream call site. The
        # LIM kernel reads stride(0) on the index cache tensors, so their
        # block-padded strides are expected and not reported.
        # Both inspections walk the argument dictionary, so they only run at
        # debug level and each marks itself complete after its first pass.
        if not self._noncontig_logged and logger.isEnabledFor(logging.DEBUG):
            stride_tolerated = {"index_key_cache", "index_key_dequant_scale", "index_weights"}
            hits = [
                (name, tuple(value.shape), tuple(value.stride()))
                for name, value in lim_args.items()
                if isinstance(value, torch.Tensor) and not value.is_contiguous() and name not in stride_tolerated
            ]
            for name, shape, stride in hits:
                logger.debug(
                    "[hisparse] LIM non-contiguous arg %s shape=%s stride=%s",
                    name,
                    shape,
                    stride,
                )
            self._noncontig_logged = True
        if not self._first_call_logged and logger.isEnabledFor(logging.DEBUG):
            shapes = {
                name: (tuple(value.shape), str(value.dtype).replace("torch.", ""))
                for name, value in lim_args.items()
                if isinstance(value, torch.Tensor)
            }
            logger.debug("[hisparse] LIM first-call arg shapes %s", shapes)
            self._first_call_logged = True
        logger.info_once("[hisparse] fused decode forward executed (LIM live)")
        if plan.pipeline is not None:
            plan.pipeline.wait_for_lim(plan)
        if self.qlih_fe is not None:
            if index_cache.dtype != torch.float8_e4m3fn:
                raise ValueError("HiSparse QLIH requires FP8 indexer keys and queries")
            plan.eviction = self.qlih_fe.worker
            if plan.pipeline is not None:
                plan.pipeline.eviction = plan.eviction
            self.qlih_fe.select(native, lim_args)
        elif self.require_qlih_fe:
            raise RuntimeError("HiSparse QLIH requires a bound eviction stream after cache initialization")
        else:
            native.hisparse_fused_quant_lightning_indexer_manage(**lim_args)
        return self.topk_src[rows]

    # -------------------------------------------------------------- Copy-SFA
    def prepare_host_view(self, cache: HiSparseCacheHandle) -> None:
        """Open this layer's host pool view before graph capture.

        The IPC open is where the ranks of one instance race and a retry with
        backoff cannot run inside a capture, so the forward path calls this
        with the layer's own cache on every fused forward: the eager warmup
        opens that layer's address, and the captured forward is served from
        the per-address cache.
        """
        self._host_view(cache)

    def _host_view(self, cache: HiSparseCacheHandle) -> torch.Tensor:
        """The host pool as the kernel's device-address view.

        Each layer reaches the pool through its own runtime's registration,
        so a view is cached under (registration, address, size) and the kernels
        bind a stable tensor per address across capture and replay. The key
        carries the pool size, because a later pool can land on an address an
        old view still holds with a different geometry; on_rebind retires the
        entries of a finished binding. An eager forward whose registration
        moved opens the new address; a captured forward raises instead,
        because the graph already holds the previous device address and
        replaying it against a stale mapping would read freed memory.
        """
        host = cache.runtime.host_cache
        mapping = cache.runtime.cache_ops.host_mapping
        dram = host.view(torch.int8).view(-1, LIM_CACHE_BLOCK_SIZE, 1, C8_ROW_BYTES)
        address = mapping.address_of(dram)
        key = (mapping, address, dram.numel() * dram.element_size())
        view = self._host_views.get(key)
        if view is not None:
            return view
        if _stream_capturing():
            opened = ", ".join(hex(entry[1]) for entry in self._host_views) or "none"
            raise RuntimeError(
                f"HiSparse Copy-SFA host pool device address {address:#x} was not opened "
                "before graph capture; the graph would replay a stale mapping "
                f"(already opened: {opened})"
            )
        view = self._load_native().hisparse_c8_host_view(dram, address, self.device)
        self._host_views[key] = view
        return view

    def copy_sfa(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        query: torch.Tensor,
        query_rope: torch.Tensor | None,
        scale: float,
        *,
        logical_topk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Copy-SFA for this layer's decode rows; ``[T,N,512]``.

        The kernel refills the hot slots from the host pool itself, by LIM's
        request-level plan, and computes the attention in the same launch.
        """
        payload = self._ensure_payload(query.dtype)
        native = self._load_native()
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        requests = slice(None, plan.num_decodes)
        mtp = self.mtp if plan.reuse_topk else None
        if plan.reuse_topk:
            if mtp is None or logical_topk is None:
                raise RuntimeError("HiSparse MTP reuse requires compacted TopK sources and slots")
            # Core already compacted the logical sources using last_token_indices.
            # Step-0 decode misses are now hits. Only cold prefill rows can
            # require a bulk refill, once on the first subsequent iteration.
            src = logical_topk[:tokens].masked_fill(mtp.inactive[:tokens, None], -1).unsqueeze(1)
            dst = mtp.slots[:tokens]
            query_misses = mtp.no_misses[:tokens]
            copies = mtp.pending[requests]
        else:
            src, dst = self.topk_src[rows], self.topk_dst[rows]
            query_misses = self.topk_miss_counts[rows]
            copies = self.miss_counts[requests]
        if query_rope is None:
            raise ValueError("Ascend HiSparse Copy-SFA requires the RoPE part of the query")
        hot = cache.runtime.hot
        host = cache.runtime.host_cache
        # Both caches hold packed C8 rows. Resident and hot block ids address the
        # same dense page alias of the layer slab (the tables carry scaled ids).
        hbm_bytes = hot.attention_cache.view(torch.int8).unsqueeze(-2)
        if (
            hbm_bytes.shape[-1] != C8_ROW_BYTES
            or host.shape[0] % LIM_CACHE_BLOCK_SIZE
            or host.shape[-1] * host.element_size() != C8_ROW_BYTES
        ):
            raise ValueError("HiSparse Copy-SFA requires packed 656-byte C8 rows in the hot and host caches")
        # The host cache is pinned and registered: the kernel reads it through
        # its device address (the cached view, see _host_view) and writes the
        # misses into the hot slots.
        out = payload[rows][:tokens]
        nope, rope = query[:tokens], query_rope[:tokens]
        # Match the native A5 pipeline contract without reading device
        # scalars. The packed operator also handles A3 and reference layouts.
        split_query = (
            is_950()
            and nope.dtype == rope.dtype == torch.bfloat16
            and nope.shape == (tokens, 64, 512)
            and rope.shape == (tokens, 64, 64)
            and all(x.stride(2) == 1 and x.size(2) <= x.stride(1) <= 0x3FFFFFFF for x in (nope, rope))
            and scale > 0
            and tokens <= 2048
            and plan.num_decodes <= 128
            and max(plan.resident_table.shape[1], plan.hot_table.shape[1]) <= 8192
            and hbm_bytes.size(0) * hbm_bytes.size(1) <= 0x7FFFFFFF
        )
        copy_sfa_args = dict(
            query=nope if split_query else torch.cat((nope, rope), dim=-1),
            hbm_kv_bytes=hbm_bytes,
            dram_kv_bytes=self._host_view(cache),
            source_block_table=plan.source_table,
            resident_block_table=plan.resident_table,
            hot_block_table=plan.hot_table,
            actual_seq_lengths_query=plan.query_ends,
            actual_seq_lengths_key=plan.seq_lens,
            is_first_fill=plan.copy_is_first_fill if plan.copy_is_first_fill is not None else plan.is_first_fill,
            topk_src_ids=src,
            topk_dst_slots=dst,
            topk_miss_counts=query_misses,
            copy_src_ids=self.miss_src[: plan.num_decodes],
            copy_dst_slots=self.miss_dst[: plan.num_decodes],
            copy_counts=copies,
            scale_value=float(scale),
            attention_out=out,
            # The same Resident null marker as the LIM call; the source table
            # keeps 0 as its null page.
            resident_block_null_value=self.resident_null_block,
        )
        op = native.hisparse_fused_scatter_copy_quant_sparse_flash_attention
        if split_query:
            op.split_query(**copy_sfa_args, query_rope=rope)
        else:
            op(**copy_sfa_args)
        if plan.pipeline is not None:
            plan.pipeline.after_copy(plan, cache)
        if mtp is not None:
            copies.zero_()
        return out

    # -------------------------------------------------------------- kernels
    def _load_native(self):
        if self._native is None:
            namespace = _native_namespace()
            missing = _missing_native_ops(namespace)
            if missing:
                raise RuntimeError(
                    "Ascend HiSparse fused LIM / Copy-SFA require the compiled vllm-ascend kernels: "
                    f"missing {missing} in torch.ops.{_NATIVE_NAMESPACE}. Rebuild the vllm-ascend wheel."
                )
            self._native = namespace
            logger.info_once(
                "[hisparse] fused LIM / Copy-SFA native kernels loaded from torch.ops.%s",
                _NATIVE_NAMESPACE,
            )
        return self._native


def create_fused_ops(
    *,
    runtime: Any,
    leader_ops: Any | None,
) -> AscendHiSparseFusedOps:
    """Leader allocates; followers reuse the leader's group-level state."""
    if leader_ops is not None:
        fused = getattr(leader_ops, "fused", None)
        if fused is None:
            raise RuntimeError("Bind the HiSparse leader's fused ops before follower caches.")
        return fused
    # The hot tables and request state bind after the source cache during core
    # init (bind_source_cache is the only create_cache_ops site). plan_for_batch
    # validates the binding on the first decode forward.
    fused = AscendHiSparseFusedOps(
        device=runtime.device,
        max_num_reqs=runtime.max_num_reqs,
        max_rows=runtime.max_swap_rows,
    )
    # Bind the kernels during engine init rather than on the first fused call:
    # the lazy path could land inside a graph capture, and a missing build or
    # OPP/tiling misconfiguration should fail startup with an actionable message.
    fused._load_native()
    return fused
