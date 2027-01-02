# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Group-level fused HiSparse decode and draft TopK reuse."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.indexer import INDEXER_K_CACHE_SLOT, INDEXER_SCALE_CACHE_SLOT
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_host_block_table as host_block_table
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.utils import bootstrap_custom_op_env

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadata
    from vllm_ascend.hisparse.plan_pipeline import AicpuPlanStream
    from vllm_ascend.hisparse.qlih_fe import EvictionStream, QlihFeGroup

# Mirror the kernel constants of sfa_kv_offload (kept local to avoid importing
# the KV-offload manager from the HiSparse package).
LIM_TOPK = 2048
LIM_CACHE_BLOCK_SIZE = 128
# Capacity of the per-request union miss list: LIM writes [B, 32768] and
# Copy-SFA reads the same buffer as [B, 1, 32768].
LIM_UNION_ROWS = 32768
_SOURCE_TABLE, _RESIDENT_TABLE, _HOT_TABLE = range(3)

# The fused LIM and Copy-SFA kernels come from flashinfer: each operator exposes
# a Python entry of its own name there that registers and calls it.
_FLASHINFER_OPS = "flashinfer.operators.models.glm_v5"
_FUSED_OPS = (
    "hisparse_pre_qlih",
    "hisparse_fused_quant_lightning_indexer_hit",
    "hisparse_post_qlih",
    "hisparse_fused_scatter_copy_quant_sparse_flash_attention",
)
# The vllm-ascend extension registers the host pool view under this torch
# namespace; importing the package also publishes the CANN op package path (the
# vendored OPP tree built together with the extension).
_NATIVE_PACKAGE = "vllm_ascend.vllm_ascend_C"
_NATIVE_NAMESPACE = "_C_ascend"
_REQUIRED_OPS = _FUSED_OPS + ("hisparse_mapped_host_view",)

# Why this worker keeps upstream's HiSparse decode, once `resolve_fused_decode` has
# settled it. A worker process serves one vLLM config.
_UNRESOLVED = object()
_decode_reason: Any = _UNRESOLVED

# Dequant scale dtype the LIM kernel takes for each index-key dtype: the INT8
# C8 indexer (A3) stores FP16 scales, the FP8 E4M3FN one (A5) stores FP32.
_LIM_SCALE_DTYPES = {torch.int8: torch.float16, torch.float8_e4m3fn: torch.float32}


class _OpsNamespace(Protocol):
    """What this module needs from ``torch.ops.<namespace>``: lookup by operator name."""

    def __getattr__(self, name: str) -> Any: ...


def _explicit_urma(transfer: Any) -> bool:
    """Keep r423's explicit PD URMA and the newer HiSparse prefetch opt-in."""
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    if transfer.kv_connector == "MultiConnector":
        connectors = extra.get("connectors", ())
    else:
        connectors = ({"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra},)
    for child in connectors:
        options = child.get("kv_connector_extra_config") or {}
        if child.get("kv_connector") == "MooncakeConnectorV2" and options.get("hisparse_shared_urma") is True:
            return True
        if child.get("kv_connector") == "HiSparseConnector" and options.get("enable_hisparse_urma_prefetch") is True:
            return True
    return False


def _config_unsupported_reason(config: VllmConfig) -> str | None:
    """What the fused HiSparse decode needs and this vLLM config lacks, else None."""
    if os.getenv("GLM53_FI_FUSED_D") != "1":
        return "GLM53_FI_FUSED_D=1"
    if getattr(getattr(config, "attention_config", None), "hisparse_config", None) is None:
        return "HiSparse"
    # FP8 names the payload in both formats. Only native C8 supplies the
    # single FP32 scale read by QLIH. MX stores four E8M0 scales instead.
    if getattr(getattr(config, "kernel_config", None), "sparse_indexer_topk_backend", None) == "flashinfer":
        return "a native C8 indexer (MX uses four scales)"
    from vllm_ascend.models.glm5 import matches_model

    if getattr(config, "model_config", None) is None or not matches_model(config):
        return "a GLM-5.3 model"
    parallel = config.parallel_config
    kv_transfer = config.kv_transfer_config
    if (
        parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
    ):
        return "PCP=DCP=PP=1"
    # A disaggregated Decode instance pairs HiSparseConnector with MooncakeConnectorV2 in a
    # MultiConnector, and vLLM hands each sub-connector a config that lists only itself.
    if kv_transfer is None or not (
        kv_transfer.has_connector("HiSparseConnector") or kv_transfer.kv_connector == "MooncakeConnectorV2"
    ):
        return "HiSparseConnector (directly or nested in MultiConnector)"
    qlih_dtype = get_current_hardware_profile().hisparse_qlih_dtype
    if qlih_dtype is None:
        return "an A3 or A5 device"
    if config.cache_config.cache_dtype != qlih_dtype or config.attention_config.indexer_kv_dtype != qlih_dtype:
        return f"kv cache and indexer KV dtype {qlih_dtype}"
    if config.cache_config.block_size not in (None, LIM_CACHE_BLOCK_SIZE):
        return f"block_size {LIM_CACHE_BLOCK_SIZE}"
    speculative = config.speculative_config
    if speculative is not None and (speculative.num_speculative_tokens or 0) > 13:
        return "at most 13 speculative tokens"
    # URMA prefetch is an explicit opt-in that stages the follower gathers of
    # HisparseResolveResidency. Copy-SFA replaces that resolver and reads the
    # mapped Host pages itself, so an explicit request keeps the default path.
    if _explicit_urma(kv_transfer):
        return "URMA prefetch to stay off"
    return None


def fused_ops_unsupported_reason(config: VllmConfig | None = None) -> str | None:
    """What the vLLM config lacks for the fused HiSparse decode, or None when it has it all.

    Layers are not built yet where the config settles page alignment and URMA, so
    this is necessary only. `fused_decode_unsupported_reason` settles the rest."""
    if config is None:
        from vllm_ascend.ascend_config import _INIT_VLLM_CONFIG

        config = get_current_vllm_config_or_none() or _INIT_VLLM_CONFIG
    if config is None:
        return "a vLLM config"
    return _config_unsupported_reason(config)


def fused_ops_enabled(config: VllmConfig | None = None) -> bool:
    return fused_ops_unsupported_reason(config) is None


def layer_fused_unsupported_reason(impl: AscendHiSparseImpl) -> str | None:
    """What one HiSparse layer lacks for the fused kernels, or None when it fits."""
    if not impl.enable_sparse_sfa_c8:
        return "a C8 sparse SFA layer"
    if impl.topk != LIM_TOPK:
        return f"TopK {LIM_TOPK}"
    if impl.qk_rope_head_dim != 64:
        return "qk_rope_head_dim 64"
    return None


def resolve_fused_decode(vllm_config: VllmConfig, forward_context: dict[str, Any]) -> str | None:
    """Settle once whether this worker takes the fused HiSparse decode.

    Runs once every layer is built. The kernels must fit each HiSparse layer and
    the draft model must share its TopK; otherwise every layer keeps upstream's decode.
    """
    global _decode_reason
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    reason = fused_ops_unsupported_reason(vllm_config)
    layers = [layer for layer in forward_context.values() if getattr(layer, "hisparse_cache", None) is not None]
    if reason is None and not layers:
        reason = "at least one HiSparse layer"
    if reason is None:
        for layer in layers:
            impl = getattr(layer, "impl", None)
            if not isinstance(impl, AscendHiSparseImpl):
                reason = "an Ascend HiSparse SFA layer"
            else:
                reason = layer_fused_unsupported_reason(impl)
            if reason is not None:
                break
    if reason is None:
        drafts = sum(
            bool(getattr(layer, "is_draft_layer", False) or getattr(layer.hisparse_cache, "draft_layer", False))
            for layer in layers
        )
        speculative = vllm_config.speculative_config or SimpleNamespace()
        draft_hf_config = getattr(getattr(speculative, "draft_model_config", None), "hf_config", None)
        shares_topk = getattr(speculative, "method", None) == "mtp" and getattr(
            draft_hf_config, "index_share_for_mtp_iteration", False
        )
        if drafts > 1:
            reason = "one HiSparse draft layer"
        elif drafts and not shares_topk:
            reason = "a draft model that shares its TopK indices"
    for layer in layers:
        impl = getattr(layer, "impl", None)
        if isinstance(impl, AscendHiSparseImpl):
            impl._fused_enabled = reason is None
    _decode_reason = reason
    logger.info(
        "[hisparse] fused decode %s",
        "on" if reason is None else f"off, it needs {reason}; keeping upstream's decode",
    )
    return reason


def fused_decode_unsupported_reason(config: VllmConfig | None = None) -> str | None:
    """Why this worker keeps upstream's HiSparse decode, or None when it takes the fused one.

    Before `resolve_fused_decode` has run, the config alone answers."""
    if _decode_reason is not _UNRESOLVED:
        return _decode_reason
    return fused_ops_unsupported_reason(config)


def fused_decode_enabled(config: VllmConfig | None = None) -> bool:
    return fused_decode_unsupported_reason(config) is None


def _missing_native_ops(namespace: _OpsNamespace) -> list[str]:
    return [name for name in _REQUIRED_OPS if not hasattr(namespace, name)]


def _stream_capturing() -> bool:
    """Whether the current stream is recording a graph (patchable in tests)."""
    return torch.npu.is_current_stream_capturing()


def _extension_namespace() -> _OpsNamespace:
    """The vllm-ascend extension's torch namespace, importing the package once to register it."""
    namespace = getattr(torch.ops, _NATIVE_NAMESPACE)
    if not hasattr(namespace, "hisparse_mapped_host_view"):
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


class _HiSparseKernels:
    """The fused operators from flashinfer, the rest from the vllm-ascend extension."""

    def __getattr__(self, name: str) -> Any:
        if name in _FUSED_OPS:
            return getattr(importlib.import_module(f"{_FLASHINFER_OPS}.{name}.interface"), name)
        if not name.startswith("hisparse_"):
            raise AttributeError(name)
        return getattr(_extension_namespace(), name)


def _native_namespace() -> Any:
    """The kernels' entry points; each one is resolved on first use."""
    return _HiSparseKernels()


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
    query_ends: torch.Tensor
    seq_lens: torch.Tensor
    source_table: torch.Tensor
    resident_table: torch.Tensor
    hot_table: torch.Tensor
    copy_is_first_fill: torch.Tensor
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
        self.request_rows = torch.arange(max_reqs, dtype=torch.int32, device=device)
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
    metadata: AscendHiSparseMetadata,
    leader_metadata: AscendHiSparseMetadata,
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


class AscendHiSparseLIMCopySFA:
    """Owns the LIM and Copy-SFA buffers and calls of one HiSparse index group."""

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
        # The colocated Core block pool reserves page zero.
        self.resident_null_block = 0
        self._native = None
        self._block_tables: torch.Tensor | None = None

        rows, reqs = max_rows, max_num_reqs
        # LIM outputs (per speculative step row) and per-request union miss lists.
        self.topk_src = torch.full((rows, 1, LIM_TOPK), -1, dtype=torch.int32, device=device)
        self.topk_dst = torch.full_like(self.topk_src, -1)
        self.topk_miss_counts = torch.zeros(rows, dtype=torch.int32, device=device)
        self.miss_src = torch.full((reqs, 1, LIM_UNION_ROWS), -1, dtype=torch.int32, device=device)
        self.miss_dst = torch.full_like(self.miss_src, -1)
        self.miss_counts = torch.zeros(reqs, dtype=torch.int32, device=device)
        self.copy_is_first_fill = torch.zeros(reqs, dtype=torch.int32, device=device)
        self.num_valid_rows = torch.zeros(1, dtype=torch.int32, device=device)
        self.query_ends = torch.ones(reqs, dtype=torch.int32, device=device)
        self._host_views: dict[tuple[Any, int, int], torch.Tensor] = {}
        # The plan of the forward in progress: built by the group leader,
        # reused by its followers (see plan_for_forward).
        self._plan_context: Any = None
        self._group_plan: FusedPlan | None = None
        self.mtp: _MTPReuse | None = None
        self.qlih_fe: QlihFeGroup | None = None

    def bind_block_tables(self, pages: int, source_pages: int, hot_pages: int) -> None:
        """Fix the table geometry before graph capture.

        ``pages`` and ``source_pages`` are the resident and source tables' widths
        (blocks per request); ``hot_pages`` is the hot region's width.
        """
        self._block_table_buffer(pages, source_pages, hot_pages)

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

    def bind_mtp(self, last_token_indices: torch.Tensor) -> None:
        """Bind the speculator's stable row mapping for a single shared MTP layer."""
        if last_token_indices.ndim != 1 or last_token_indices.device != self.topk_src.device:
            raise ValueError("HiSparse MTP requires a device vector of last-token indices")
        self.mtp = _MTPReuse(last_token_indices, self.max_num_reqs)

    @staticmethod
    def _page_stride(cache: HiSparseCacheHandle, layer_name: str) -> int:
        hot_view = cache.runtime.hot
        view = hot_view.attention_cache
        block_stride = hot_view.attention_block_stride * view.stride(1)
        view_stride = view.stride(0)
        page_stride, remainder = divmod(block_stride, view_stride) if view_stride > 0 else (0, 0)
        if page_stride < 1 or remainder:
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
        source.zero_()
        resident.fill_(self.resident_null_block)
        hot.fill_(self.resident_null_block)
        source_pages = host_table.shape[1]
        resident_pages = cache.block_table.shape[1]
        hot_pages = runtime.hot_block_table.shape[1]
        source[:, :source_pages].copy_(host_table[requests])
        resident[:, :resident_pages].copy_(cache.block_table.index_select(0, state_rows))
        hot[:, :hot_pages].copy_(runtime.hot_block_table[requests])
        if page_stride > 1:
            for pages in (resident[:, :resident_pages], hot[:, :hot_pages]):
                nulls = pages == self.resident_null_block
                pages.mul_(page_stride).masked_fill_(nulls, self.resident_null_block)
        return source, resident, hot

    def prepare_mtp_reuse(
        self,
        cache: HiSparseCacheHandle,
        metadata: AscendHiSparseMetadata,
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
        if metadata.block_size != runtime.hot.block_size:
            raise RuntimeError(f"HiSparse MTP requires block_size={runtime.hot.block_size}")
        if runtime.hot_block_table.shape[1] * metadata.block_size < LIM_TOPK:
            raise RuntimeError("HiSparse MTP prefill requires a hot region large enough for one TopK")
        prefill = slice(decodes, count)
        rows = mtp.last_token_indices[prefill].clamp(0, logical.shape[0] - 1).long()
        src = logical.index_select(0, rows).to(torch.int32)
        bound = runtime.request_state_indices[prefill]
        # A temporary draft refill overwrites native Hot slots. Mask padding
        # before invalidation so an unbound row cannot invalidate state zero.
        assert self.qlih_fe is not None
        group = self.qlih_fe
        group.worker.join()
        used = ((mtp.request_rows[:, None] == bound) & ~mtp.inactive[prefill]).any(dim=1, keepdim=True)
        group.tags.masked_fill_(used, -1)
        if group.projection_state is not None:
            group.projection_state.masked_fill_(used, -1)
        states = bound.clamp_min(0)
        source, resident, hot = self._stage_tables(cache, cache, prefill, states, "MTP prefill")
        inactive = mtp.inactive[prefill, None]
        source.masked_fill_(inactive, 0)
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
        attn_metadata: AscendHiSparseMetadata | None,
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
        num_decodes = attn_metadata.num_decodes
        num_prefills = attn_metadata.num_prefills
        if reuse_topk and (
            not cache.draft_layer or self.mtp is None or num_prefills or num_prefill or num_decode > num_decodes
        ):
            raise RuntimeError(
                f"HiSparse MTP TopK reuse requires a bound single-query draft decode (layer={layer_name})"
            )
        if num_decode == 0:
            return None
        if pipeline is None and getattr(cache, "forward", cache).dummy_batch:
            raise RuntimeError(f"HiSparse fused decode received a dummy cache for layer={layer_name}")
        if (cache.draft_layer or leader.draft_layer) and self.mtp is None:
            raise RuntimeError(
                f"HiSparse MTP draft layer has no shared TopK binding (layer={layer_name}). "
                "Resolver fallback is disabled."
            )
        if self.qlih_fe is None:
            raise RuntimeError("HiSparse QLIH requires bound group state")
        if (
            attn_metadata.block_size != cache.runtime.hot.block_size
            or attn_metadata.req_id_per_token is None
            or attn_metadata.query_start_loc is None
            or cache.block_table is None
            or host_table is None
            or runtime.hot_block_table is None
            or runtime.request_state_indices is None
            # PCP shards the prefill query rows across ranks; the ordinary
            # decode/prefill split above does not describe that layout.
            or attn_metadata.pcp_partitioned
            or attn_metadata.pcp_has_global_prefill
        ):
            raise RuntimeError(
                f"Unsupported HiSparse fused decode for {layer_name}: {num_decode=}, {num_decodes=}, "
                f"block_size={attn_metadata.block_size}. Check bound tables and PCP layout."
            )
        # Fused buffers belong to this group. Core's resolver cursor is
        # untouched, and MTP reuses its own compacted slots.
        shared_rows = slice(0, num_decode)
        # No request is scheduled or moved between draft iterations. The
        # step-0 graph already staged all three tables, including prefill.
        if reuse_topk:
            tables = self._block_tables
            if tables is None:
                raise RuntimeError(f"HiSparse MTP requires step-0 tables (layer={layer_name})")
            assert self.mtp is not None  # the draft-layer check above raised otherwise
            return FusedPlan(
                num_decode_tokens=num_decode,
                num_prefill_tokens=0,
                num_decodes=num_decodes,
                block_size=attn_metadata.block_size,
                shared_rows=shared_rows,
                num_valid_rows=self.num_valid_rows,
                copy_is_first_fill=self.mtp.bulk[:num_decodes],
                query_ends=attn_metadata.query_start_loc[1 : num_decodes + 1].to(torch.int32),
                seq_lens=attn_metadata.seq_lens[:num_decodes].to(torch.int32),
                source_table=tables[_SOURCE_TABLE, :num_decodes],
                resident_table=tables[_RESIDENT_TABLE, :num_decodes],
                hot_table=tables[_HOT_TABLE, :num_decodes],
                reuse_topk=True,
            )
        block = attn_metadata.block_size
        if cache is not leader or (pipeline is not None and (num_prefill or num_prefills)):
            raise RuntimeError(f"HiSparse AICPU requires a bound decode leader (layer={layer_name})")
        tables = self._block_table_buffer(
            cache.block_table.shape[1], host_table.shape[1], runtime.hot_block_table.shape[1]
        )
        self._load_native().hisparse_pre_qlih(
            attn_metadata.query_start_loc[: num_decodes + 1],
            attn_metadata.req_id_per_token,
            attn_metadata.seq_lens[:num_decodes],
            runtime.request_state_indices,
            host_table,
            cache.block_table,
            runtime.hot_block_table,
            tables,
            self.num_valid_rows,
            self.query_ends[:num_decodes],
            *self.qlih_fe.plan_buffers(num_decodes, tables.shape[2] * block),
            self._page_stride(cache, layer_name),
            block,
            self.resident_null_block,
            self.qlih_fe.projection_state,
        )
        return FusedPlan(
            num_decode_tokens=num_decode,
            num_prefill_tokens=num_prefill,
            num_decodes=num_decodes,
            block_size=block,
            shared_rows=shared_rows,
            num_valid_rows=self.num_valid_rows,
            copy_is_first_fill=self.copy_is_first_fill[:num_decodes],
            query_ends=self.query_ends[:num_decodes],
            seq_lens=attn_metadata.seq_lens[:num_decodes],
            source_table=tables[_SOURCE_TABLE, :num_decodes],
            resident_table=tables[_RESIDENT_TABLE, :num_decodes],
            hot_table=tables[_HOT_TABLE, :num_decodes],
            pipeline=pipeline,
        )

    def plan_for_forward(
        self,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        attn_metadata: AscendHiSparseMetadata | None,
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
        """Discard views and tag projections tied to the old HBM allocation."""
        if self.qlih_fe is not None:
            self.qlih_fe.invalidate()
            self.qlih_fe = None
        self._group_plan = self._plan_context = None
        self.mtp = None
        self._host_views.clear()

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
            indexer.enable_sparse_li_c4,
            indexer.use_torch_npu_lightning_indexer,
            topk=indexer.topk_tokens,
        )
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
        assert query_scale is not None  # the C8 indexer always quantizes the query
        n_head = indexer.n_head
        if not 1 <= n_head <= 64:
            raise ValueError(f"Ascend HiSparse QLIH requires 1 to 64 index heads, got {n_head}")
        native = self._load_native()
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        requests = slice(None, plan.num_decodes)
        index_cache = indexer.k_cache.kv_cache[INDEXER_K_CACHE_SLOT].view(-1, LIM_CACHE_BLOCK_SIZE, 1, 128)
        # The kernel takes BF16 weights and, per index-key dtype, one scale
        # dtype: FP16 scales for the INT8 C8 indexer (A3), FP32 for the FP8
        # E4M3FN one (A5). The query shares the key dtype.
        assert self.qlih_fe is not None  # bound before plan_for_batch produced the plan
        if index_cache.dtype != self.qlih_fe.worker.index_dtype:
            raise ValueError(
                f"HiSparse QLIH requires {self.qlih_fe.worker.index_dtype} indexer keys and queries, "
                f"got {index_cache.dtype} keys"
            )
        scale_dtype = _LIM_SCALE_DTYPES[index_cache.dtype]
        if query.dtype != index_cache.dtype:
            raise ValueError(
                f"Ascend HiSparse fused LIM requires a {index_cache.dtype} query for {index_cache.dtype} "
                f"index keys, got {query.dtype}"
            )
        # [num_blocks, block_size, 1, 1] -> [num_blocks, block_size, 1].
        key_scale = indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT].squeeze(2)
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
        # QLIH takes a uint32 row stride on A3 and A5, so a row-strided
        # BF16 slice after the projected key can be read in place.
        index_weights = weights[:tokens]
        if not (index_weights.stride(1) == 1 and n_head <= index_weights.stride(0) <= 0xFFFFFFFF):
            index_weights = index_weights.contiguous()
        lim_args = dict(
            index_weights=index_weights,
            query_dequant_scale=query_scale,
            query=query.view(-1, n_head, 128)[:tokens].contiguous(),
            index_key_dequant_scale=key_scale,
            index_key_cache=index_cache,
            index_block_table=index_table,
            actual_seq_lengths_query=plan.query_ends,
            actual_seq_lengths_key=plan.seq_lens,
            num_valid_rows=plan.num_valid_rows,
            topk_src_ids=self.topk_src[rows],
            topk_dst_slots=self.topk_dst[rows],
            topk_miss_counts=self.topk_miss_counts[rows],
            # LIM writes the union lists as [B, 32768]; Copy-SFA reads the same
            # buffer as [B, 1, 32768].
            miss_src_ids=self.miss_src[requests, 0],
            miss_dst_slots=self.miss_dst[requests, 0],
            miss_counts=self.miss_counts[: plan.num_decodes],
        )
        lim_args["source_table"] = plan.source_table
        if plan.pipeline is not None:
            plan.pipeline.wait_for_lim(plan)
        plan.eviction = self.qlih_fe.worker
        if plan.pipeline is not None:
            plan.pipeline.eviction = plan.eviction
        self.qlih_fe.select(native, lim_args)
        return self.topk_src[rows]

    def prepare_host_view(self, cache: HiSparseCacheHandle) -> None:
        """Open the layer registration before graph capture."""
        self._host_view(cache)

    def _host_view(self, cache: HiSparseCacheHandle) -> torch.Tensor:
        """Keep each registration alive for all captured addresses."""
        host = cache.runtime.host_cache
        mapping = cache.runtime.cache_ops.host_mapping
        dram = host.view(torch.int8).view(-1, cache.runtime.hot.block_size, 1, C8_ROW_BYTES)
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
        view = self._load_native().hisparse_mapped_host_view(dram, address)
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
        native = self._load_native()
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        requests = slice(None, plan.num_decodes)
        mtp = self.mtp if plan.reuse_topk else None
        if plan.reuse_topk:
            assert mtp is not None and logical_topk is not None  # bound by plan_for_batch and the caller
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
        # Both tables address this layer view. For strided pages the kernel
        # applies the physical pitch, so block IDs stay unscaled.
        hbm_bytes = hot.attention_cache.view(torch.int8).unsqueeze(-2)
        if (
            hbm_bytes.shape[-1] != C8_ROW_BYTES
            or host.shape[0] % plan.block_size
            or host.shape[-1] * host.element_size() != C8_ROW_BYTES
        ):
            raise ValueError("HiSparse Copy-SFA requires packed 656-byte C8 rows in the hot and host caches")
        # The host cache is pinned and registered: the kernel reads it through
        # its device address (the cached view, see _host_view) and writes the
        # misses into the hot slots.
        nope, rope = query[:tokens], query_rope[:tokens]
        # The adapter consumes separate inputs directly where supported and
        # packs them once for layouts requiring a contiguous query.
        out = native.hisparse_fused_scatter_copy_quant_sparse_flash_attention(
            query=nope,
            query_rope=rope,
            hbm_kv_bytes=hbm_bytes,
            dram_kv_bytes=self._host_view(cache),
            source_block_table=plan.source_table,
            resident_block_table=plan.resident_table,
            hot_block_table=plan.hot_table,
            actual_seq_lengths_query=plan.query_ends,
            actual_seq_lengths_key=plan.seq_lens,
            is_first_fill=plan.copy_is_first_fill,
            topk_src_ids=src,
            topk_dst_slots=dst,
            topk_miss_counts=query_misses,
            copy_src_ids=self.miss_src[: plan.num_decodes],
            copy_dst_slots=self.miss_dst[: plan.num_decodes],
            copy_counts=copies,
            scale_value=float(scale),
            # The same Resident null marker as the LIM call; the source table
            # keeps 0 as its null page.
            resident_block_null_value=self.resident_null_block,
        )
        if plan.pipeline is not None:
            plan.pipeline.after_copy(plan, cache)
        if mtp is not None:
            copies.zero_()
        return out

    def _load_native(self):
        if self._native is None:
            namespace = _native_namespace()
            missing = _missing_native_ops(namespace)
            if missing:
                raise RuntimeError(
                    "Ascend HiSparse fused LIM / Copy-SFA need the flashinfer operators and the compiled "
                    f"vllm-ascend kernels that register torch.ops.{_NATIVE_NAMESPACE}.hisparse_mapped_host_view: "
                    f"missing {missing}."
                )
            self._native = namespace
            logger.info_once(
                "[hisparse] fused LIM / Copy-SFA operators loaded from flashinfer; "
                "the host pool view from torch.ops.%s",
                _NATIVE_NAMESPACE,
            )
        return self._native


def create_fused_ops(
    *,
    runtime: Any,
    leader_ops: Any | None,
) -> AscendHiSparseLIMCopySFA:
    """Leader allocates; followers reuse the leader's group-level state."""
    if leader_ops is not None:
        fused = leader_ops.fused
        if fused is None:
            raise RuntimeError("Bind the HiSparse leader's fused ops before follower caches.")
        return fused
    # The hot tables and request state bind after the source cache during core
    # init (bind_source_cache is the only create_cache_ops site). plan_for_batch
    # validates the binding on the first decode forward.
    fused = AscendHiSparseLIMCopySFA(
        device=runtime.device,
        max_num_reqs=runtime.max_num_reqs,
        max_rows=runtime.max_swap_rows,
    )
    # Resolve native symbols during engine initialization.
    # the lazy path could land inside a graph capture, and a missing build or
    # OPP/tiling misconfiguration should fail startup with an actionable message.
    fused._load_native()
    return fused
