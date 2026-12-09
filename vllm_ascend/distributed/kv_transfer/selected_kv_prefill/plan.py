# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-agnostic workspace budgeting and load-plan trimming for selected Main-KV prefill."""

from __future__ import annotations

import copy
from collections import namedtuple
from collections.abc import Sequence
from dataclasses import replace
from math import lcm, prod
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_config_builder import describe_kv_cache_backing_geometry
from vllm_ascend.core.kv_cache_interface import get_kv_cache_compression_ratio
from vllm_ascend.core.selected_kv_config import (
    SELECTED_KV_DEFAULT_MAX_QUERY_RATIO as DEFAULT_MAX_QUERY_RATIO,
)
from vllm_ascend.core.selected_kv_config import (
    SELECTED_KV_DEFAULT_MIN_HISTORY_TOKENS as DEFAULT_MIN_HISTORY_TOKENS,
)
from vllm_ascend.core.selected_kv_config import (
    SELECTED_KV_MAX_BATCHED_TOKENS as MAX_BATCHED_TOKENS,
)
from vllm_ascend.core.selected_kv_config import (
    SELECTED_KV_MAX_HISTORY_TOKENS as MAX_HISTORY_TOKENS,
)
from vllm_ascend.core.selected_kv_config import (
    SELECTED_KV_MAX_REQUESTS as MAX_REQUESTS,
)
from vllm_ascend.core.selected_kv_config import (
    selected_kv_enabled,
)
from vllm_ascend.core.selected_kv_config import (
    valid_selected_kv_max_query_ratio as valid_max_query_ratio,
)
from vllm_ascend.core.selected_kv_config import (
    valid_selected_kv_min_history_tokens as valid_min_history_tokens,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner as cp
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import layerwise_cache_layout as lcl
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.direct_gva_step_controller import (
    RING_DEPTH,
    GvaExporterFn,
    bind_default_gva_exporter,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    OmittedColumns,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.sparse_column_layout import (
    DEFAULT_TOPK_WIDTH,
    MAX_TOPK_WIDTH,
    SparseColumnDescriptor,
    SparseColumnRole,
    SparseImplSpec,
    build_role_col_masks,
    discover_layer_sparse_columns,
    layer_sort_key,
    resolve_sparse_topk_owners,
)
from vllm_ascend.utils import vllm_version_is

DEFAULT_PAGE_ROWS = 128
MAX_TABLE_COLUMNS = 16384
NATIVE_ALIGNMENT = 2 * 1024 * 1024
KERNEL_CORES, BITMAP_WORD_BITS, HISTORY_IDS_PER_CORE_TILE = 32, 32, 2048
BITMAP_WORDS_PER_CORE_TILE = HISTORY_IDS_PER_CORE_TILE // BITMAP_WORD_BITS
HISTORY_IDS_PER_GROUP = KERNEL_CORES * HISTORY_IDS_PER_CORE_TILE
MAX_UNION_GROUPS = max(1, (MAX_HISTORY_TOKENS + HISTORY_IDS_PER_GROUP - 1) // HISTORY_IDS_PER_GROUP)
MAX_UNION_WORDS_PER_CORE = MAX_UNION_GROUPS * BITMAP_WORDS_PER_CORE_TILE
BITMAP_INTS = KERNEL_CORES * MAX_UNION_WORDS_PER_CORE
PARTIAL_BITMAP_INTS = KERNEL_CORES * BITMAP_INTS
UNION_STATUS_STAGES, COUNTER_STRIDE = 2, 8
UNION_STATUS_WORDS = UNION_STATUS_STAGES * KERNEL_CORES * COUNTER_STRIDE
OBJECT_BASE_BYTES_PER_BLOCK = RING_DEPTH * 8
MEMCACHE_SSD_HIT_GVA = (1 << 64) - 1
SCRATCH_SHAPES = (
    (PARTIAL_BITMAP_INTS,),
    (BITMAP_INTS,),
    (UNION_STATUS_STAGES * KERNEL_CORES, COUNTER_STRIDE),
)
EXPECTED_UNION_LAYOUT = (
    KERNEL_CORES,
    BITMAP_WORD_BITS,
    HISTORY_IDS_PER_CORE_TILE,
    BITMAP_WORDS_PER_CORE_TILE,
    COUNTER_STRIDE,
    PARTIAL_BITMAP_INTS,
    BITMAP_INTS,
    UNION_STATUS_WORDS,
)
SelectedRequest = namedtuple("SelectedRequest", "request_id history_tokens query_tokens selected")
TrimmedPlan = namedtuple("TrimmedPlan", "ids va_addrs replacements selected_req_ids domain")
_WS = namedtuple("_WS", "union_capacity max_requests meta_shape scratch_shapes output_shapes fixed_bytes topk_width")
_KB = namedtuple(
    "_KB",
    "available_bytes native_page_bytes native_padding_bytes fixed_bytes bytes_per_block maximum_blocks "
    "native_budget_bytes",
)


def verify_union_layout(ops: Any) -> None:
    """Verify Python union-bitmap workspace constants match compiled C++ ``selected_kv_layout.h``."""
    if callable(layout_fn := getattr(ops, "selected_kv_union_layout", None)):
        raw = layout_fn()
        if isinstance(raw, (list, tuple)):
            actual = tuple(int(v) for v in raw)
            if actual != EXPECTED_UNION_LAYOUT:
                raise RuntimeError(
                    "Selected KV union bitmap layout mismatch: "
                    f"Python expected {EXPECTED_UNION_LAYOUT}, C++ built {actual}"
                )


def classify_request(
    request_id: str,
    target_token_len: int,
    query_tokens: int,
    max_query_ratio: float = DEFAULT_MAX_QUERY_RATIO,
    min_history_tokens: int = DEFAULT_MIN_HISTORY_TOKENS,
) -> SelectedRequest:
    """Select cached prefill requests with H > min_history_tokens and Q / (H + Q) <= max_query_ratio."""
    vq = type(query_tokens) is int and 0 < query_tokens <= target_token_len
    h, q = (target_token_len - query_tokens, query_tokens) if vq else (target_token_len, 0)
    ok = vq and valid_max_query_ratio(max_query_ratio) and valid_min_history_tokens(min_history_tokens)
    sel = ok and int(min_history_tokens) < h <= MAX_HISTORY_TOKENS and q / (h + q) <= float(max_query_ratio)
    return SelectedRequest(request_id, h, q, sel)


def sparse_capable_layer_names(runner: Any) -> list[str]:
    """Return sorted layer names whose runtime attention impl exposes ``sparse_kv_spec()``."""
    ctx = getattr(getattr(runner, "compilation_config", None), "static_forward_context", None) or {}
    found = [
        name
        for name, mod in ctx.items()
        if callable(spec_fn := getattr(getattr(mod, "impl", None), "sparse_kv_spec", None))
        and isinstance(spec_fn(), SparseImplSpec)
    ]
    found.sort(key=layer_sort_key)
    return found


class SelectedWorkspaceSpec(_WS):
    @classmethod
    def from_bounds(
        cls,
        q_cap: int,
        max_seqs: int,
        mlen: int = MAX_HISTORY_TOKENS,
        *,
        topk_width: int = DEFAULT_TOPK_WIDTH,
        page_rows: int = DEFAULT_PAGE_ROWS,
        tokens_per_row: int = 1,
    ) -> SelectedWorkspaceSpec:
        if (
            not 0 < q_cap <= MAX_BATCHED_TOKENS
            or max_seqs <= 0
            or not 0 < topk_width <= MAX_TOPK_WIDTH
            or page_rows <= 0
            or tokens_per_row <= 0
        ):
            raise ValueError("Selected KV workspace bounds exceed kernel limits")
        reqs = min(MAX_REQUESTS, max_seqs, q_cap)
        max_rows = max(1, mlen // tokens_per_row)
        raw = min(max_rows, MAX_HISTORY_TOKENS, topk_width * q_cap)
        align = lcm(page_rows, DEFAULT_PAGE_ROWS) if page_rows <= DEFAULT_PAGE_ROWS else page_rows
        if MAX_HISTORY_TOKENS % align != 0:
            align = page_rows
        cap = min(MAX_HISTORY_TOKENS, max(align, ((raw + align - 1) // align) * align))
        meta_shape = (reqs, 4)
        outs = ((reqs, cap), (reqs, COUNTER_STRIDE))
        fixed = 4 * sum(map(prod, (*SCRATCH_SHAPES, *outs))) + RING_DEPTH * 4 * prod(meta_shape)
        return cls(cap, reqs, meta_shape, SCRATCH_SHAPES, outs, fixed, topk_width)


class SelectedKVBudget(_KB):
    @classmethod
    def reserve(cls, avail: int, page_bytes: int, fixed: int, per_block: int, pad: int = 0) -> SelectedKVBudget:
        if avail <= 0 or page_bytes <= 0 or fixed < 0 or per_block < 0:
            raise ValueError("Workspace budgets must be positive with nonnegative overhead bytes")
        max_blocks = (avail - pad) // page_bytes
        native_budget = avail - pad - fixed - per_block * max_blocks
        if max_blocks <= 0 or native_budget < page_bytes:
            raise ValueError("Insufficient physical memory for native KV capacity and selected-KV workspace")
        return cls(avail, page_bytes, pad, fixed, per_block, max_blocks, native_budget)

    def validate(self, num_blocks: int, native_storage: int | None = None) -> None:
        if type(num_blocks) is not int or not 0 < num_blocks <= self.maximum_blocks:
            raise ValueError("Final native block count exceeds the selected-KV workspace reservation")
        nat = (
            num_blocks * self.native_page_bytes + self.native_padding_bytes
            if native_storage is None
            else native_storage
        )
        if nat + self.fixed_bytes + self.bytes_per_block * num_blocks > self.available_bytes:
            raise ValueError("Native KV storage plus selected-KV workspace exceeds the physical memory budget")


def _builder_layer_inputs(raw_specs: dict[str, Any], layer_configs: dict[str, Any] | None = None) -> dict[str, Any]:
    if vllm_version_is("0.34.0"):
        return copy.deepcopy(raw_specs)
    if layer_configs is not None and set(layer_configs) == set(raw_specs):
        return copy.deepcopy(layer_configs)
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig

    from vllm_ascend.core.kv_cache_compat import legacy_manager_config

    return {
        name: KVCacheLayerConfig(legacy_manager_config(spec), spec, is_draft=getattr(spec, "is_draft", False))
        for name, spec in copy.deepcopy(raw_specs).items()
    }


def _probe_pool_geometry(
    vllm_config: Any,
    raw_specs: dict[str, Any],
    layer_configs: dict[str, Any] | None = None,
) -> tuple[int, int]:
    if not raw_specs:
        raise ValueError("Selected KV requires non-empty KV cache specs")
    probe_vcfg = copy.copy(vllm_config)
    if (orig_cc := getattr(vllm_config, "cache_config", None)) is not None:
        probe_cc = copy.copy(orig_cc)
        probe_cc.num_gpu_blocks_override = None
        probe_vcfg.cache_config = probe_cc
    builder = get_kv_cache_config_builder(probe_vcfg)
    groups = builder.get_kv_cache_groups(probe_vcfg, _builder_layer_inputs(raw_specs, layer_configs))
    cfg1 = builder.get_kv_cache_config_from_groups(probe_vcfg, groups, num_blocks=1)
    r1 = cp.plan_layerwise_cache_reuse(cfg1, probe_vcfg)
    if r1 is not None and r1.has_layer_reuse:
        specs = lcl.get_layerwise_kv_cache_specs(cfg1)
        per_block = sum(t.block_stride for t in r1.kv_cache_tensors)
        slot_align = sum(lcm(*(lcl.cache_view_alignment(specs[n]) for n in t.layers)) for t in r1.kv_cache_tensors)
        return max(1, per_block), max(1, len(r1.kv_cache_tensors)) * NATIVE_ALIGNMENT + slot_align

    geom = describe_kv_cache_backing_geometry(builder, probe_vcfg, groups, cfg1)
    return geom.bytes_per_block, geom.fixed_bytes + geom.alignment_slots * NATIVE_ALIGNMENT


def _kernel_page_rows_for_layer(runner: Any, layer_name: str, default_page_rows: int, tokens_per_row: int) -> int:
    for groups in getattr(runner, "attn_groups", ()) or ():
        for grp in groups:
            if layer_name in getattr(grp, "layer_names", ()):
                raw_kbs = getattr(grp, "kernel_block_size", None)
                if raw_kbs is None:
                    gid = getattr(grp, "kv_cache_group_id", -1)
                    k_sizes = getattr(runner, "kernel_block_sizes", ()) or ()
                    if 0 <= gid < len(k_sizes):
                        raw_kbs = k_sizes[gid]
                if raw_kbs is not None:
                    kbs = int(raw_kbs)
                    if kbs <= 0 or kbs % tokens_per_row != 0:
                        raise ValueError(
                            f"Layer {layer_name!r} kernel_block_size={kbs} incompatible with ratio={tokens_per_row}"
                        )
                    return kbs // tokens_per_row
    return default_page_rows


def _resolve_main_workspace_geometry(
    vllm_config: Any,
    runner: Any,
    raw_specs: dict[str, Any],
    capable_names: Sequence[str],
    layer_configs: dict[str, Any] | None = None,
) -> tuple[int, int]:
    ctx = getattr(getattr(runner, "compilation_config", None), "static_forward_context", None) or {}
    main_items = [
        (name, raw_specs[name])
        for name in capable_names
        if name in raw_specs and isinstance(raw_specs[name], MLAAttentionSpec)
    ]
    if not main_items:
        return DEFAULT_PAGE_ROWS, 1
    group_kbs: dict[str, int] = {}
    try:
        builder = get_kv_cache_config_builder(vllm_config)
        for g in builder.get_kv_cache_groups(vllm_config, _builder_layer_inputs(raw_specs, layer_configs)):
            g_bsize = int(get_group_layout(g).block_size)
            common: set[int] | None = None
            for ln, lspec in get_group_layer_layouts(g).items():
                sup_fn = getattr(getattr(ctx.get(ln), "backend", None), "get_supported_kernel_block_sizes", None)
                if callable(sup_fn):
                    cands = {int(k) for k in sup_fn(lspec) if int(k) > 0 and g_bsize % int(k) == 0}
                    if cands:
                        common = cands if common is None else (common & cands)
            if common:
                chosen = max(common)
                for ln in g.layer_names:
                    group_kbs[ln] = chosen
    except Exception:
        group_kbs.clear()

    geom: set[tuple[int, int]] = set()
    for name, spec in main_items:
        ratio = int(get_kv_cache_compression_ratio(spec))
        if ratio <= 0 or int(spec.block_size) % ratio != 0:
            raise ValueError(f"Layer {name!r} block_size={spec.block_size} incompatible with ratio={ratio}")
        def_rows = int(getattr(spec, "num_states", int(spec.block_size) // ratio))
        if name in group_kbs and group_kbs[name] % ratio == 0:
            def_rows = group_kbs[name] // ratio
        geom.add((_kernel_page_rows_for_layer(runner, name, def_rows, ratio), ratio))
    if len(geom) != 1:
        raise ValueError(f"Selected KV requires uniform (page_rows, tokens_per_row) across SPARSE_MAIN layers: {geom}")
    return next(iter(geom))


def reserve_selected_kv_workspace(worker: Any, available_bytes: Any = None) -> Any:
    avail = worker.available_kv_cache_memory_bytes if available_bytes is None else available_bytes
    acfg = (
        getattr(worker, "ascend_config", None)
        or getattr(getattr(worker, "model_runner", None), "ascend_config", None)
        or get_ascend_config()
    )
    if not selected_kv_enabled(acfg):
        return avail
    vcfg, cc, runner = worker.vllm_config, worker.cache_config, worker.model_runner
    r_dev = getattr(runner, "device", None)
    if (r_dev is not None and torch.device(r_dev).type == "npu") or (
        hasattr(torch, "npu") and torch.npu.is_available() is True
    ):
        from vllm_ascend.utils import enable_custom_op

        if enable_custom_op() is False:
            raise ValueError("Selected KV requires compiled vllm_ascend_C custom ops")
    acfg.selected_kv_config.validate_deployment(vcfg, acfg)
    capable = sparse_capable_layer_names(runner)
    if not capable:
        raise ValueError("Selected KV requires at least one sparse attention layer implementing sparse_kv_spec()")
    if not vllm_version_is("0.34.0") and callable(
        get_layer_cfgs := getattr(worker, "get_kv_cache_layer_configs", None)
    ):
        layer_configs = get_layer_cfgs()
        raw_specs = {name: cfg.spec for name, cfg in layer_configs.items()}
    else:
        layer_configs = None
        raw_specs = worker.get_kv_cache_spec()
    capable_in_specs = [name for name in capable if name in raw_specs]
    _, topk_w = resolve_sparse_topk_owners(
        runner.compilation_config.static_forward_context,
        capable_in_specs,
        model_config=vcfg.model_config,
    )
    page_rows, tokens_per_row = _resolve_main_workspace_geometry(
        vcfg, runner, raw_specs, capable_in_specs, layer_configs=layer_configs
    )
    per_block, pad = _probe_pool_geometry(vcfg, raw_specs, layer_configs=layer_configs)
    s = vcfg.scheduler_config
    spec = SelectedWorkspaceSpec.from_bounds(
        s.max_num_batched_tokens,
        s.max_num_seqs,
        vcfg.model_config.max_model_len,
        topk_width=topk_w,
        page_rows=page_rows,
        tokens_per_row=tokens_per_row,
    )
    budget = SelectedKVBudget.reserve(int(avail), per_block, spec.fixed_bytes, OBJECT_BASE_BYTES_PER_BLOCK, pad)
    if (ovr := getattr(cc, "num_gpu_blocks_override", None)) is not None:
        budget.validate(ovr)
    runner.selected_kv_budget = budget
    return budget.native_budget_bytes


def discover_selected_main_entries(
    runner: Any,
    worker: Any,
    kv_cache_config: Any,
) -> tuple[tuple[SparseColumnDescriptor, ...], dict[str, str], int]:
    """Discover model-decoupled ``SPARSE_MAIN`` descriptors and TopK ownership via ``layerwise``."""
    if getattr(worker, "dspark_prefix_cache", None) is not None or worker.external_slot_release_waiter is not None:
        raise ValueError("Selected main reads require standalone GVA layerwise worker without external slot waiters")
    capable = frozenset(sparse_capable_layer_names(runner))
    if not capable:
        raise ValueError("Selected KV requires at least one sparse attention layer implementing sparse_kv_spec()")
    entries = discover_layer_sparse_columns(
        worker,
        kv_cache_config,
        roles=frozenset({SparseColumnRole.SPARSE_MAIN}),
        eligible_main_layers=capable,
        kernel_block_size_resolver=lambda name, def_rows, ratio: _kernel_page_rows_for_layer(
            runner, name, def_rows, ratio
        ),
        prefer_ephemeral_main=True,
    )
    if not entries:
        raise ValueError("Selected KV found no cacheable SPARSE_MAIN layers in KVCacheConfig")
    owners, topk_w = resolve_sparse_topk_owners(
        runner.compilation_config.static_forward_context,
        [e.layer_name for e in entries],
        model_config=getattr(getattr(runner, "vllm_config", None), "model_config", None),
    )
    return entries, owners, topk_w


def load_default_exporter(worker: Any = None) -> GvaExporterFn:
    return bind_default_gva_exporter(worker, default_allow_unmapped=False)


def _hit_tokens(req: Any, worker: Any) -> int:
    if (ls := req.load_spec) is None:
        return 0
    if not getattr(worker, "use_eagle", False) and getattr(ls, "pool_hit_tokens", None) is not None:
        return int(ls.pool_hit_tokens)
    skip = getattr(ls, "kvpool_store_skip_tokens", None)
    return int(ls.kvpool_cached_tokens if skip is None else skip)


def _request_group_blocks(req: Any, group_id: int) -> NDArray[np.int64] | None:
    tr = getattr(req, "transfer", req)
    if callable(mat := getattr(tr, "_materialize_ids", None)) and getattr(tr, "ids_source", None) is not None:
        mat()
    grps = getattr(tr, "block_ids_by_group_np", None)
    if not grps or group_id >= len(grps) or (arr := np.asarray(grps[group_id])).ndim != 1 or arr.dtype.kind not in "iu":
        return None
    return arr.astype(np.int64, copy=False)


def _request_gvas(
    req: Any, group_id: int, hist: int, cnt: int, sched_tokens: int, worker: Any
) -> NDArray[np.uint64] | None:
    tr = getattr(req, "transfer", req)
    locs = getattr(tr, "load_block_gvas_by_group_np", None)
    if not locs or group_id >= len(locs) or (arr := np.asarray(locs[group_id])).ndim != 1 or arr.dtype.kind not in "iu":
        return None
    if cnt > arr.size:
        return None
    gvas = arr[:cnt].astype(np.uint64, copy=True)
    pt = getattr(tr, "partial_load_gva_per_group", None)
    hit = _hit_tokens(req, worker)
    if hist % sched_tokens and gvas[-1] == 0 and pt and group_id < len(pt) and (hit - 1) // sched_tokens == cnt - 1:
        gvas[-1] = np.uint64(pt[group_id]) if int(pt[group_id]) > 0 else np.uint64(0)
    return gvas


def trim_load_plan(
    reqs: Sequence[Any],
    plans: Sequence[SelectedRequest],
    leased: dict[int, int],
    span: int,
    entries: Sequence[SparseColumnDescriptor],
    worker: Any,
    main_col_masks: dict[int, NDArray[np.bool_]] | None = None,
    *,
    exporter: GvaExporterFn | None = None,
) -> TrimmedPlan | None:
    """Identify exclusive fully-cached history blocks whose ``SPARSE_MAIN`` SDMA load can be omitted."""
    if not entries:
        return None
    gid0, sched_tokens = entries[0].group_id, entries[0].sched_block_tokens
    loads, saves = worker.layer_load_tasks, worker.layer_save_tasks
    if any(e.local_layer >= len(loads) or e.local_layer >= len(saves) for e in entries):
        return None
    if main_col_masks is None:
        recv = worker.kv_recv_thread
        bld = recv.group_builders[gid0] if recv.group_builders else recv.layer_batch_builder
        main_col_masks = build_role_col_masks(bld, entries)

    refs: list[NDArray[np.int64]] = []
    other_grp_blocks: list[NDArray[np.int64]] = []
    req_records: list[tuple[SelectedRequest, NDArray[np.int64], int, NDArray[np.uint64] | None, bool]] = []

    for req, plan in zip(reqs, plans):
        pages = (req.target_token_len + sched_tokens - 1) // sched_tokens
        tbl = _request_group_blocks(req, gid0)
        if tbl is None or pages > tbl.size:
            return None
        blocks = tbl[:pages]
        if np.any(blocks <= 0) or np.any(blocks >= worker.num_blocks):
            return None
        refs.append(np.unique(blocks))
        for gid in range(worker.num_kv_cache_groups):
            if gid != gid0 and (other := _request_group_blocks(req, gid)) is not None and other.size:
                other_grp_blocks.append(other[other > 0])

        cnt = (plan.history_tokens + sched_tokens - 1) // sched_tokens
        gvas = (
            _request_gvas(req, gid0, plan.history_tokens, cnt, sched_tokens, worker)
            if plan.selected and cnt > 0
            else None
        )
        hit_ok = (
            req.load_spec is not None and req.load_spec.can_load and _hit_tokens(req, worker) >= plan.history_tokens
        )
        vllm_cached = int(req.load_spec.vllm_cached_tokens or 0) if req.load_spec is not None else 0
        local_ok = all(e.is_ephemeral_slot for e in entries) or vllm_cached == 0
        tr = getattr(req, "transfer", req)
        off_ok = int(getattr(tr, "load_gva_block_offset", getattr(req, "load_gva_block_offset", 0))) == 0
        took = (
            gvas is not None
            and hit_ok
            and local_ok
            and off_ok
            and all(
                0 < int(g) < MEMCACHE_SSD_HIT_GVA and (le := leased.get(int(g))) is not None and int(le) >= span
                for g in gvas
            )
        )
        req_records.append((plan, blocks, cnt, gvas, took))

    va_by_gva: dict[int, int] = {}
    if exporter is not None:
        cand_gvas_list = [gvas for _, _, _, gvas, took in req_records if took and gvas is not None]
        if cand_gvas_list:
            uniq_gvas = np.unique(np.concatenate(cand_gvas_list))
            uniq_sizes = np.array([int(leased[int(g)]) for g in uniq_gvas], dtype=np.uint64)
            probed = np.asarray(exporter(uniq_gvas, uniq_sizes, span, True))
            if probed.dtype != np.uint64 or probed.shape != uniq_gvas.shape:
                return None
            va_by_gva = {int(g): int(v) for g, v in zip(uniq_gvas, probed)}

    full_ids: list[NDArray[np.int64]] = []
    s_ids: list[NDArray[np.int64]] = []
    s_gvas: list[NDArray[np.uint64]] = []
    sel_reqs: set[str] = set()
    for plan, blocks, cnt, gvas, took in req_records:
        if took and exporter is not None:
            assert gvas is not None
            took = all(va_by_gva.get(int(g), 0) != 0 for g in gvas)
        if took:
            assert gvas is not None
            sel_reqs.add(plan.request_id)
            s_ids.append(blocks[:cnt])
            s_gvas.append(gvas)
        full_ids.append(blocks[cnt - bool(plan.history_tokens % sched_tokens) if took else 0 :])

    if not s_ids:
        return None
    cat_ids = np.concatenate(s_ids)
    ord_i = np.argsort(cat_ids, kind="stable")
    ids_s, gvas_s = cat_ids[ord_i], np.concatenate(s_gvas)[ord_i]
    same_id = ids_s[1:] == ids_s[:-1]
    if np.any(same_id & (gvas_s[1:] != gvas_s[:-1])):
        return None
    unique_mask = np.concatenate(([True], ~same_id))
    sel_ids, sel_gvas = ids_s[unique_mask], gvas_s[unique_mask]

    sh_entries: dict[int, tuple[SharedBlockData, NDArray[np.bool_], NDArray[np.intp], NDArray[np.int64]]] = {}
    layer_sets: list[frozenset[int]] = []
    for entry in entries:
        grp_tasks = [t for t in loads[entry.local_layer] if t.group_id == gid0]
        if not grp_tasks:
            return None
        objs: set[int] = set()
        for t in grp_tasks:
            sh = t.shared_block_data
            sig = None if sh is None else (t.group_id, t.layer_idx_in_group, t.use_key_major_ranges, sh.block_keys)
            if sh is None or sig != (gid0, entry.layer_idx_in_group, False, None) or sh.block_gvas_arr is None:
                return None
            key = id(sh)
            if key not in sh_entries:
                bi, bg = np.asarray(sh.block_ids_arr), np.asarray(sh.block_gvas_arr)
                if bi.ndim != 1 or bg.ndim != 1 or bi.shape != bg.shape:
                    return None
                take = np.isin(bi, sel_ids)
                pgs = bi[take]
                pos = cast(NDArray[np.intp], np.searchsorted(sel_ids, pgs))
                if np.any(bg[take].astype(np.uint64) != sel_gvas[pos]):
                    return None
                sh_entries[key] = (sh, take, pos, pgs)
            objs.add(key)
        layer_sets.append(frozenset(objs))

    for ks in set(layer_sets):
        if not ks or not np.array_equal(np.unique(np.concatenate([sh_entries[k][3] for k in ks])), sel_ids):
            return None

    s_sh = (t.shared_block_data for ts in saves for t in ts if t.group_id == gid0 and t.shared_block_data is not None)
    sv = [np.asarray(sh.block_ids_arr) for sh in s_sh if sh.block_ids_arr is not None]
    saved = np.unique(np.concatenate(sv)) if sv else np.empty(0, dtype=np.int64)
    ref_ids, counts = np.unique(np.concatenate(refs), return_counts=True)
    omitted = ~np.isin(sel_ids, np.concatenate([ref_ids[counts > 1], saved, *other_grp_blocks, *full_ids]))
    if not omitted.any():
        return None

    repls: dict[int, SharedBlockData] = {}
    for oid, (sh, matched, pos, _) in sh_entries.items():
        omitted_mask = np.zeros(matched.shape, dtype=np.bool_)
        omitted_mask[matched] = omitted[pos]
        repls[oid] = (
            replace(
                sh,
                omitted_entries=[
                    *sh.omitted_entries,
                    OmittedColumns(block_mask=omitted_mask, column_mask_by_group_layer=main_col_masks),
                ],
            )
            if omitted_mask.any()
            else sh
        )

    fi, fg = sel_ids[omitted], sel_gvas[omitted]
    va_addrs = np.array([va_by_gva[int(g)] for g in fg], dtype=np.uint64) if exporter is not None else None
    return TrimmedPlan(fi, va_addrs, repls, frozenset(sel_reqs), int(sel_ids.max()) + 1)


def build_trimmed_load_tasks(
    loads: list[list[Any]],
    repls: dict[int, SharedBlockData],
    entries: Sequence[SparseColumnDescriptor],
) -> list[list[Any]]:
    intercepted = {(e.local_layer, e.group_id) for e in entries}
    out: list[list[Any]] = []
    for lid, tasks in enumerate(loads):
        if not any((lid, t.group_id) in intercepted for t in tasks):
            out.append(tasks)
            continue
        new_tasks = []
        for t in tasks:
            if (lid, t.group_id) in intercepted and t.shared_block_data is not None:
                tr = repls.get(id(t.shared_block_data), t.shared_block_data)
                new_tasks.append(t if tr is t.shared_block_data else replace(t, shared_block_data=tr))
            else:
                new_tasks.append(t)
        out.append(new_tasks)
    return out


__all__ = [
    "DEFAULT_MAX_QUERY_RATIO",
    "DEFAULT_MIN_HISTORY_TOKENS",
    "DEFAULT_PAGE_ROWS",
    "MAX_BATCHED_TOKENS",
    "MAX_HISTORY_TOKENS",
    "MAX_REQUESTS",
    "MAX_TABLE_COLUMNS",
    "RING_DEPTH",
    "SelectedKVBudget",
    "SelectedRequest",
    "SelectedWorkspaceSpec",
    "TrimmedPlan",
    "build_trimmed_load_tasks",
    "classify_request",
    "discover_selected_main_entries",
    "load_default_exporter",
    "reserve_selected_kv_workspace",
    "sparse_capable_layer_names",
    "trim_load_plan",
    "valid_max_query_ratio",
    "valid_min_history_tokens",
    "verify_union_layout",
]
