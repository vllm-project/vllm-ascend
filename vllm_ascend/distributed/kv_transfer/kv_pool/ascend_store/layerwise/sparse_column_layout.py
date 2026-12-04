# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-decoupled column classification and GVA byte-offset descriptors for layerwise AscendStore.

All ``KVCacheSpec`` inspection (``AscendMLAAttentionSpec``, ``AscendSFAIndexerCacheSpec``,
``AscendSlidingWindowMLASpec``, ``MambaSpec``, DeepSeek-V4 C4/C128/SWA, GLM-5/DeepSeek-V3.2 SFA)
lives here inside ``ascend_store/layerwise`` so downstream direct-DDR and sparse-KV executors stay
100% model-agnostic byte-transfer engines.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    SlidingWindowMLASpec,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    get_kv_cache_compression_ratio,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)

DEFAULT_TOPK_WIDTH = 2048
MAX_TOPK_WIDTH = 16384
MAX_COMPONENT_ROW_BYTES = 32768
MAX_INDEXER_PAGE_BYTES = 262144


class SparseColumnRole(str, Enum):  # noqa: UP042
    """Transfer role of each cache entry registered in ``LayerBatchBuilder``."""

    SPARSE_MAIN = "sparse_main"
    SPARSE_INDEXER = "sparse_indexer"
    PASSTHROUGH = "passthrough"


@dataclass(frozen=True)
class SparseImplSpec:
    """Model-agnostic TopK ownership metadata exposed by sparse attention implementations."""

    reuses_prev_topk: bool
    topk_buffer_ptr: int | None = None
    use_index_cache: bool = True
    topk_width: int | None = None


@dataclass(frozen=True)
class SparseColumnDescriptor:
    """Standardized byte-layout descriptor exported by ``layerwise`` per cache entry."""

    role: SparseColumnRole
    layer_name: str
    local_layer: int
    group_id: int
    layer_idx_in_group: int
    caches: tuple[torch.Tensor, ...]
    src_offsets: tuple[int, ...]
    row_bytes: tuple[int, ...]
    dst_block_strides: tuple[int, ...]
    col_indices: tuple[int, ...]
    page_rows: int
    block_scale: int
    tokens_per_row: int
    sched_block_tokens: int
    is_ephemeral_slot: bool

    @property
    def sched_block_rows(self) -> int:
        return self.page_rows * self.block_scale

    @property
    def page_bytes(self) -> tuple[int, ...]:
        return tuple(self.page_rows * rb for rb in self.row_bytes)


def layer_sort_key(name: str) -> tuple[int, str]:
    try:
        return (extract_layer_index(name), name)
    except ValueError:
        return (sys.maxsize, name)


def _is_sparse_indexer_spec(entry_name: str, spec: KVCacheSpec, *, dcp_size: int = 1) -> bool:
    if (
        getattr(spec, "is_draft", False)
        or getattr(spec, "store_on_host", False)
        or (dcp_size > 1 and getattr(spec, "dcp_sharded", False))
    ):
        return False
    if isinstance(spec, AscendSFAIndexerCacheSpec):
        return int(getattr(spec, "sfa_dcp_replicated_indexer_size", 1)) == 1
    if isinstance(spec, AscendMLAAttentionSpec):
        return getattr(spec, "model_version", None) == "deepseek_v4" and ".indexer." in entry_name
    return False


def classify_kv_cache_spec_role(
    entry_name: str,
    spec: KVCacheSpec,
    *,
    phys_layer: int,
    sparse_indexer_phys_layers: frozenset[int],
    dcp_size: int = 1,
) -> SparseColumnRole:
    """Classify a ``KVCacheSpec`` into ``SPARSE_MAIN``, ``SPARSE_INDEXER``, or ``PASSTHROUGH``."""
    if _is_sparse_indexer_spec(entry_name, spec, dcp_size=dcp_size):
        return SparseColumnRole.SPARSE_INDEXER
    if (
        getattr(spec, "is_draft", False)
        or getattr(spec, "store_on_host", False)
        or (dcp_size > 1 and getattr(spec, "dcp_sharded", False))
        or not isinstance(spec, MLAAttentionSpec)
        or isinstance(spec, SlidingWindowMLASpec)
        or getattr(spec, "cache_sparse_sfa_turboquant", False)
        or getattr(spec, "cache_sparse_sfa_hif8", False)
    ):
        return SparseColumnRole.PASSTHROUGH

    ratio = int(get_kv_cache_compression_ratio(spec))
    if ratio == 1 and bool(sparse_indexer_phys_layers):
        return SparseColumnRole.SPARSE_MAIN
    if ratio == 4 and phys_layer in sparse_indexer_phys_layers:
        return SparseColumnRole.SPARSE_MAIN
    return SparseColumnRole.PASSTHROUGH


def _normalize_component_view(cache: torch.Tensor, page_rows: int) -> torch.Tensor:
    if cache.ndim < 2 or cache.shape[1] == page_rows:
        return cache
    if cache.shape[1] <= 0 or cache.shape[1] % page_rows != 0:
        raise ValueError(f"Cache page rows {cache.shape[1]} is not divisible by kernel block size {page_rows}")
    return cache.view(-1, page_rows, *cache.shape[2:])


def _locate_component_columns(
    bld: LayerBatchBuilder,
    layer_idx_in_group: int,
    view: torch.Tensor,
    num_sched_blocks: int,
) -> tuple[int, tuple[int, ...]]:
    base_addrs, block_lens, block_strides, inner_offsets, layer_gva_offset = bld.get_layer_column_geometry(
        layer_idx_in_group
    )
    num_cols = int(base_addrs.shape[0])
    scale = int(view.shape[0]) // num_sched_blocks
    elem_bytes = view.element_size()
    sub_bytes = int(view[0].numel() * elem_bytes)
    sub_stride = int(view.stride(0) * elem_bytes) if view.shape[0] > 1 else sub_bytes
    base_ptr = view.data_ptr()
    matches = np.flatnonzero(base_addrs == base_ptr)
    if matches.size != 1:
        raise ValueError("Cache component base address does not uniquely match LayerBatchBuilder registration")
    m0 = int(matches[0])
    total_len = scale * sub_bytes
    total_stride = scale * sub_stride
    cols: tuple[int, ...]
    if (int(block_lens[m0]), int(block_strides[m0])) == (total_len, total_stride):
        cols = (m0,)
    elif m0 + scale <= num_cols and all(
        (int(base_addrs[m0 + s]), int(block_lens[m0 + s]), int(block_strides[m0 + s]))
        == (base_ptr + s * sub_stride, sub_bytes, total_stride)
        for s in range(scale)
    ):
        cols = tuple(m0 + s for s in range(scale))
    else:
        raise ValueError("Registered LayerBatchBuilder segments differ from cache component geometry")
    src_off = layer_gva_offset + int(inner_offsets[m0])
    return src_off, cols


def discover_layer_sparse_columns(
    worker: Any,
    kv_cache_config: Any,
    *,
    roles: frozenset[SparseColumnRole] | None = None,
    eligible_main_layers: frozenset[str] | set[str] | None = None,
    kernel_block_size_resolver: Callable[[str, int, int], int] | None = None,
    prefer_ephemeral_main: bool = True,
) -> tuple[SparseColumnDescriptor, ...]:
    """Build standardized ``SparseColumnDescriptor`` entries from ``worker`` and ``kv_cache_config``."""
    mode = (
        bool(getattr(worker, "use_layerwise_transfer", False)),
        bool(getattr(worker, "use_block_key_layerwise", False)),
        bool(getattr(worker, "load_async", False)),
        bool(getattr(worker, "use_kvpp", False)),
    )
    topo = (
        int(getattr(worker, "pp_size", 1)),
        int(getattr(worker, "dcp_size", 1)),
        int(getattr(worker, "pcp_size", 1)),
    )
    recv = getattr(worker, "kv_recv_thread", None)
    if mode != (True, False, False, False) or topo != (1, 1, 1) or recv is None or kv_cache_config is None:
        raise ValueError(
            "Direct/sparse column discovery requires synchronous GVA layerwise geometry "
            "(PP=DCP=PCP=1, non-KVPP) and recv thread"
        )

    nb = int(worker.num_blocks)
    if nb <= 0:
        raise ValueError("Direct/sparse column discovery requires positive num_blocks")

    reuse = get_layerwise_reuse_layout(kv_cache_config) or getattr(worker, "_layerwise_reuse_layout", None)
    reused_names = set(reuse.reused_cache_names) if reuse is not None and reuse.has_layer_reuse else set()
    draft_names = (
        set(getattr(kv_cache_config, "dspark_draft_layer_names", ()))
        | set(getattr(kv_cache_config, "dflash_draft_layer_names", ()))
        | (set(reuse.draft_entry_names) if reuse is not None else set())
    )

    mc = getattr(worker, "model_config", None) or getattr(getattr(worker, "vllm_config", None), "model_config", None)
    th_fn = getattr(mc, "get_total_num_hidden_layers", None)
    raw_total = th_fn() if callable(th_fn) else getattr(getattr(mc, "hf_config", None), "num_hidden_layers", None)
    total_target_layers = raw_total if type(raw_total) is int and raw_total > 0 else None

    spec_items: list[tuple[int, str, KVCacheSpec, int]] = []
    indexer_phys: set[int] = set()
    for gid, gspec in enumerate(kv_cache_config.kv_cache_groups):
        if gid not in worker.cacheable_group_ids or getattr(gspec, "is_eagle_group", False):
            continue
        for name, spec in get_group_layer_layouts(gspec).items():
            if name in draft_names or ".mtp." in f".{name}." or name not in worker.kv_caches:
                continue
            phys = int(worker._extract_physical_layer_index(name))
            if total_target_layers is not None and phys >= total_target_layers:
                continue
            spec_items.append((gid, name, spec, phys))
            if _is_sparse_indexer_spec(name, spec):
                indexer_phys.add(phys)

    spec_items.sort(key=lambda item: layer_sort_key(item[1]))
    indexer_phys_frozen = frozenset(indexer_phys)
    wanted = roles or frozenset({SparseColumnRole.SPARSE_MAIN, SparseColumnRole.SPARSE_INDEXER})

    out: list[SparseColumnDescriptor] = []
    for gid, name, spec, phys in spec_items:
        role = classify_kv_cache_spec_role(
            name,
            spec,
            phys_layer=phys,
            sparse_indexer_phys_layers=indexer_phys_frozen,
        )
        if (
            role == SparseColumnRole.SPARSE_MAIN
            and eligible_main_layers is not None
            and name not in eligible_main_layers
        ):
            role = SparseColumnRole.PASSTHROUGH
        if role not in wanted:
            continue

        local_layer = int(worker._global_to_local_layer.get(phys, phys))
        grp_pairs = [pair for pair in worker._groups_for_layerwise_transfer(local_layer) if pair[0] == gid]
        if len(grp_pairs) != 1:
            raise ValueError(f"Layerwise entry {name!r} has ambiguous group transfer mapping {grp_pairs}")
        layer_idx_in_group = int(grp_pairs[0][1])

        bld = recv.group_builders[gid] if recv.group_builders else recv.layer_batch_builder
        sched_tokens = int(worker.grouped_block_size[gid])
        tokens_per_row = int(get_kv_cache_compression_ratio(spec))
        if sched_tokens <= 0 or tokens_per_row <= 0 or sched_tokens % tokens_per_row != 0:
            raise ValueError(
                f"Layerwise entry {name!r} block_size={sched_tokens} incompatible with ratio={tokens_per_row}"
            )
        sched_state_rows = sched_tokens // tokens_per_row

        raw_tuple = worker._as_cache_tuple(worker.kv_caches[name])
        if not 1 <= len(raw_tuple) <= 2:
            raise ValueError(f"Layerwise entry {name!r} requires 1 or 2 cache tensors, got {len(raw_tuple)}")
        if any(c.ndim < 2 for c in raw_tuple):
            raise ValueError(f"Layerwise entry {name!r} cache tensors must have at least 2 dimensions")
        default_page_rows = int(raw_tuple[0].shape[1])
        kern_rows = (
            int(kernel_block_size_resolver(name, default_page_rows, tokens_per_row))
            if kernel_block_size_resolver is not None and role == SparseColumnRole.SPARSE_MAIN
            else default_page_rows
        )
        views = tuple(_normalize_component_view(c, kern_rows) for c in raw_tuple)
        dst_pages = int(views[0].shape[0])
        if dst_pages < nb or dst_pages % nb != 0:
            raise ValueError(f"Layerwise entry {name!r} page count {dst_pages} incompatible with {nb} blocks")
        scale = dst_pages // nb
        if scale * kern_rows != sched_state_rows:
            raise ValueError(
                f"Layerwise entry {name!r} state rows {sched_state_rows} != {scale} * page_rows {kern_rows}"
            )

        src_offs: list[int] = []
        r_bytes: list[int] = []
        d_strides: list[int] = []
        col_indices: list[int] = []
        for v in views:
            if v.shape[0] != dst_pages or v.shape[1] != kern_rows or not v[0].is_contiguous():
                raise ValueError(f"Layerwise entry {name!r} component lacks contiguous intra-page rows")
            eb = v.element_size()
            rb = int(v[0][0].numel() * eb)
            ds = int(v.stride(0) * eb) if dst_pages > 1 else kern_rows * rb
            if not 0 < rb <= MAX_COMPONENT_ROW_BYTES or ds < kern_rows * rb:
                raise ValueError(f"Layerwise entry {name!r} row_bytes={rb} or stride={ds} out of kernel bounds")
            if role == SparseColumnRole.SPARSE_INDEXER and kern_rows * rb > MAX_INDEXER_PAGE_BYTES:
                raise ValueError(
                    f"Layerwise entry {name!r} page_bytes={kern_rows * rb} exceeds {MAX_INDEXER_PAGE_BYTES}"
                )
            so, cols = _locate_component_columns(bld, layer_idx_in_group, v, nb)
            src_offs.append(so)
            r_bytes.append(rb)
            d_strides.append(ds)
            col_indices.extend(cols)
        if len(col_indices) != len(set(col_indices)):
            raise ValueError(f"Layerwise entry {name!r} has overlapping LayerBatchBuilder columns")

        out.append(
            SparseColumnDescriptor(
                role=role,
                layer_name=name,
                local_layer=local_layer,
                group_id=gid,
                layer_idx_in_group=layer_idx_in_group,
                caches=views,
                src_offsets=tuple(src_offs),
                row_bytes=tuple(r_bytes),
                dst_block_strides=tuple(d_strides),
                col_indices=tuple(sorted(col_indices)),
                page_rows=kern_rows,
                block_scale=scale,
                tokens_per_row=tokens_per_row,
                sched_block_tokens=sched_tokens,
                is_ephemeral_slot=name in reused_names,
            )
        )
    if prefer_ephemeral_main and any(e.role == SparseColumnRole.SPARSE_MAIN and e.is_ephemeral_slot for e in out):
        out = [e for e in out if e.role != SparseColumnRole.SPARSE_MAIN or e.is_ephemeral_slot]
    return tuple(out)


def build_role_col_masks(
    bld: LayerBatchBuilder,
    entries: Sequence[SparseColumnDescriptor],
) -> dict[int, NDArray[np.bool_]]:
    """Build ``{layer_idx_in_group: 1D bool mask}`` over ``LayerBatchBuilder`` columns for ``entries``."""
    masks: dict[int, NDArray[np.bool_]] = {}
    for entry in entries:
        lid = entry.layer_idx_in_group
        mask = masks.get(lid)
        if mask is None:
            mask = np.zeros(bld.num_layer_columns(lid), dtype=np.bool_)
            masks[lid] = mask
        mask[list(entry.col_indices)] = True
    return masks


def resolve_sparse_topk_owners(
    static_forward_context: Any,
    target_names: Sequence[str],
    *,
    model_config: Any = None,
    default_topk_width: int = DEFAULT_TOPK_WIDTH,
    max_topk_width: int = MAX_TOPK_WIDTH,
) -> tuple[dict[str, str], int]:
    """Resolve ``(owner_by_layer, max_topk_width)`` across sparse attention layers via ``sparse_kv_spec()``."""
    ctx = static_forward_context or {}
    hf = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
    base_topk = int(getattr(hf, "index_topk", default_topk_width) or default_topk_width)
    kpool = int(getattr(hf, "index_kpool", 1) or 1)
    width = base_topk + max(kpool, 1) - 1

    capable_names: list[str] = []
    spec_by_name: dict[str, SparseImplSpec] = {}
    for name, mod in ctx.items():
        impl = getattr(mod, "impl", None)
        spec_fn = getattr(impl, "sparse_kv_spec", None)
        if callable(spec_fn):
            sp = spec_fn()
            if isinstance(sp, SparseImplSpec):
                capable_names.append(name)
                spec_by_name[name] = sp
    capable_names.sort(key=layer_sort_key)

    target_set = set(target_names)
    if not target_set <= set(capable_names):
        missing = sorted(target_set - set(capable_names))
        raise ValueError(f"Target sparse main layers do not support sparse_kv_spec(): {missing}")

    owners: dict[str, str] = {}
    prev_name: str | None = None
    prev_spec: SparseImplSpec | None = None
    for name in capable_names:
        sp = spec_by_name[name]
        if sp.topk_width is not None:
            if type(sp.topk_width) is not int or not 0 < sp.topk_width <= max_topk_width:
                raise ValueError(f"TopK output width {sp.topk_width!r} on {name!r} is out of bounds")
            width = max(width, sp.topk_width)
        if not sp.reuses_prev_topk:
            prev_name, prev_spec = name, sp
        elif prev_name is None or prev_spec is None:
            raise ValueError(f"Sparse TopK follower {name!r} requires an earlier TopK owner")
        elif sp.topk_buffer_ptr is not None or prev_spec.topk_buffer_ptr is not None:
            if (
                sp.topk_buffer_ptr is None
                or sp.topk_buffer_ptr != prev_spec.topk_buffer_ptr
                or not prev_spec.use_index_cache
            ):
                raise ValueError("Sparse TopK followers must share topk_indices_buffer with the preceding TopK owner")
        if name in target_set:
            assert prev_name is not None
            owners[name] = prev_name

    if not 0 < width <= max_topk_width:
        raise ValueError(f"Sparse TopK output width {width} exceeds kernel limit {max_topk_width}")
    return owners, width


def _safe_resolve(p: Path) -> Path | None:
    try:
        return p.resolve(strict=True)
    except OSError:
        return None


def hybm_candidate_paths(worker: Any = None) -> list[str]:
    """Locate loaded ``libmf_hybm_core.so`` candidate paths from the active MemCache store."""
    if worker is not None:
        if (raw := getattr(getattr(worker, "m_store", None), "store", None)) is None:
            raise RuntimeError("Direct GVA UVA mapping requires an initialized MemcacheBackend store")
        m0 = m if isinstance(m := getattr(type(raw), "__module__", None), str) else ""
        pkg = m0.partition(".")[0]
        if not pkg or pkg == "builtins":
            return []
        refs = {pkg} | {
            vm.partition(".")[0]
            for v in (vars(raw).values() if hasattr(raw, "__dict__") else ())
            if isinstance(vm := getattr(type(v), "__module__", None), str)
        }
        if (m_obj := sys.modules.get(m0)) is not None and hasattr(m_obj, "__dict__"):
            refs |= {val.__name__.partition(".")[0] for val in vars(m_obj).values() if isinstance(val, type(sys))}
        is_hybm = bool(refs & {"memcache_hybrid", "memfabric_hybrid"})
        targets: list[str] = list(
            dict.fromkeys((m0, pkg, *(("memcache_hybrid", "memfabric_hybrid") if is_hybm else ())))
        )
    else:
        is_hybm = True
        targets = ["memcache_hybrid", "memfabric_hybrid"]

    ext_paths: list[str] = []
    search_dirs: list[Path] = []
    loaded = tuple(sys.modules.items())
    idx = 0
    while idx < len(targets):
        target = targets[idx]
        idx += 1
        root = target.partition(".")[0]
        for k, mod in sorted((k, m) for k, m in loaded if k == root or k.startswith(f"{root}.")):
            if not isinstance(f := getattr(mod, "__file__", None), str) or not f:
                continue
            p, rp = Path(f), _safe_resolve(Path(f))
            dirs = (p.parent, *((rp.parent,) if rp is not None else ()))
            if not is_hybm and any(d.name in ("memcache_hybrid", "memfabric_hybrid") for d in dirs):
                is_hybm = True
                for hp in ("memcache_hybrid", "memfabric_hybrid"):
                    if hp not in targets:
                        targets.append(hp)
            if p.suffix in (".so", ".dylib") or ".so." in p.name:
                ext_paths.extend((f, *((str(rp),) if rp is not None else ())))
            if k in (root, target):
                search_dirs.extend(dirs)
    rels = (
        ("lib/libmf_hybm_core.so", "libmf_hybm_core.so", "../memfabric_hybrid/lib/libmf_hybm_core.so")
        if is_hybm
        else ("lib/libmf_hybm_core.so", "libmf_hybm_core.so")
    )
    lib_paths: list[str] = []
    for d in dict.fromkeys(search_dirs):
        for rel in rels:
            candidate = d / rel
            if not rel.startswith(".."):
                lib_paths.append(str(candidate))
            resolved = _safe_resolve(candidate)
            if resolved is not None:
                lib_paths.append(str(resolved))
    sonames = ("libmf_hybm_core.so",) if is_hybm and (ext_paths or lib_paths) else ()
    return list(dict.fromkeys((*ext_paths, *lib_paths, *sonames)))
