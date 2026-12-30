# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the selected Main-KV operators, cache layouts and workspace at startup."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from math import prod
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm_ascend.ascend_config import SelectedKVConfig

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig, KVCacheSpec

MAX_BATCHED_TOKENS = 65536
MAX_REQUESTS = 256
MAX_HISTORY_TOKENS = 1048576

# Sparse attention ownership and Main-KV layout
DEFAULT_TOPK_WIDTH = 2048
MAX_TOPK_WIDTH = 16384
MAX_COMPONENT_ROW_BYTES = 32768
MAX_PAGE_ROWS = 4096
MAX_TABLE_COLUMNS = 16384  # History prefix copied to UB, independent of the full table width.


@dataclass(frozen=True)
class SparseColumnDescriptor:
    """Main-KV byte layout built from the final layerwise reuse layout and ``SelectedLayerBatchBuilder`` geometry."""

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
    sched_block_tokens: int


# Union kernel layout and device workspace
KERNEL_CORES, BITMAP_WORD_BITS, HISTORY_IDS_PER_CORE_TILE = 48, 32, 2048
BITMAP_WORDS_PER_CORE_TILE = HISTORY_IDS_PER_CORE_TILE // BITMAP_WORD_BITS
_UNION_TILE_IDS = KERNEL_CORES * HISTORY_IDS_PER_CORE_TILE
_UNION_TILES = (MAX_HISTORY_TOKENS + _UNION_TILE_IDS - 1) // _UNION_TILE_IDS
BITMAP_INTS = _UNION_TILES * KERNEL_CORES * BITMAP_WORDS_PER_CORE_TILE
PARTIAL_BITMAP_INTS = KERNEL_CORES * BITMAP_INTS
COUNTER_STRIDE = 8
UNION_STATUS_WORDS = KERNEL_CORES * COUNTER_STRIDE
UNION_CAPACITY_ALIGNMENT = 128  # Number of IDs, independent of the cache's physical page size.
SCRATCH_SHAPES = ((PARTIAL_BITMAP_INTS,), (KERNEL_CORES, COUNTER_STRIDE))
EXPECTED_UNION_LAYOUT = (
    KERNEL_CORES,
    BITMAP_WORD_BITS,
    HISTORY_IDS_PER_CORE_TILE,
    BITMAP_WORDS_PER_CORE_TILE,
    COUNTER_STRIDE,
    PARTIAL_BITMAP_INTS,
    UNION_STATUS_WORDS,
    MAX_HISTORY_TOKENS,
    MAX_REQUESTS,
    MAX_BATCHED_TOKENS,
    MAX_TOPK_WIDTH,
    MAX_PAGE_ROWS,
    MAX_COMPONENT_ROW_BYTES,
    MAX_TABLE_COLUMNS,
    UNION_CAPACITY_ALIGNMENT,
)
RING_DEPTH = 2
OBJECT_BASE_BYTES_PER_BLOCK = RING_DEPTH * 8  # One uint64 address per device ring slot.
_INT32_BYTES = 4
_REQUEST_META_FIELDS = 4


_OPS_NAMESPACE = "_C_ascend_selected_kv_v1"
_OP_DISPATCH = (
    ("selected_kv_union_layout", ("CompositeExplicitAutograd",)),
    ("selected_kv_bind_hybm", ("CompositeExplicitAutograd",)),
    ("selected_kv_export_bases", ("CPU", "Meta")),
    ("selected_kv_union_plan", ("PrivateUse1", "Meta")),
    ("selected_kv_inplace_copy", ("PrivateUse1", "Meta")),
)
_LOAD_LOCK = Lock()


def verify_selected_kv_ops(ops: Any) -> None:
    """Reject partial registrations before any workspace or lease can be used."""
    import torch

    for name, keys in _OP_DISPATCH:
        op = f"{_OPS_NAMESPACE}::{name}"
        if not callable(getattr(ops, name, None)):
            raise RuntimeError(f"libselected_kv.so did not register {op}")
        for key in keys:
            if not torch._C._dispatch_has_kernel_for_dispatch_key(op, key):
                raise RuntimeError(f"libselected_kv.so is missing the {key} kernel for {op}")
    if (actual := tuple(ops.selected_kv_union_layout())) != EXPECTED_UNION_LAYOUT:
        raise RuntimeError(
            f"Selected KV union bitmap layout mismatch: Python expected {EXPECTED_UNION_LAYOUT}, C++ built {actual}"
        )


def load_selected_kv_ops() -> Any:
    """Load and verify this package's A3 operators before binding the selected KV runtime."""
    import torch

    from vllm_ascend.device.device_config import check_ascend_device_type
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.SELECTED_KV_PREFILL_OPS):
        raise RuntimeError("Selected KV requires an Atlas A3 build")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError("Selected KV requires an available Atlas A3 NPU")
    check_ascend_device_type()
    package = Path(__file__).resolve().parents[3]
    candidate = package / "libselected_kv.so"
    if not candidate.is_file():
        raise RuntimeError(
            f"Selected KV requires libselected_kv.so in {package}. Rebuild A3 with custom kernels enabled."
        )
    path = str(candidate.resolve())
    # Dispatcher registrations live for the process. Serialize the preflight
    # with dlopen: registering a duplicate schema in a constructor can abort.
    with _LOAD_LOCK:
        ops = getattr(torch.ops, _OPS_NAMESPACE)
        if path not in torch.ops.loaded_libraries:
            if any(hasattr(ops, name) for name, _ in _OP_DISPATCH):
                raise RuntimeError(f"Conflicting {_OPS_NAMESPACE} registrations before loading {path}")
            try:
                torch.ops.load_library(path)
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(f"Failed to load Selected KV operators from {path}: {exc}") from exc
        verify_selected_kv_ops(ops)
        return ops


class SelectedWorkspaceSpec(NamedTuple):
    """Shapes used for both the initial reservation and the final device allocations."""

    union_capacity: int
    max_requests: int
    meta_shape: tuple[int, int]
    scratch_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, int], tuple[int, int]]
    fixed_bytes: int
    topk_width: int
    query_capacity: int

    @classmethod
    def from_config(cls, vllm_config: Any, *, topk_width: int) -> SelectedWorkspaceSpec:
        scheduler = vllm_config.scheduler_config
        return cls.from_bounds(
            scheduler.max_num_batched_tokens,
            scheduler.max_num_seqs,
            vllm_config.model_config.max_model_len,
            topk_width=topk_width,
        )

    @classmethod
    def from_bounds(
        cls,
        q_cap: int,
        max_seqs: int,
        mlen: int = MAX_HISTORY_TOKENS,
        *,
        topk_width: int = DEFAULT_TOPK_WIDTH,
    ) -> SelectedWorkspaceSpec:
        if not 0 < q_cap <= MAX_BATCHED_TOKENS or max_seqs <= 0 or not 0 < topk_width <= MAX_TOPK_WIDTH:
            raise ValueError("Selected KV workspace bounds exceed kernel limits")
        reqs = min(MAX_REQUESTS, max_seqs, q_cap)
        raw = min(max(1, mlen), MAX_HISTORY_TOKENS, topk_width * q_cap)
        align = UNION_CAPACITY_ALIGNMENT
        cap = ((raw + align - 1) // align) * align
        meta_shape = (reqs, _REQUEST_META_FIELDS)
        outs = ((reqs, cap), (reqs, COUNTER_STRIDE))
        fixed = _INT32_BYTES * (sum(map(prod, (*SCRATCH_SHAPES, *outs))) + RING_DEPTH * prod(meta_shape))
        return cls(cap, reqs, meta_shape, SCRATCH_SHAPES, outs, fixed, topk_width, q_cap)


def is_supported_sfa(impl: Any) -> bool:
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    return isinstance(impl, AscendSFAImpl) and not (
        impl.enable_sparse_sfa_turboquant or impl.enable_sparse_sfa_hif8 or impl._is_mtp_layer
    )


def _shared_topk_view(
    buffer: torch.Tensor | None, output_width: int | None = None
) -> tuple[torch.device, int, int, int, int] | None:
    """Compare the int32 rows read by SFA, ignoring singleton head and token strides."""
    import torch

    if (
        not isinstance(buffer, torch.Tensor)
        or buffer.layout != torch.strided
        or buffer.dtype != torch.int32
        or not (buffer.ndim == 2 or (buffer.ndim == 3 and buffer.shape[1] == 1))
        or not buffer.numel()
        or buffer.stride(-1) != 1
    ):
        return None
    rows, width = buffer.shape[0], buffer.shape[-1]
    stride = buffer.stride(0) if rows > 1 else width
    if stride < width or (output_width is not None and width != output_width):
        return None
    ptr = buffer.data_ptr()
    return (buffer.device, ptr, rows, width, stride) if ptr else None


def layer_sort_key(name: str) -> tuple[int, str]:
    from vllm.model_executor.models.utils import extract_layer_index

    try:
        return (extract_layer_index(name), name)
    except ValueError:
        return (sys.maxsize, name)


class _PPTopK(NamedTuple):
    layers: range
    receive: bool
    send: bool
    width: int
    view: tuple[torch.device, int, int, int, int] | None

    def shares(self, buffer: torch.Tensor | None) -> bool:
        return buffer is None if self.view is None else _shared_topk_view(buffer) == self.view


def _resolve_runner_topk(runner: Any, vcfg: Any, *, pool_worker: Any | None) -> tuple[dict[str, str], int]:
    """Resolve TopK owners during reservation and revalidate them after cache registration.

    For ``PP > 1``, validate that this stage's ``[start, end)`` layer slice matches the layerwise worker, its boundary
    send/receive flags match the model, and incoming ``PPTransportDataType.TOPK_INDICES`` transport aliases
    ``model.topk_indices_buffer``.
    """
    ctx = runner.compilation_config.static_forward_context
    pc, mc = vcfg.parallel_config, vcfg.model_config
    profiling = pool_worker is None
    if pc.pipeline_parallel_size == 1:
        return resolve_sparse_topk_owners(ctx, mc, profiling=profiling)

    from vllm_ascend.distributed.pp_transport import pp_util as pp_transport

    model = getattr(getattr(runner, "model", None), "model", None)
    config = getattr(model, "config", None)
    start, end = mc.get_layers_start_end_indices(pc)
    total = mc.get_total_num_hidden_layers()
    if (
        not 0 <= start < end <= total
        or getattr(model, "start_layer", None) != start
        or getattr(model, "end_layer", None) != end
        or getattr(config, "num_hidden_layers", None) != total
    ):
        raise ValueError(f"Selected KV requires a nonempty PP stage matching model layers [{start}, {end})")
    if pool_worker is not None and (
        pool_worker.pp_rank != (pc.rank // pc.tensor_parallel_size) % pc.pipeline_parallel_size
        or (pool_worker.pp_layer_offset, pool_worker.pp_layer_end) != (start, end)
        or pool_worker._get_num_local_layers() != end - start
        or pool_worker._global_to_local_layer != {i: i - start for i in range(start, end)}
    ):
        raise ValueError(f"Selected KV PP stage [{start}, {end}) does not match the layerwise worker")

    receive = pp_transport.pp_stage_requires_topk_indices(config, start)
    send = pp_transport.pp_stage_requires_topk_indices(config, end)
    if (
        getattr(model, "receive_pp_topk_indices", False) is not receive
        or getattr(model, "send_pp_topk_indices", False) is not send
    ):
        raise ValueError("Selected KV PP TopK transport flags do not match the stage boundaries")
    width = getattr(config, "index_topk", None)
    if type(width) is not int or width <= 0 or width != getattr(mc.hf_text_config, "index_topk", None):
        raise ValueError("Selected KV PP TopK width must match the model configuration")
    buffer = getattr(model, "topk_indices_buffer", None)
    view = _shared_topk_view(buffer, width)
    stage = _PPTopK(range(start, end), receive, send, width, view)
    if receive or send:
        # Reservation can precede allocation of the model and transport buffers.
        if not profiling or buffer is not None:
            if view is None or view[2] < vcfg.scheduler_config.max_num_batched_tokens:
                raise ValueError("Selected KV PP TopK buffer must cover the scheduler token capacity and model width")
        intermediate = getattr(runner, "intermediate_tensors", None)
        if receive and (not profiling or intermediate is not None):
            incoming = pp_transport.get_pp_transport_tensors(
                intermediate, pp_transport.PPTransportDataType.TOPK_INDICES
            )
            if len(incoming) != 1 or not stage.shares(incoming[0]):
                raise ValueError("Selected KV PP TopK receive must populate the model's topk_indices_buffer")
    return resolve_sparse_topk_owners(ctx, mc, profiling=profiling, pp_stage=stage)


def resolve_sparse_topk_owners(
    ctx: Any, model_config: Any, *, profiling: bool = False, pp_stage: _PPTopK | None = None
) -> tuple[dict[str, str], int]:
    """Map each SFA layer to the owner whose ``topk_indices_buffer`` supplies its selected token IDs.

    Scanning sparse layers in model order builds Owner -> Follower chains: an owner (``skip_topk=False``) runs the
    Indexer and writes ``topk_indices_buffer`` (even if the owner itself is an independent, non-reused layer), while
    consecutive followers (``skip_topk=True``) must alias that exact int32 ``[T, K]`` / ``[T, 1, K]`` buffer view so
    the runtime can reuse one union plan and overlap follower copies. When ``PP > 1`` starts mid-chain
    (``pp_stage.receive=True``), leading followers have no local writer and instead anchor to the first local SFA
    layer while sharing the stage's received ``topk_indices_buffer``; when ``pp_stage.send=True``, the trailing local
    owner must write that same buffer for downstream transport.
    """
    import torch

    hf = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
    base_topk = int(getattr(hf, "index_topk", None) or DEFAULT_TOPK_WIDTH)
    kpool = int(getattr(hf, "index_kpool", 1) or 1)
    width = base_topk + max(kpool, 1) - 1
    sparse: dict[str, Any] = {
        name: impl
        for name, module in (ctx or {}).items()
        if (impl := getattr(module, "impl", None)) is not None and is_supported_sfa(impl)
    }
    owners: dict[str, str] = {}
    owner: str | None = None
    owner_width: int | None = None
    ordered = sorted(sparse, key=layer_sort_key)
    if pp_stage is not None:
        if [layer_sort_key(name)[0] for name in ordered] != list(pp_stage.layers):
            raise ValueError("Selected KV requires one supported SFA layer per PP stage layer")
        if sparse[ordered[0]].skip_topk != pp_stage.receive:
            raise ValueError("Selected KV PP TopK receive must match the first local SFA layer")

    for name in ordered:
        layer = sparse[name]
        if not layer.skip_topk:
            owner = name
            owner_width = getattr(layer.indexer, "topk_output_width", None)
            if type(owner_width) is not int or owner_width <= 0:
                owner_width = None
            elif owner_width > MAX_TOPK_WIDTH:
                raise ValueError(f"TopK output width {owner_width!r} on {name!r} is out of bounds")
            else:
                width = max(width, owner_width)
        elif owner is None:
            if pp_stage is None:
                raise ValueError(f"Sparse TopK follower {name!r} requires an earlier TopK owner")
            # The leading followers read the received indices. Their first local
            # name identifies the group, so its first selected target builds a
            # fresh union even when the leading layer itself is independent.
            if not pp_stage.shares(layer.topk_indices_buffer):
                raise ValueError(f"Selected KV PP TopK follower {name!r} must share the receive buffer")
            owners[name] = ordered[0]
            continue
        else:
            source = sparse[owner]
            src, dst = source.topk_indices_buffer, layer.topk_indices_buffer
            if not isinstance(src, torch.Tensor) or not isinstance(dst, torch.Tensor):
                shared = profiling and src is dst is None
            elif source.indexer is None or not source.use_index_cache:
                shared = False
            elif profiling:
                shared = src.data_ptr() == dst.data_ptr()
            else:
                view = _shared_topk_view(src, owner_width)
                shared = view is not None and view == _shared_topk_view(dst)
            if not shared:
                raise ValueError(
                    f"Sparse TopK follower {name!r} must share topk_indices_buffer with a writing owner {owner!r} "
                    "using the same non-empty int32 [T, K] or [T, 1, K] view"
                )
        owners[name] = owner

    if pp_stage is not None and pp_stage.send and owner is not None:
        source = sparse[owner]
        if (
            not source.use_index_cache
            or owner_width != pp_stage.width
            or not pp_stage.shares(source.topk_indices_buffer)
        ):
            raise ValueError(f"Selected KV PP TopK owner {owner!r} must write the model's send buffer")

    if not owners:
        raise ValueError("Selected KV requires at least one supported sparse attention layer")
    if not 0 < width <= MAX_TOPK_WIDTH:
        raise ValueError(f"Sparse TopK output width {width} exceeds kernel limit {MAX_TOPK_WIDTH}")
    return owners, width


def _kernel_page_rows(runner: Any) -> dict[str, int]:
    """Resolve per-attention overrides before the cache group's default, once for all layers."""
    sizes = getattr(runner, "kernel_block_sizes", ()) or ()
    by_layer: dict[str, int] = {}
    for groups in getattr(runner, "attn_groups", ()) or ():
        for group in groups:
            rows = getattr(group, "kernel_block_size", None)
            gid = getattr(group, "kv_cache_group_id", -1)
            if rows is None and 0 <= gid < len(sizes):
                rows = sizes[gid]
            if rows is not None:
                for name in getattr(group, "layer_names", ()):
                    by_layer.setdefault(name, rows)
    return by_layer


def _validate_selected_indexers(layers: dict[str, KVCacheLayerConfig], *, require_local: bool = False) -> None:
    """Reject KPool-only history before reserving blocks. Mixed layouts still use normal target discovery."""
    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolSpec
    from vllm_ascend.models.glm5next.cache_config import _is_glm5_next_indexer_spec

    has_kpool = False
    for name, layer in layers.items():
        if layer.is_draft or ".mtp." in f".{name}.":
            continue
        spec = layer.spec
        if _is_sparse_indexer_spec(spec):
            return
        if isinstance(spec, AscendIndexerKPoolSpec) or _is_glm5_next_indexer_spec(spec):
            has_kpool = True
    if has_kpool:
        raise ValueError("selected_kv_config does not support GLM-5.3 (glm5_next) KPool-only indexer history")
    if require_local:
        raise ValueError("Selected KV requires a cacheable SFA indexer on every PP stage")


def reserve_selected_kv_workspace(worker: Any, available_bytes: int) -> int:
    """Reserve whole pool blocks using the cache builder's physical block cost."""
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder

    vcfg, runner = worker.vllm_config, worker.model_runner
    acfg = runner.ascend_config
    if not SelectedKVConfig.is_enabled(acfg):
        return available_bytes
    # Profiled budgets can retain a fractional byte from gpu_memory_utilization.
    available_bytes = int(available_bytes)
    acfg.selected_kv_config.validate_deployment(vcfg, acfg)
    builder = get_kv_cache_config_builder(vcfg)
    layers = worker.get_kv_cache_layer_configs()
    _validate_selected_indexers(layers, require_local=vcfg.parallel_config.pipeline_parallel_size > 1)
    groups = builder.get_kv_cache_groups(vcfg, layers) if layers else []
    if not groups:
        raise ValueError("Selected KV requires non-empty KV cache specs")
    block_bytes = _pool_bytes_per_block_from_builder(builder, vcfg, groups)
    if type(block_bytes) is not int or block_bytes <= 0:
        raise ValueError("Selected KV requires positive KV cache pool bytes per block")

    _, topk_w = _resolve_runner_topk(runner, vcfg, pool_worker=None)
    spec = SelectedWorkspaceSpec.from_config(vcfg, topk_width=topk_w)
    # Carve out whole multiples of block_bytes (leaving Core's sub-block remainder intact) so that
    # retained_blocks * block_bytes + spec.fixed_bytes (union scratch/outputs + RING_DEPTH metadata)
    # + retained_blocks * OBJECT_BASE_BYTES_PER_BLOCK (RING_DEPTH * 8B uint64 device object-base tables)
    # fits within pool_blocks * block_bytes, yielding Core num_blocks == retained_blocks.
    pool_blocks = available_bytes // block_bytes
    retained_blocks = (pool_blocks * block_bytes - spec.fixed_bytes) // (block_bytes + OBJECT_BASE_BYTES_PER_BLOCK)
    if retained_blocks <= 0:
        raise ValueError("Insufficient memory for the Selected KV workspace and one KV cache block")
    reserved_bytes = (pool_blocks - retained_blocks) * block_bytes
    runner._selected_kv_reserved_bytes = reserved_bytes
    return available_bytes - reserved_bytes


def _is_sparse_indexer_spec(spec: KVCacheSpec) -> bool:
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

    return isinstance(spec, AscendSFAIndexerCacheSpec)


def _is_sparse_main(spec: KVCacheSpec) -> bool:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, get_kv_cache_compression_ratio

    return (
        isinstance(spec, MLAAttentionSpec)
        and not isinstance(spec, (SlidingWindowMLASpec, AscendSFAIndexerCacheSpec))
        and get_kv_cache_compression_ratio(spec) == 1
    )


def _main_descriptor(
    kernel_rows: dict[str, int],
    worker: Any,
    gid: int,
    name: str,
    phys: int,
) -> SparseColumnDescriptor:
    from vllm_ascend.attention.sfa_v1 import _view_cache_as_operator_pages

    # Aliased tensors may have the same address but different positions in the
    # GVA object. Only the registered group and layer name identify the columns.
    nb = int(worker.num_blocks)
    local_layer = worker._global_to_local_layer[phys]
    layer_idx_in_group, component_columns = worker._layerwise_columns[gid, name]
    layers = [lid for group, lid in worker._groups_for_layerwise_transfer(local_layer) if group == gid]
    if layers != [layer_idx_in_group]:
        raise ValueError(f"Layerwise entry {name!r} has ambiguous group transfer mapping {layers}")
    bld = worker.kv_recv_thread.group_builders[gid]
    bases, lengths, strides, offsets = bld.get_layer_column_geometry(layer_idx_in_group)
    sched_tokens = int(worker.grouped_block_size[gid])
    raw_tuple = worker._as_cache_tuple(worker.kv_caches[name])
    if not 1 <= len(raw_tuple) <= 2:
        raise ValueError(f"Layerwise entry {name!r} requires 1 or 2 cache tensors, got {len(raw_tuple)}")
    if any(c.ndim < 2 or not c.shape[1] for c in raw_tuple):
        raise ValueError(f"Layerwise entry {name!r} cache tensors require a nonempty page dimension")
    kern_rows = int(kernel_rows.get(name, raw_tuple[0].shape[1]))
    if not 0 < kern_rows <= MAX_PAGE_ROWS:
        raise ValueError(f"Layer {name!r} requires a positive kernel_block_size <= {MAX_PAGE_ROWS}, got {kern_rows}")
    views = tuple(_view_cache_as_operator_pages(c, kern_rows) for c in raw_tuple)
    dst_pages = int(views[0].shape[0])
    if dst_pages < nb or dst_pages % nb != 0:
        raise ValueError(f"Layerwise entry {name!r} page count {dst_pages} incompatible with {nb} blocks")
    scale = dst_pages // nb
    if scale * kern_rows != sched_tokens:
        raise ValueError(f"Layerwise entry {name!r} block_size={sched_tokens} != {scale} * page_rows {kern_rows}")

    src_offs, r_bytes, d_strides, col_indices = [], [], [], []
    for v, cols in zip(views, component_columns, strict=True):
        if v.shape[0] != dst_pages or not v[0].is_contiguous():
            raise ValueError(f"Layerwise entry {name!r} component lacks contiguous intra-page rows")
        eb = v.element_size()
        rb = int(v[0][0].numel() * eb)
        ds = int(v.stride(0) * eb) if dst_pages > 1 else kern_rows * rb
        if not 0 < rb <= MAX_COMPONENT_ROW_BYTES or ds < kern_rows * rb:
            raise ValueError(f"Layerwise entry {name!r} row_bytes={rb} or stride={ds} out of kernel bounds")
        # A single physical page may have any padded outer stride.
        # The kernel only indexes page zero in that case.
        registered_stride = int(v.stride(0) * eb) * scale
        if len(cols) not in (1, scale):
            raise ValueError(f"Registered segments differ from cache component geometry for {name!r}")
        segment_bytes = scale * kern_rows * rb // len(cols)
        if any(
            (bases[col], lengths[col], strides[col]) != (v.data_ptr() + i * ds, segment_bytes, registered_stride)
            for i, col in enumerate(cols)
        ):
            raise ValueError(f"Registered segments differ from cache component geometry for {name!r}")
        src_offs.append(int(offsets[cols.start]))
        r_bytes.append(rb)
        d_strides.append(ds)
        col_indices.extend(cols)

    return SparseColumnDescriptor(
        layer_name=name,
        local_layer=local_layer,
        group_id=gid,
        layer_idx_in_group=layer_idx_in_group,
        caches=views,
        src_offsets=tuple(src_offs),
        row_bytes=tuple(r_bytes),
        dst_block_strides=tuple(d_strides),
        col_indices=tuple(col_indices),
        page_rows=kern_rows,
        block_scale=scale,
        sched_block_tokens=sched_tokens,
    )


def discover_selected_main_entries(
    runner: Any,
    worker: Any,
    kv_cache_config: Any,
) -> tuple[tuple[SparseColumnDescriptor, ...], dict[str, str], int]:
    """Discover main KV columns and their TopK owners. Indexers always use native SDMA."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import layerwise_cache_layout as lcl

    vcfg = runner.vllm_config
    sync_gva = worker.use_layerwise_transfer and not worker.use_block_key_layerwise and not worker.load_async
    if (
        not sync_gva
        or worker.use_kvpp
        or worker.pp_size != vcfg.parallel_config.pipeline_parallel_size
        or (worker.dcp_size, worker.pcp_size) != (1, 1)
        or worker.kv_recv_thread is None
    ):
        raise ValueError("Selected KV requires synchronous GVA layerwise receive (matching PP, DCP=PCP=1, non-KVPP)")

    owners, topk_w = _resolve_runner_topk(runner, vcfg, pool_worker=worker)
    reuse = lcl.get_layerwise_reuse_layout(kv_cache_config)
    if reuse is None or not reuse.has_layer_reuse:
        raise ValueError("Selected KV requires reused SFA main KV layers in the final layerwise layout")

    targets: list[tuple[int, str, int]] = []
    has_indexer = False
    for gid, gspec in enumerate(kv_cache_config.kv_cache_groups):
        if gid not in worker.cacheable_group_ids:
            continue
        if worker.pp_size > 1 and not gspec.layer_names:
            raise ValueError(f"Selected KV PP stage has an empty cacheable group {gid}")
        for name, spec in gspec.kv_cache_specs.items():
            if ".mtp." in f".{name}." or name not in worker.kv_caches:
                continue
            if _is_sparse_indexer_spec(spec):
                # An independent layer can own the TopK buffer used by a reused follower.
                has_indexer = True
            elif name in reuse.reused_cache_names and name in owners and _is_sparse_main(spec):
                targets.append((reuse.cache_layer_indices[name], name, gid))

    if not targets or not has_indexer:
        raise ValueError("Selected KV requires reused SFA main KV layers and a cacheable SFA indexer")
    kernel_rows = _kernel_page_rows(runner)
    entries = tuple(_main_descriptor(kernel_rows, worker, gid, name, phys) for phys, name, gid in sorted(targets))
    return entries, {e.layer_name: owners[e.layer_name] for e in entries}, topk_w
