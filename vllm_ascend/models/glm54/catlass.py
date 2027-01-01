# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer Ascend paged attention for GLM-5.4 FP8 attention."""

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from weakref import ReferenceType, ref

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view, map_c8_physical_indices
from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS, gather_plan_width
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK

_PAGE_SIZE = 128
_KERNEL_HEADS = 64
_MAX_HOST_PAGES = 16385


@lru_cache(maxsize=3)
def load_op(name: str) -> Callable | None:
    """Resolve the optional wheel before selecting the refill path or capturing a graph."""
    try:
        from flashinfer import glm_v5

        # FlashInfer also exposes the Python entry without its optional DSL.
        # Resolve both before a launch can advance HiSparse residency.
        import_module("catlass.tla")
        if name == "mixed_qsfa_gather":
            # The generic dispatcher marks this op NOT_CAPTURABLE. Use the same
            # exported launch as capture_full_miss_graph, without nesting graphs.
            if import_module("flashinfer.config").jit_disabled():
                return None
            kernels = import_module("flashinfer.catlass_dsl.models.glm_v5.mixed_qsfa_gather.kernels")
            return kernels.run_full_miss_fused
        return getattr(glm_v5, name)
    except (ImportError, AttributeError, OSError) as error:
        logger.warning_once("FlashInfer Ascend glm_v5.%s unavailable (%s).", name, error)
        return None


def resident_ops():
    """Resolve both passes before a producer can accept any requests."""
    from vllm_ascend.models.glm54.flashinfer import catlass_available

    if catlass_available():
        qsfa = load_op("quant_sparse_flash_attention")
        csa = load_op("mixed_quant_sparse_flash_mla")
        if qsfa is not None and csa is not None:
            return qsfa, csa
    raise RuntimeError("GLM-5.4 FP8 KV producer requires FlashInfer Ascend CATLASS QSFA and QSMLA CSA")


def resident_attention(op, q, rope, kv, table, logical, query_ends, lengths, scale, *, window=None):
    """Use the complete local request layout, including short prefills and repeated PCP boundaries."""
    # SFA stores cumulative ends. FlashInfer requires a leading zero and uses
    # each rank's visible KV prefix to right-align the local query chunk.
    offsets = F.pad(query_ends.int(), (1, 0))
    lengths = lengths.int().contiguous()
    table = table.int().contiguous()
    indices = logical.int().contiguous()
    query = _pack_query(q, rope)
    if window is None:
        out, _ = op(
            query,
            kv,
            indices,
            table,
            lengths,
            cu_seqlens_q=offsets,
            softmax_scale=scale,
            sparse_mode=3,
            backend="catlass_dsl",
        )
        logger.info_once("GLM-5.4 FlashInfer CATLASS resident QSFA (backend=catlass_dsl)")
    else:
        # Both caches use the same logical positions but different page tables.
        window_kv, window_table = window
        out, _ = op(
            query,
            window_kv,
            kv,
            window_table.int().contiguous(),
            table,
            indices,
            lengths,
            lengths,
            cu_seqlens_q=offsets,
            softmax_scale=scale,
            backend="catlass_dsl",
        )
        logger.info_once("GLM-5.4 FlashInfer CATLASS resident QSMLA CSA (backend=catlass_dsl)")
    return out[:, : q.shape[1]].contiguous()


def _supported_query(q, rope):
    return (
        q.device.type == "npu"
        and q.ndim == 3
        and 0 < q.shape[0] <= 8192
        and q.shape[1] in (8, _KERNEL_HEADS)
        and q.shape[2] == 512
        and q.dtype == torch.bfloat16
        and rope is not None
        and rope.shape == (*q.shape[:2], 64)
        and rope.device == q.device
        and rope.dtype == q.dtype
    )


def _pack_query(q, rope, *, reuse_views=False):
    if (
        reuse_views
        and q.shape[1:] == (_KERNEL_HEADS, 512)
        and rope.shape == (*q.shape[:2], 64)
        and q.dtype == rope.dtype
        and q.stride() == rope.stride() == (_KERNEL_HEADS * 576, 576, 1)
        and rope.storage_offset() == q.storage_offset() + 512
        and q.untyped_storage() is rope.untyped_storage()
    ):
        return q.as_strided((*q.shape[:2], 576), q.stride())
    query = torch.cat((q, rope), dim=-1)
    # TODO: Drop TP8 head padding once the FP8 wheel accepts local head counts.
    # Heads are independent and the projection only consumes the local slice.
    if q.shape[1] != _KERNEL_HEADS:
        query = F.pad(query, (0, 0, 0, _KERNEL_HEADS - q.shape[1]))
    return query


def native_plan(plan, topk):
    rows = plan.shape[0]
    width = topk + HOST_PLAN_BITMAP_WORDS
    return plan.view(-1)[: rows * width].view(rows, width)


def _c8_pages(flat: torch.Tensor, block: int, stride: int) -> torch.Tensor | None:
    """Expose whole CATLASS pages without changing any resolver row IDs."""
    rows = flat.shape[0]
    tail = -rows % _PAGE_SIZE
    if tail:
        # HMA may interleave 128-row blocks at a 576-row stride. With an
        # even block count the last valid row ends halfway through a page.
        # The resolver never addresses the tail. Alias only existing storage
        # in the last stride, preserving the layer's offset and logical size.
        end = flat.storage_offset() + (rows + tail) * C8_ROW_BYTES
        if (
            block != _PAGE_SIZE
            or block + tail > stride
            or rows + tail >= 2**31
            or end * flat.element_size() > flat.untyped_storage().nbytes()
        ):
            logger.warning_once(
                "HiSparse CATLASS cannot expose a complete final page (rows=%d, block=%d, stride=%d). "
                "Using native attention.",
                rows,
                block,
                stride,
            )
            return None
        flat = flat.as_strided((rows + tail, 1, C8_ROW_BYTES), flat.stride())
    return flat.view(-1, _PAGE_SIZE, 1, C8_ROW_BYTES)


class QSFAGather:
    """Fuse the C8 leader's mapped Host reads, Hot writes and first-pass attention."""

    def __init__(self, gather_qsfa_kernel: Callable):
        self.gather_qsfa_kernel = gather_qsfa_kernel
        self._host_cache_ref: ReferenceType[torch.Tensor] | None = None
        self._warmed_row_counts: set[int] = set()
        self._graph_executors: dict[int, Callable] = {}

    def __call__(self, q, rope, cache, slots, plan, host_cache, scale):
        if not _supported_query(q, rope):
            return None
        rows = q.shape[0]
        # The bound Host view carries the registered NPU address, including its layer offset.
        if (
            host_cache.device != q.device
            or host_cache.dtype != torch.float8_e4m3fn
            or host_cache.shape[1:] != (1, C8_ROW_BYTES)
            or not host_cache.is_contiguous()
            or not 0 < host_cache.shape[0] <= _MAX_HOST_PAGES * _PAGE_SIZE
            or host_cache.shape[0] % _PAGE_SIZE
            or cache.device != q.device
            or cache.dtype != host_cache.dtype
            or cache.ndim != 3
            or cache.shape[-1] != C8_ROW_BYTES
            or slots.shape != (rows, GLM54_INDEX_TOPK)
            or plan.shape != (rows, gather_plan_width(GLM54_INDEX_TOPK))
            or slots.device != q.device
        ):
            return None
        # The resolver already mapped the slots across interleaved pages. Preserve
        # the physical gaps and alias the actual allocation for in-place refill.
        flat_cache, block, stride, _ = c8_storage_view(cache)
        pages = _c8_pages(flat_cache, block, stride)
        if pages is None:
            return None
        hot_pages = pages.view(torch.uint8)

        capturing = torch.npu.is_current_stream_capturing()
        if self._host_cache_ref is None or self._host_cache_ref() is not host_cache:
            # Rebinding invalidates the old graphs. Never reuse their warmup state or buffers.
            self._host_cache_ref = ref(host_cache)
            self._warmed_row_counts.clear()
            self._graph_executors.clear()
        if capturing and rows not in self._warmed_row_counts:
            return None

        # Resolver emits the native prefix plus three dense, caller-owned arrays.
        slot_count = rows * GLM54_INDEX_TOPK
        gather_plan = plan.view(-1)[native_plan(plan, GLM54_INDEX_TOPK).numel() :]
        host_indices, device_slots, miss_counts = gather_plan.split((slot_count, slot_count, rows))
        host_indices, device_slots = host_indices.view_as(slots), device_slots.view_as(slots)
        # A fresh, full-width query makes the address-keyed launch miss the eager
        # cache. In particular, TP8 must not borrow the wheel's evictable pad
        # buffer. Query, output and scratch then all come from the graph pool.
        query = _pack_query(q, rope) if capturing else torch.cat((q, rope), dim=-1)
        keepalive: list[object] | None = [] if capturing else None
        out = self.gather_qsfa_kernel(
            query,
            host_cache.data_ptr(),
            host_cache.shape[0],
            hot_pages,
            host_indices,
            device_slots,
            miss_counts=miss_counts,
            softmax_scale=scale,
            sparse_mode=0,
            decode_batch=True,
            keepalive=keepalive,
        )
        if keepalive is None:
            self._warmed_row_counts.add(rows)
        else:
            # Replay needs the compiled kernel after DSL cache eviction. The
            # launch arguments (including DLPack views) are submission-only.
            # Retaining them would pin graph-pool blocks across layers and sizes.
            for item in keepalive:
                if callable(item):
                    self._graph_executors[id(item)] = item
            out = out[:, : q.shape[1]]
        # The DSL caches its output by input addresses. Give each caller independent storage.
        return out.clone(memory_format=torch.contiguous_format)


def _history_pages(q, cache, slots, slots_are_mapped, *, dtype=torch.float8_e4m3fn, fuse_indices=False):
    if (
        cache.device != q.device
        or cache.dtype != dtype
        or cache.ndim != 3
        or cache.shape[-1] != C8_ROW_BYTES
        or slots.device != q.device
        or slots.dtype != torch.int32
        or slots.shape != (q.shape[0], GLM54_INDEX_TOPK)
    ):
        return None
    flat, block, stride, capacity = c8_storage_view(cache)
    kv = _c8_pages(flat, block, stride)
    if kv is None:
        return None
    if not slots_are_mapped:
        slots = map_c8_physical_indices(slots, block, stride, capacity)

    # TODO: Remove this translation when FlashInfer accepts physical row IDs.
    # Each Top-K column owns one virtual page. A negative *index* terminates
    # traversal, so use a negative *page* to skip holes and retain duplicates.
    if fuse_indices and q.device.type == "npu" and slots.is_contiguous() and slots.shape[0] > 0:
        from vllm_ascend.ops.triton.qsfa_page_indices import qsfa_page_indices

        pages, indices = qsfa_page_indices(slots, _PAGE_SIZE)
        return kv, pages, indices
    pages = slots // _PAGE_SIZE
    bases = torch.arange(0, GLM54_INDEX_TOPK * _PAGE_SIZE, _PAGE_SIZE, device=q.device, dtype=torch.int32)
    indices = bases + slots.remainder(_PAGE_SIZE)
    return kv, pages.contiguous(), indices.contiguous()


def try_qsfa(qsfa_kernel, q, rope, cache, slots, slots_are_mapped, scale, *, fuse_indices=False):
    """Run only after residency resolution and refill have completed."""
    if not _supported_query(q, rope):
        return None
    history = _history_pages(q, cache, slots, slots_are_mapped, fuse_indices=fuse_indices)
    if history is None:
        return None
    kv, pages, indices = history
    # The resolver already applied causality and masked graph padding. Each
    # query is a separate one-token request in the synthetic address space.
    lengths = indices.new_full((q.shape[0],), GLM54_INDEX_TOPK * _PAGE_SIZE)
    out, _ = qsfa_kernel(
        _pack_query(q, rope, reuse_views=fuse_indices),
        kv,
        indices,
        pages,
        lengths,
        softmax_scale=scale,
        sparse_mode=0,
        backend="catlass_dsl",
    )
    return out[:, : q.shape[1]].contiguous()


def _prefill_layout(metadata):
    # The staged/resident table already excludes the decode requests.
    first_prefill_request = metadata.num_decodes
    offsets = metadata.query_start_loc[first_prefill_request:] - metadata.num_decode_tokens
    return offsets.int().contiguous(), metadata.seq_lens[first_prefill_request:].int().contiguous()


def _supported_prefill(q, kv, table, logical, lengths):
    return (
        kv.shape[1:] == (_PAGE_SIZE, 1, C8_ROW_BYTES)
        and kv.dtype == torch.float8_e4m3fn
        and kv.is_contiguous()
        and kv.device == table.device == logical.device == q.device
        and logical.shape == (q.shape[0], GLM54_INDEX_TOPK)
        and table.ndim == 2
        and table.shape[0] == lengths.numel()
        and table.numel() > 0
    )


def try_qsfa_prefill(qsfa_kernel, q, rope, kv, table, logical, metadata, scale):
    if not _supported_query(q, rope):
        return None
    offsets, lengths = _prefill_layout(metadata)
    if not _supported_prefill(q, kv, table, logical, lengths):
        return None
    out, _ = qsfa_kernel(
        _pack_query(q, rope),
        kv,
        logical.int().contiguous(),
        table.int().contiguous(),
        lengths,
        cu_seqlens_q=offsets,
        softmax_scale=scale,
        sparse_mode=3,
        backend="catlass_dsl",
    )
    return out[:, : q.shape[1]].contiguous()


def _window_pages(metadata, table, tokens, *, rebase_first_page=False):
    starts, lengths = metadata.query_start_loc, metadata.seq_lens
    requests = metadata.req_id_per_token[:tokens]
    rows = torch.arange(tokens, device=table.device, dtype=torch.int32)
    # Padded graph rows may point past the last request. Keep all indexing
    # in bounds before zeroing those rows, including an entirely idle batch.
    safe_request_ids = requests.clamp(0, lengths.numel() - 1)
    key_lengths = lengths[safe_request_ids]
    positions = (key_lengths - starts[safe_request_ids + 1] + rows).int()
    valid_rows = (rows < starts[-1]) & (requests == safe_request_ids) & (key_lengths > 0) & (positions >= 0)

    # A 128-token causal window spans at most two pages. The caller has
    # already scaled the window table for interleaved physical pages.
    first = positions // _PAGE_SIZE - 1
    if rebase_first_page:
        # Ascend C reads all pages in the visible interval. Start at page zero
        # for short sequences so the visible prefix never points to a hole.
        first = first.clamp_min(0)
    logical = torch.stack((first, first + 1), dim=1)
    physical = table[safe_request_ids[:, None], logical.clamp(0, table.shape[1] - 1)]
    physical.masked_fill_((logical < 0) | (logical >= table.shape[1]) | ~valid_rows[:, None], -1)
    ends = (positions - first * _PAGE_SIZE + 1).masked_fill_(~valid_rows, 0)
    return physical, ends, valid_rows


def _qsmla_prefill(impl, q, rope, logical, metadata, window_kv, table):
    # A staging buffer may have been reused by another layer since Loop1.
    # Acquire this layer's view again, without changing the decode residency.
    history = impl._c8_resident_prefill_view(metadata)
    if history is None:
        history = impl._stage_prefill_pages(metadata)[:2]
    cache, pages = history
    offsets, lengths = _prefill_layout(metadata)
    if not _supported_prefill(q, cache.unsqueeze(2), pages, logical, lengths):
        return None
    # Both banks are indexed in the request's original token coordinates.
    # CSA applies right-aligned causality before reading the 128-token window.
    out, _ = impl._qsmla_csa_op(
        _pack_query(q, rope),
        window_kv,
        cache.unsqueeze(2),
        table[metadata.num_decodes : metadata.num_decodes + lengths.numel()].int().contiguous(),
        pages.int().contiguous(),
        logical.int().contiguous(),
        lengths,
        lengths,
        cu_seqlens_q=offsets,
        softmax_scale=impl.scale,
        backend="catlass_dsl",
    )
    return out[:, : q.shape[1]].contiguous()


def try_qsmla_csa(impl, q, rope, logical, metadata, window_kv, table, window):
    """Attend jointly to the retained Loop1 rows and the current Loop2 window."""
    tokens = q.shape[0]
    if (
        metadata.pcp_partitioned
        or window != _PAGE_SIZE
        or not _supported_query(q, rope)
        or window_kv.shape[1:] != (_PAGE_SIZE, 1, C8_ROW_BYTES)
        or not 0 < window_kv.shape[0] < 2**25
        or window_kv.dtype != torch.float8_e4m3fn
        or window_kv.device != q.device
        or not window_kv.is_contiguous()
        or table.dtype != torch.int32
        or table.device != q.device
        or table.ndim != 2
        or not table.numel()
        or not 0 < metadata.seq_lens.numel() <= table.shape[0]
    ):
        return None
    decode = metadata.num_decode_tokens
    if not 0 <= decode <= tokens or bool(metadata.num_prefills) != (decode < tokens):
        return None
    # Check both paths before launching either part of a mixed batch.
    if decode:
        if impl._loop_decode_kv is None:
            return None
        history = _history_pages(q[:decode], *impl._loop_decode_kv)
        if history is None:
            return None
    if metadata.num_prefills:
        prefill = _qsmla_prefill(impl, q[decode:], rope[decode:], logical[decode:], metadata, window_kv, table)
        if prefill is None or not decode:
            return prefill
    kv, pages, indices = history
    window_pages, ends, valid_rows = _window_pages(metadata, table, decode)
    lengths = valid_rows.int() * (GLM54_INDEX_TOPK * _PAGE_SIZE)
    out, _ = impl._qsmla_csa_op(
        _pack_query(q[:decode], rope[:decode]),
        window_kv,
        kv,
        window_pages,
        pages,
        indices,
        ends,
        lengths,
        softmax_scale=impl.scale,
        backend="catlass_dsl",
    )
    decode_output = out[:, : q.shape[1]].masked_fill(~valid_rows[:, None, None], 0)
    return torch.cat((decode_output, prefill)) if metadata.num_prefills else decode_output
