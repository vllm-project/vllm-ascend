# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer Ascend paged attention for GLM-5.4 FP8 attention."""

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from inspect import signature
from weakref import ReferenceType, ref

import torch
import torch.nn.functional as F
from vllm.logger import logger
from vllm.v1.attention.backends.mla.index_group import get_sparse_mla_index_group_max_rows

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view, map_c8_physical_indices
from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS, gather_plan_width
from vllm_ascend.models.glm54 import flashinfer
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK
from vllm_ascend.ops.catlass.ascend_jit_warmup import AscendCatlassJitKernel

_PAGE_SIZE = 128
_KERNEL_HEADS = 64
_LATENT_DIM = 512
_ROPE_DIM = 64
_MAX_QUERY_ROWS = 8192
_MAX_HOST_PAGES = 16385
_GATHER = "mixed_qsfa_gather"


@lru_cache(maxsize=3)
def load_op(name: str) -> Callable | None:
    """Resolve the optional wheel before selecting the refill path or capturing a graph."""
    if not flashinfer.catlass_available():
        return None
    try:
        from flashinfer import glm_v5

        if name == _GATHER:
            # Use the same launch as capture_full_miss_graph without nesting graphs.
            kernels = import_module(f"{flashinfer.GLM_DSL_MODULE}.{name}.kernels")
            return kernels.run_full_miss_fused
        return getattr(glm_v5, name)
    except (ImportError, AttributeError, OSError) as error:
        logger.warning_once("FlashInfer Ascend glm_v5.%s unavailable (%s).", name, error)
        return None


_PagedKey = tuple[str, tuple[bool, ...]]


class _PagedAttentionWarmup(AscendCatlassJitKernel[_PagedKey]):
    def get_warmup_keys(self, name: str, *, prefill_only: bool = False) -> list[_PagedKey]:
        # QSFA specializes on causality. CSA uses the same program for both phases.
        if name == flashinfer.QSFA:
            modes = (True,) if prefill_only else (False, True)
            return [(name, (causal, False, False, False)) for causal in modes]
        return [(name, (False,))]

    def compile_kernel(self, compile_key: _PagedKey) -> None:
        flashinfer.prepare_paged_attention(*compile_key)


class _GatherWarmup(AscendCatlassJitKernel[int]):
    def get_warmup_keys(self, vllm_config) -> list[int]:
        gather = load_op(_GATHER)
        if gather is None or "compile_only" not in signature(gather).parameters:
            return []
        decode_rows = get_sparse_mla_index_group_max_rows(vllm_config)
        capture_rows = vllm_config.compilation_config.max_cudagraph_capture_size or 0
        limit = min(_MAX_QUERY_ROWS, max(decode_rows, capture_rows))
        cores = torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
        # Single row, single wave, two waves and three or more waves.
        return [rows for rows in (1, 2, cores + 1, 2 * cores + 1) if rows <= limit]

    def compile_kernel(self, compile_key: int) -> None:
        gather = load_op(_GATHER)
        assert gather is not None
        device = torch.npu.current_device()
        q = torch.empty((compile_key, _KERNEL_HEADS, _LATENT_DIM + _ROPE_DIM), dtype=torch.bfloat16, device=device)
        page = torch.empty((1, _PAGE_SIZE, 1, C8_ROW_BYTES), dtype=torch.uint8, device=device)
        indices = torch.empty((compile_key, GLM54_INDEX_TOPK), dtype=torch.int32, device=device)
        # Only the DSL executor is reusable. The actual Host binding still needs
        # an eager launch for each captured row count in QSFAGather.
        gather(
            q,
            page.data_ptr(),
            _PAGE_SIZE,
            page,
            indices,
            indices,
            miss_counts=indices.new_empty((compile_key,)),
            sparse_mode=0,
            decode_batch=True,
            compile_only=True,
        )


_PAGED_WARMUP = _PagedAttentionWarmup()
_GATHER_WARMUP = _GatherWarmup()


def load_attention_ops(*, enable_gather: bool) -> tuple[Callable | None, Callable | None, Callable | None]:
    """Resolve operators once per process and register them for each active runner."""
    qsfa, qsmla = load_op(flashinfer.QSFA), load_op(flashinfer.QSMLA)
    gather = load_op(_GATHER) if enable_gather else None
    if qsfa is not None:
        _PAGED_WARMUP.register_warmup(flashinfer.QSFA)
    if qsmla is not None:
        _PAGED_WARMUP.register_warmup(flashinfer.QSMLA)
    if gather is not None:
        _GATHER_WARMUP.register_warmup()
    return qsfa, qsmla, gather


def resident_ops():
    """Resolve both passes before a producer can accept any requests."""
    qsfa, csa = load_op(flashinfer.QSFA), load_op(flashinfer.QSMLA)
    if qsfa is None or csa is None:
        raise RuntimeError("GLM-5.4 FP8 KV producer requires FlashInfer Ascend CATLASS QSFA and QSMLA CSA")
    _PAGED_WARMUP.register_warmup(flashinfer.QSFA, prefill_only=True)
    _PAGED_WARMUP.register_warmup(flashinfer.QSMLA)
    return qsfa, csa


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
        and 0 < q.shape[0] <= _MAX_QUERY_ROWS
        and q.shape[1] in (8, _KERNEL_HEADS)
        and q.shape[2] == _LATENT_DIM
        and q.dtype == torch.bfloat16
        and rope is not None
        and rope.shape == (*q.shape[:2], _ROPE_DIM)
        and rope.device == q.device
        and rope.dtype == q.dtype
    )


def _pack_query(q, rope):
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
        flat_cache, _, _, _ = c8_storage_view(cache)
        if flat_cache.shape[0] % _PAGE_SIZE:
            return None
        hot_pages = flat_cache.view(torch.uint8).view(-1, _PAGE_SIZE, 1, C8_ROW_BYTES)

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


def _history_pages(q, cache, slots, slots_are_mapped, *, dtype=torch.float8_e4m3fn):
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
    if flat.shape[0] % _PAGE_SIZE:
        return None
    if not slots_are_mapped:
        slots = map_c8_physical_indices(slots, block, stride, capacity)

    # TODO: Remove this translation when FlashInfer accepts physical row IDs.
    # Each Top-K column owns one virtual page. A negative *index* terminates
    # traversal, so use a negative *page* to skip holes and retain duplicates.
    pages = slots // _PAGE_SIZE
    bases = torch.arange(0, GLM54_INDEX_TOPK * _PAGE_SIZE, _PAGE_SIZE, device=q.device, dtype=torch.int32)
    indices = bases + slots.remainder(_PAGE_SIZE)
    return flat.view(-1, _PAGE_SIZE, 1, C8_ROW_BYTES), pages.contiguous(), indices.contiguous()


def try_qsfa(qsfa_kernel, q, rope, cache, slots, slots_are_mapped, scale):
    """Run only after residency resolution and refill have completed."""
    if not _supported_query(q, rope):
        return None
    history = _history_pages(q, cache, slots, slots_are_mapped)
    if history is None:
        return None
    kv, pages, indices = history
    # The resolver already applied causality and masked graph padding. Each
    # query is a separate one-token request in the synthetic address space.
    lengths = indices.new_full((q.shape[0],), GLM54_INDEX_TOPK * _PAGE_SIZE)
    out, _ = qsfa_kernel(
        _pack_query(q, rope),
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
