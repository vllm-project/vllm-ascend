# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse ``gather_row``, driven by the CPU.

One row walk (``csrc/attention/gather_row/gather_row_impl.h``) backs both entry
points of the standalone host library ``libgather_row_cpu.so``. The library has a
plain C ABI, is loaded through ctypes and links only libc/libstdc++ (optionally
libgomp), so a CPU-only process can use it without importing torch_npu or
initialising CANN. It follows the Engram host row pack
(``csrc/engram_hixl/native.cpp::engram_pack_rows``).

* :func:`gather_row` - host memory into a **host** hot cache (Engram / host-side
  KV). One ``memcpy`` per row, spread over a worker pool.
* :func:`gather_row_h2d` - host memory into a **device** hot cache. The CPU walks
  the plan and packs its destination runs into pinned staging buffers in
  hot-cache byte order; one contiguous DMA per run lands them, so the
  host-to-device bytes cross PCIe once and no per-row descriptor is paid. The
  transfer runs on a caller-supplied stream, so it can overlap with AI Core
  compute and keep the AI Core free. A plan that needs more runs than
  :data:`_MAX_STAGED_RUNS` raises :class:`GatherNotStaged`.

Contracts:

* ``host`` and ``hot`` must not overlap. Rows are copied with ``memcpy`` and an
  in-place compaction has no defined result in the Triton kernel either; the
  wrapper raises ``ValueError`` for overlapping buffers.
* :func:`gather_row_h2d` needs a dense hot cache
  (``hot_stride_bytes == hot_block * row_bytes``): a padded block stride makes a
  run a strided view, and one DMA would rewrite the inter-block padding.
* ``attention`` receives an index for every walked column. A compact plan
  (``counts``) does not walk ``col >= counts[row]``; the host-to-device path writes
  ``-1`` there so a reused staging buffer cannot leak a previous call's indices.

Semantics follow ``vllm_ascend/ops/triton/hisparse.py::gather_rows_kernel``:

* ``state[row] < 0`` marks a padding row: nothing is copied, and ``attention`` is
  still written as ``-1`` (the Triton attention store sits outside the copy
  branch);
* compact mode (``counts``): only ``col < clamp(counts[row], 0, top_k)`` is
  walked; mask mode (``mask``): only entries with ``mask[row, col] != 0`` are
  copied, and the mask never affects ``attention``;
* ``source < 0``, ``destination < 0`` or ``destination >= hot_rows``: no copy;
* ``source >= host_rows``: the Triton load is masked to zero but the store still
  happens, so the destination row is cleared;
* ``attention``, when requested, receives
  ``destination // hot_block * attention_block + destination % hot_block`` for
  every walked column, or ``-1`` for a padding row or a negative destination.
"""

from __future__ import annotations

import contextlib
import ctypes
from pathlib import Path
from typing import Any

import torch

__all__ = ["GatherNotStaged", "LibraryUnavailable", "configure_library", "gather_row", "gather_row_h2d"]

# Built by the CMake target ``gather_row_cpu`` and installed next to this package.
_LIBRARY_NAME = "libgather_row_cpu.so"
# Set by :func:`configure_library`; None means "the packaged library".
_library_path: Path | None = None

# One DMA descriptor costs ~4 us on the PCIe/SDMA engine (A2 measurement), so a
# plan is only worth staging while the run count stays small.
_MAX_STAGED_RUNS = 32
# Floor for an explicitly requested pack/DMA chunk (see gather_row_h2d).
_MIN_DMA_BYTES = 64 * 1024

# Pinned host memory is neither reclaimable nor cheap to grow, so every buffer
# below is a single growable instance per device, sized to the widest shape that
# device has seen, instead of one buffer set per shape. The staging ring is the
# only one with a hard ceiling: a run wide enough to exceed it gets a shallower
# ring, and the ring is drained before it is replaced.
_STAGE_BUDGET_BYTES = 64 * 1024 * 1024
_STAGE_RING_DEPTH = 4
# A prefill plan is built once per chunk and handed to every layer, so its host
# mirror and run list are reusable. Two entries cover the hand-over between
# chunks; the oldest is dropped when a third plan arrives.
_PLAN_CACHE_ENTRIES = 2

_NATIVE: ctypes.CDLL | None = None
_NATIVE_TRIED = False

# One growable pinned object per (purpose, device): staging ring, plan slab and
# the packed attention buffer.
_STAGE_CACHE: dict[tuple, Any] = {}
# Identity-keyed plan state, bounded by :data:`_PLAN_CACHE_ENTRIES`.
_PLAN_CACHE: dict[tuple, "_PlanState"] = {}


class GatherNotStaged(RuntimeError):
    """This plan cannot be served by CPU-packed DMA runs.

    Raised instead of moving the wrong bytes; the caller keeps the Triton (AIV)
    implementation. Either the plan needs more destination runs than
    :data:`_MAX_STAGED_RUNS` (one DMA descriptor each), or the hot cache is not
    dense enough to move a run with one DMA. A missing or unusable library is
    *not* reported this way - that is a build error.
    """


class LibraryUnavailable(RuntimeError):
    """``libgather_row_cpu.so`` is missing, unloadable or out of date.

    A build problem, not a reason to fall back: the callers that treat the CPU
    path as optional catch it next to :class:`GatherNotStaged`, while anything
    else the library reports (a rejected layout, a failed copy) stays a plain
    error.
    """


def _native_library() -> ctypes.CDLL | None:
    """Load ``libgather_row_cpu.so``, or None when it was not built.

    A library that exists but cannot be loaded - or that predates the entry points
    it must provide - raises ``RuntimeError`` instead of returning None: that is a
    build problem, and silently falling back would hide it.
    """
    global _NATIVE, _NATIVE_TRIED
    if _NATIVE_TRIED:
        return _NATIVE
    path = _library_path or (Path(__file__).resolve().parents[1] / _LIBRARY_NAME)
    if not path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(path))
        _bind_prototypes(lib)
    except (OSError, AttributeError) as exc:
        raise LibraryUnavailable(
            f"{path} is not a usable gather_row library ({exc}); rebuild it with "
            "`pip install -e .` (CMake target gather_row_cpu) or with the g++ line in "
            "csrc/attention/gather_row/README.md"
        ) from exc
    _NATIVE = lib
    _NATIVE_TRIED = True
    return lib


def _bind_prototypes(lib) -> None:
    """Declare the C signatures; the argument order must match native.cpp."""
    ptr, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    lib.gather_row_pack.argtypes = [ptr] * 8 + [i64] * 9 + [i32] * 2 + [i64]
    lib.gather_row_pack.restype = ctypes.c_int
    lib.gather_row_stage.argtypes = [ptr, i64, i64, i64] + [ptr] * 7 + [i64] * 8 + [i32] * 2 + [i64]
    lib.gather_row_stage.restype = ctypes.c_int
    lib.gather_row_stage_work.argtypes = [ptr] * 5 + [i64] * 5 + [ptr, i64, ptr, ptr, i64, ptr, ptr, ptr]
    lib.gather_row_stage_work.restype = ctypes.c_int
    lib.gather_row_pack_work.argtypes = [ptr, i64, i64, ptr, ptr, i64, i64, i64, i64, i64]
    lib.gather_row_pack_work.restype = ctypes.c_int
    lib.gather_row_last_error.restype = ctypes.c_char_p


def configure_library(path: str | Path | None = None) -> None:
    """Load ``libgather_row_cpu.so`` from ``path`` instead of the packaged copy.

    The CPU unit tests use this because the CI CPU job installs with
    ``COMPILE_CUSTOM_KERNELS=0``, which does not build the CMake target; they
    compile ``csrc/attention/gather_row/native.cpp`` themselves and point the
    loader at that file. ``None`` restores the packaged library. Call it before
    the first gather: the handle is cached for the lifetime of the process.
    """
    global _library_path, _NATIVE, _NATIVE_TRIED
    _library_path = None if path is None else Path(path)
    _NATIVE = None
    _NATIVE_TRIED = False


def _library_or_raise():
    lib = _native_library()
    if lib is None:
        raise LibraryUnavailable(
            "gather_row requires libgather_row_cpu.so; build it with `pip install -e .` (CMake target gather_row_cpu)"
        )
    return lib


def _last_error(lib: ctypes.CDLL, fallback: str) -> str:
    message = lib.gather_row_last_error()
    return message.decode() if message else fallback


def _call_error(lib: ctypes.CDLL, rc: int, entry_point: str) -> Exception:
    """Translate a C return code into the exception the caller should see.

    ``-1`` means the arguments or the layout were rejected, i.e. the caller's
    fault; anything else is a library fault. ``-2`` (too many destination runs) is
    turned into :class:`GatherNotStaged` by the caller before reaching here.
    """
    message = _last_error(lib, f"{entry_point} failed: {rc}")
    return ValueError(message) if rc == -1 else RuntimeError(message)


def _thread_count(threads: int | None) -> int:
    """0 means "let the library pick", which is also the default."""
    if threads is None:
        return 0
    if threads < 1:
        raise ValueError("threads must be a positive worker count, or None for the auto ladder")
    return int(threads)


def _check_tensor(
    tensor: torch.Tensor,
    name: str,
    dtypes: tuple[torch.dtype, ...],
    *,
    allowed: set[str],
    numel: int | None = None,
    ndim: int | None = None,
) -> None:
    if tensor.device.type not in allowed:
        raise ValueError(f"gather_row expects {name} on {' or '.join(sorted(allowed))}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"gather_row expects {name} of dtype {dtypes}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"gather_row expects contiguous {name}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"gather_row expects {name} to be {ndim}-D")
    if numel is not None and tensor.numel() != numel:
        raise ValueError(f"gather_row expects {name} to hold {numel} elements, got {tensor.numel()}")


def _check_plan(
    source: torch.Tensor,
    destination: torch.Tensor,
    counts: torch.Tensor | None,
    mask: torch.Tensor | None,
    state: torch.Tensor | None,
    attention: torch.Tensor | None,
    *,
    allowed: set[str],
    attention_device: str,
) -> tuple[int, int]:
    """Validate the slot maps and return ``(rows, top_k)``."""
    for name, tensor in (("source", source), ("destination", destination)):
        _check_tensor(tensor, name, (torch.int32,), allowed=allowed, ndim=2)
    if destination.shape != source.shape:
        raise ValueError("gather_row expects destination to have the shape of source")
    rows, top_k = source.shape
    entries = rows * top_k
    if counts is not None:
        _check_tensor(counts, "counts", (torch.int32,), allowed=allowed, numel=rows)
    if mask is not None:
        _check_tensor(mask, "mask", (torch.uint8, torch.bool), allowed=allowed, numel=entries)
    if state is not None:
        _check_tensor(state, "state", (torch.int32,), allowed=allowed, numel=rows)
    if attention is not None:
        _check_tensor(attention, "attention", (torch.int32,), allowed={attention_device}, numel=entries)
    return rows, top_k


def _check_disjoint(host: torch.Tensor, hot: torch.Tensor) -> None:
    """Reject overlapping source and destination buffers (row copies use memcpy)."""
    host_begin, host_end = host.data_ptr(), host.data_ptr() + host.numel()
    hot_begin, hot_end = hot.data_ptr(), hot.data_ptr() + hot.numel()
    if host_begin < hot_end and hot_begin < host_end:
        raise ValueError("gather_row copies with memcpy: host and hot must not overlap")


def _required_hot_bytes(hot_rows: int, hot_block: int, hot_stride_bytes: int, row_bytes: int) -> int:
    """Smallest hot buffer that can serve every valid destination slot."""
    last = hot_rows - 1
    return (last // hot_block) * hot_stride_bytes + ((last % hot_block) + 1) * row_bytes


def gather_row(
    host: torch.Tensor,
    hot: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    *,
    counts: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    attention: torch.Tensor | None = None,
    host_rows: int | None = None,
    hot_rows: int | None = None,
    row_bytes: int,
    hot_block: int,
    hot_stride_bytes: int,
    attention_block: int = 0,
    threads: int | None = None,
) -> torch.Tensor:
    """Gather host-cache rows into a **host** hot cache (host to host).

    Args:
        host: uint8 host KV cache, ``[host_rows, row_bytes]``.
        hot: uint8 view of the hot cache, updated in place.
        source: int32 ``[rows, top_k]`` source rows in ``host``.
        destination: int32 ``[rows, top_k]`` hot-cache slots.
        counts: int32 ``[rows]`` compact plan (mutually exclusive with ``mask``).
        mask: uint8 or bool ``[rows, top_k]`` copy mask.
        state: int32 ``[rows]``; negative entries mark padding rows.
        attention: int32 ``[rows, top_k]``, receives the packed attention indices.
        host_rows: rows in ``host``; defaults to the first dimension of ``host``.
        hot_rows: rows in the hot cache.
        row_bytes: payload bytes of one row.
        hot_block: physical hot-cache block size, in rows.
        hot_stride_bytes: bytes between the starts of two physical blocks.
        attention_block: attention index stride of one physical block.
        threads: worker count override; None uses the work-size ladder.

    Returns:
        ``hot`` (same storage), for chaining.
    """
    lib = _library_or_raise()
    _check_tensor(host, "host", (torch.uint8,), allowed={"cpu"})
    _check_tensor(hot, "hot", (torch.uint8,), allowed={"cpu"})
    if host_rows is None:
        if host.dim() != 2:
            raise ValueError("host_rows is required when host is not a [rows, row_bytes] view")
        host_rows = host.size(0)
    if hot_rows is None:
        raise ValueError("hot_rows is required")
    if host.numel() < host_rows * row_bytes:
        raise ValueError("host is smaller than host_rows * row_bytes")
    rows, top_k = _check_plan(
        source, destination, counts, mask, state, attention, allowed={"cpu"}, attention_device="cpu"
    )
    if rows == 0:
        return hot
    if attention is not None and attention_block <= 0:
        raise ValueError("attention requires a positive attention_block")
    _check_disjoint(host, hot)

    has_attention = attention is not None
    has_state = state is not None
    rc = lib.gather_row_pack(
        hot.data_ptr(),
        host.data_ptr(),
        source.data_ptr(),
        destination.data_ptr(),
        counts.data_ptr() if counts is not None else None,
        mask.data_ptr() if mask is not None else None,
        state.data_ptr() if state is not None else None,
        attention.data_ptr() if has_attention else None,
        rows,
        top_k,
        host_rows,
        hot_rows,
        row_bytes,
        hot_block,
        hot_stride_bytes,
        attention_block,
        hot.numel(),
        int(has_attention),
        int(has_state),
        _thread_count(threads),
    )
    if rc != 0:
        raise _call_error(lib, rc, "gather_row_pack")
    return hot


def _row_offset(slot: int, hot_block: int, hot_stride_bytes: int, row_bytes: int) -> int:
    return (slot // hot_block) * hot_stride_bytes + (slot % hot_block) * row_bytes


def _stage_span(row_bytes: int, hot_block: int, hot_stride_bytes: int, begin: int, slots: int) -> int:
    """Cache bytes of slots [begin, begin + slots): exactly what one DMA moves."""
    return (
        _row_offset(begin + slots - 1, hot_block, hot_stride_bytes, row_bytes)
        + row_bytes
        - _row_offset(begin, hot_block, hot_stride_bytes, row_bytes)
    )


class _StagingRing:
    """Growable pinned staging buffers, one ring per device.

    The ring is what overlaps pack and DMA: while run N is transferred, run N+1 is
    packed into the next buffer. It grows to the widest run the device has seen
    instead of keeping one ring per run length - a per-length cache pins a fresh
    buffer set for every shape - and its depth shrinks when one buffer would
    exceed the pinned budget, so staging never holds more than
    :data:`_STAGE_BUDGET_BYTES`.
    """

    __slots__ = ("buffers", "cursor")

    def __init__(self, span: int) -> None:
        self.buffers = [self._entry(span) for _ in range(_ring_depth(span))]
        self.cursor = 0

    @staticmethod
    def _entry(span: int) -> list:
        return [torch.empty(span, dtype=torch.uint8, pin_memory=True), torch.npu.Event(), False]

    def reserve(self, span: int) -> None:
        """Size the ring for ``span`` bytes; in-flight copies are drained first."""
        if self.buffers[0][0].numel() >= span:
            return
        # Dropping a buffer a DMA may still be reading is the one thing this cache
        # must not do, so every recorded copy is waited on before the swap.
        for entry in self.buffers:
            if entry[2]:
                entry[1].synchronize()
        self.buffers = [self._entry(span) for _ in range(_ring_depth(span))]
        self.cursor = 0

    def take(self) -> list:
        entry = self.buffers[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.buffers)
        if entry[2]:
            entry[1].synchronize()
        entry[2] = True
        return entry


def _ring_depth(span: int) -> int:
    """Ring depth that keeps ``span`` bytes per buffer inside the pinned budget."""
    if span * _STAGE_RING_DEPTH <= _STAGE_BUDGET_BYTES:
        return _STAGE_RING_DEPTH
    return max(1, _STAGE_BUDGET_BYTES // span)


def _staging_ring(span: int, device: torch.device) -> _StagingRing:
    """The single staging ring of ``device``, grown to ``span`` bytes."""
    key = ("stage", str(device))
    ring = _STAGE_CACHE.get(key)
    if ring is None:
        ring = _StagingRing(span)
        _STAGE_CACHE[key] = ring
    ring.reserve(span)
    return ring


def _plan_slab(size: int, device: torch.device) -> torch.Tensor:
    """Growable pinned byte slab that backs the plan mirror of one device."""
    key = ("plan_slab", str(device))
    slab = _STAGE_CACHE.get(key)
    if slab is None or slab.numel() < size:
        if slab is not None:
            # Cached plan states keep views into the old slab alive, so only the
            # copies that may still be landing need to be waited on.
            torch.npu.current_stream(device).synchronize()
        slab = torch.empty(max(size, 4096), dtype=torch.uint8, pin_memory=True)
        _STAGE_CACHE[key] = slab
    return slab


def _mirror_plan(source, destination, counts, mask, state, device) -> tuple:
    """Pinned host copies of the plan tensors, in one slab and one wait.

    A host plan is walked in place. A device plan is copied into the per-device
    slab: one allocation that grows with the widest plan, instead of one pinned
    tensor per plan shape. The copies stay asynchronous; the caller synchronises
    once for all of them.
    """
    tensors = (source, destination, counts, mask, state)
    if all(t is None or t.device.type == "cpu" for t in tensors):
        return tensors
    sizes = [0 if t is None else t.numel() * t.element_size() for t in tensors]
    slab = _plan_slab(sum(sizes), device)
    mirrored = []
    offset = 0
    for tensor, size in zip(tensors, sizes):
        if tensor is None or tensor.device.type == "cpu":
            mirrored.append(tensor)
            continue
        view = slab[offset : offset + size].view(tensor.dtype).reshape(tensor.shape)
        view.copy_(tensor, non_blocking=True)
        mirrored.append(view)
        offset += size
    return tuple(mirrored)


def _attention_buffer(size: int, device: torch.device) -> list:
    """Pinned staging for the packed attention indices, guarded like a ring entry."""
    key = ("attention_out", str(device))
    entry = _STAGE_CACHE.get(key)
    if entry is None or entry[0].numel() < size:
        if entry is not None and entry[2]:
            entry[1].synchronize()
        entry = [torch.empty(size, dtype=torch.int32, pin_memory=True), torch.npu.Event(), False]
        _STAGE_CACHE[key] = entry
    return entry


class _PlanState:
    """Host mirror and run list of one prefill plan.

    A plan is built once per prefill chunk and handed to every layer of that
    chunk, so the walk over it - the device-to-host mirror, the run probe and the
    (slot, src) pair list - is cached. A hit costs no copy and no stream wait, and
    a rejected plan is cached too, so a plan that falls back to the kernel is
    probed once rather than once per layer.
    """

    __slots__ = ("host", "refs", "runs", "offsets", "pairs", "run_count", "span_max", "staged", "reason")


def _plan_key(source, destination, counts, mask, state, layout) -> tuple:
    """Identity + version of the plan tensors, plus the layout they are read with.

    The entry holds the tensors, so an ``id()`` in the key cannot be a recycled
    address; ``_version`` catches an in-place rewrite of an otherwise identical
    plan. A caller that builds a new plan gets a new key and a rebuild.
    """
    parts = []
    for tensor in (source, destination, counts, mask, state):
        parts.append(None if tensor is None else (id(tensor), tensor._version))
    return tuple(parts) + tuple(layout)


def _plan_state(
    *,
    lib,
    device,
    source,
    destination,
    counts,
    mask,
    state,
    stream,
    rows,
    top_k,
    host_rows,
    hot_rows,
    hot_block,
    row_bytes,
) -> "_PlanState":
    """Cached or freshly built :class:`_PlanState` for this plan."""
    key = _plan_key(
        source, destination, counts, mask, state, (rows, top_k, host_rows, hot_rows, hot_block, row_bytes)
    )
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        _PLAN_CACHE[key] = _PLAN_CACHE.pop(key)  # refresh the LRU order
        return cached

    src_h, dst_h, cnt_h, msk_h, stt_h = _mirror_plan(source, destination, counts, mask, state, device)
    if any(t is not None and t.device.type != "cpu" for t in (source, destination, counts, mask, state)):
        (stream if stream is not None else torch.npu.current_stream(device)).synchronize()

    plan = _PlanState()
    plan.refs = (source, destination, counts, mask, state)
    plan.host = (src_h, dst_h, cnt_h, msk_h, stt_h)
    runs = torch.empty(2 * _MAX_STAGED_RUNS, dtype=torch.int64)
    offsets = torch.empty(hot_rows + 1, dtype=torch.int32)
    cursor = torch.empty(hot_rows + 1, dtype=torch.int32)
    pairs = torch.empty(rows * top_k, dtype=torch.int64)
    run_count = ctypes.c_int64()
    pair_count = ctypes.c_int64()
    rc = lib.gather_row_stage_work(
        src_h.data_ptr(),
        dst_h.data_ptr(),
        cnt_h.data_ptr() if cnt_h is not None else None,
        msk_h.data_ptr() if msk_h is not None else None,
        stt_h.data_ptr() if stt_h is not None else None,
        rows,
        top_k,
        host_rows,
        hot_rows,
        hot_block,
        runs.data_ptr(),
        _MAX_STAGED_RUNS,
        ctypes.byref(run_count),
        pairs.data_ptr(),
        pairs.numel(),
        ctypes.byref(pair_count),
        offsets.data_ptr(),
        cursor.data_ptr(),
    )
    if rc == -2:
        plan.staged = False
        plan.reason = (
            f"plan needs more than {_MAX_STAGED_RUNS} destination runs; one DMA descriptor per run "
            "would dominate the transfer"
        )
        plan.runs = plan.offsets = plan.pairs = None
        plan.run_count = 0
        plan.span_max = 0
    elif rc != 0:
        raise _call_error(lib, rc, "gather_row_stage_work")
    else:
        plan.staged = True
        plan.reason = ""
        plan.runs, plan.offsets, plan.pairs = runs, offsets, pairs
        plan.run_count = int(run_count.value)
        runs_np = runs.numpy()
        widest = 0
        for index in range(plan.run_count):
            widest = max(widest, int(runs_np[2 * index + 1]))
        plan.span_max = widest * row_bytes

    _PLAN_CACHE[key] = plan
    while len(_PLAN_CACHE) > _PLAN_CACHE_ENTRIES:
        _PLAN_CACHE.pop(next(iter(_PLAN_CACHE)))
    return plan


def gather_row_h2d(
    host: torch.Tensor,
    hot: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    *,
    counts: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    attention: torch.Tensor | None = None,
    host_rows: int | None = None,
    hot_rows: int | None = None,
    row_bytes: int,
    hot_block: int,
    hot_stride_bytes: int,
    attention_block: int = 0,
    threads: int | None = None,
    stream: torch.npu.Stream | None = None,
    chunk_bytes: int | None = None,
) -> torch.Tensor:
    """Gather host-cache rows into a **device** hot cache (host to device).

    Same semantics as :func:`gather_row`; only the mover differs. The CPU walks
    the plan and writes the destination run into a pinned staging buffer in
    hot-cache byte order, and one contiguous DMA lands it in ``hot``. The host
    cache does not have to be mapped for the device: the CPU is the only reader.

    The plan's destinations are split into the maximal runs of slots the walk
    writes, and every run becomes one contiguous DMA issued on ``stream``. The pack
    runs on the calling host thread, so the AI Core is free while the transfer is
    in flight; that, and not the link, is the point of this path.

    State is bounded and reused by identity: a plan is walked once and its host
    mirror plus run list are reused for as long as the same tensors, unmodified,
    describe it (a prefill chunk hands one plan to every layer), while the pinned
    staging ring, the mirror slab and the attention buffer are one growable
    instance per device, the ring capped by :data:`_STAGE_BUDGET_BYTES`.

    Args:
        host: uint8 host KV cache, ``[host_rows, row_bytes]`` in host memory.
        hot: uint8 view of the **device** hot cache, updated in place.
        source, destination, counts, mask, state, host_rows, hot_rows, row_bytes,
        hot_block, hot_stride_bytes, attention_block, threads: as in
        :func:`gather_row`. Plan tensors may live on the CPU or on the device. A
        device plan is mirrored to one pinned slab and costs one stream
        synchronisation the first time those tensors are seen; later calls with the
        same, unmodified tensors reuse the mirror and the run list.
        attention: int32 ``[rows, top_k]`` **on the hot device**. Every walked
            column receives an index; compact columns past ``counts[row]`` receive
            ``-1``.
        stream: stream the DMA is issued on. The transfer is *not* synchronised
        before returning, so the caller orders it against the consumer (for
        example ``compute_stream.wait_stream(stream)`` before the attention kernel
        that reads these rows). ``None`` uses the current stream.
        chunk_bytes: opt-in pack/DMA pipelining: split each run into pieces of at
            most this many bytes, so the pack of one piece overlaps the DMA of the
            previous one, at the cost of one descriptor per piece. ``None`` (the
            default) keeps one DMA per run, which measured faster on A2
            (8.4 MB: 0.92 ms versus 1.82 ms at 2 MB pieces), because every piece
            pays another descriptor.

    Returns:
        ``hot`` (same storage), for chaining.

    Raises:
        GatherNotStaged: the plan needs more than :data:`_MAX_STAGED_RUNS` runs
            (each run costs one DMA descriptor, ~4 us on A2), or the hot cache has
            a padded block stride, so one DMA would move the wrong bytes.
        ValueError: the arguments do not describe an H2D gather.
        LibraryUnavailable: ``libgather_row_cpu.so`` is missing or unusable - a
            build problem, not a reason to fall back. Callers that treat this path
            as optional catch it next to :class:`GatherNotStaged`.
    """
    lib = _library_or_raise()
    if hot.device.type != "npu":
        raise ValueError("gather_row_h2d copies into a device hot cache; use gather_row for host memory")
    _check_tensor(hot, "hot", (torch.uint8,), allowed={"npu"})
    _check_tensor(host, "host", (torch.uint8,), allowed={"cpu"})
    # A padded block stride makes a run a strided view: the DMA would also rewrite
    # the inter-block padding with staging bytes. The packed (dense) cache is the
    # production layout.
    if hot_stride_bytes != hot_block * row_bytes:
        raise GatherNotStaged("hot cache must be dense (hot_stride_bytes == hot_block * row_bytes)")
    if host_rows is None:
        if host.dim() != 2:
            raise ValueError("host_rows is required when host is not a [rows, row_bytes] view")
        host_rows = host.size(0)
    if hot_rows is None:
        raise ValueError("hot_rows is required")
    if host.numel() < host_rows * row_bytes:
        raise ValueError("host is smaller than host_rows * row_bytes")
    rows, top_k = _check_plan(
        source, destination, counts, mask, state, attention, allowed={"cpu", "npu"}, attention_device="npu"
    )
    if rows == 0:
        return hot
    if attention is not None and attention_block <= 0:
        raise ValueError("attention requires a positive attention_block")
    # The C walk validates the cache only indirectly (it writes slot offsets), so a
    # short device buffer would surface as a copy_ shape mismatch. Fail early.
    required = _required_hot_bytes(hot_rows, hot_block, hot_stride_bytes, row_bytes)
    if hot.numel() < required:
        raise ValueError(f"hot is smaller than the destination layout: needs {required} bytes, has {hot.numel()}")
    threads = _thread_count(threads)
    # None keeps one DMA per run; an explicit budget opts into pipelining.
    slot_cap: int | None = None
    if chunk_bytes is not None:
        if int(chunk_bytes) < _MIN_DMA_BYTES:
            raise ValueError(f"chunk_bytes must cover at least one DMA descriptor ({_MIN_DMA_BYTES} bytes)")
        slot_cap = max(1, int(chunk_bytes) // row_bytes)

    context = contextlib.nullcontext() if stream is None else torch.npu.stream(stream)
    with context:
        plan = _plan_state(
            lib=lib,
            device=hot.device,
            source=source,
            destination=destination,
            counts=counts,
            mask=mask,
            state=state,
            stream=stream,
            rows=rows,
            top_k=top_k,
            host_rows=host_rows,
            hot_rows=hot_rows,
            hot_block=hot_block,
            row_bytes=row_bytes,
        )
        if not plan.staged:
            raise GatherNotStaged(plan.reason)
        # Resolving the current stream is the most expensive host call here
        # (~40 us on A2) and only the mover needs it, so a caller that already knows
        # the stream passes it and a plan that falls back never pays the lookup.
        dma_stream = stream if stream is not None else torch.npu.current_stream(hot.device)
        src_h, dst_h, cnt_h, msk_h, stt_h = plan.host
        has_state = int(stt_h is not None)

        if attention is not None:
            entry = _attention_buffer(rows * top_k, hot.device)
            att_h, att_event, att_used = entry
            if att_used:
                # The previous call's copy may still be reading these bytes; the
                # event was recorded on the stream that issued it.
                att_event.synchronize()
            # A compact plan does not walk every column and this buffer is reused,
            # so reset it: the columns the walk skips read -1 instead of the slots
            # of a previous call. One short row is enough to need the reset, hence
            # min(): with counts [top_k, 2] every column of the second row past its
            # count is skipped even though the maximum reaches top_k.
            if cnt_h is not None and top_k > 0 and int(cnt_h[:rows].min().item()) < top_k:
                att_h[: rows * top_k].fill_(-1)
            # One pass over the whole plan: every walked column owns an attention
            # index, including the columns no run covers.
            rc = lib.gather_row_stage(
                None,
                0,
                0,
                0,
                host.data_ptr(),
                src_h.data_ptr(),
                dst_h.data_ptr(),
                cnt_h.data_ptr() if cnt_h is not None else None,
                msk_h.data_ptr() if msk_h is not None else None,
                stt_h.data_ptr() if stt_h is not None else None,
                att_h.data_ptr(),
                rows,
                top_k,
                host_rows,
                hot_rows,
                row_bytes,
                hot_block,
                hot_stride_bytes,
                attention_block,
                1,
                has_state,
                threads,
            )
            if rc != 0:
                raise _call_error(lib, rc, "gather_row_stage")
            # The copy runs on `dma_stream` (the stream context above), so it is
            # ordered after the DMA of the cache bytes and the event below guards
            # the buffer against the next call's pack.
            attention.reshape(-1).copy_(att_h[: rows * top_k], non_blocking=True)
            att_event.record(dma_stream)
            entry[2] = True

        # Cut every run into pack/DMA pieces; a piece never crosses a run, so the
        # staging bytes stay contiguous in cache order. Each piece is one pack call
        # over its pair slice and one DMA. The plan state already holds the runs and
        # the numpy views are plain array reads, so a cached plan costs neither a
        # mirror nor a stream wait here.
        runs_np = plan.runs.numpy()
        offsets_np = plan.offsets.numpy()
        items = []
        for index in range(plan.run_count):
            begin = int(runs_np[2 * index])
            slots = int(runs_np[2 * index + 1])
            offset = 0
            while offset < slots:
                take = slots - offset if slot_cap is None else min(slots - offset, slot_cap)
                items.append((begin + offset, take))
                offset += take
        if not items:
            return hot

        # Dense layout was checked above, so a run's cache span is slots * row_bytes
        # and its byte offset is begin * row_bytes.
        ring = _staging_ring(max(plan.span_max, row_bytes), hot.device)
        target = hot.reshape(-1)
        for begin, take in items:
            entry = ring.take()
            buffer, event = entry[0], entry[1]
            span = take * row_bytes
            rc = lib.gather_row_pack_work(
                buffer.data_ptr(),
                span,
                begin,
                host.data_ptr(),
                plan.pairs.data_ptr(),
                int(offsets_np[begin]),
                int(offsets_np[begin + take]),
                host_rows,
                row_bytes,
                threads,
            )
            if rc != 0:
                raise _call_error(lib, rc, "gather_row_pack_work")
            base = begin * row_bytes
            target[base : base + span].copy_(buffer[:span], non_blocking=True)
            event.record(dma_stream)
    return hot
