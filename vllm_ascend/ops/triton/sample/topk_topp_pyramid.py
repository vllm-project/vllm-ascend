# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend NPU fused exact top-k / top-p Triton operator (zero-sort 3-level pyramid).

Avoids full-vocabulary sorting and cooperative grid barriers via a non-cooperative
multi-launch 1D-DMA pipeline safe for NPUGraph/ACLGraph capture (zero CPU sync):
1. Pyramid + stats (grid=(B, splits)): hoisted branch-free 1D streaming pass
   computing level-1 (32-elem) and level-2 (512-elem) group maxima (485
   supergroups at V=248,320 -> fits in 512-elem UB vector), zeroing per-group
   32-bit popped bitmasks, and online FP32 softmax/range stats for fallback-
   eligible rows. Rows with k > TIER_K skip level-1/level-2 writes entirely.
2. Fast exact lazy-pop selection (grid=(B,)): keeps 512-elem level-2 maxima
   resident in UB and pops exact global maxima lazily with dynamic scf.for
   (zero tl.sort). Flat/wide-nucleus top-p-only rows abort immediately via exact
   upper-bound mass checks (zero wasted pops); all-equal rows resolve in O(1)
   with zero fallback scans.
3. Multi-split 256-bin pure-32-bit radix fallback: 1-cycle no-op when all rows
   resolve in fast tier; for splits >= 2 runs parallel 256-bin tl.histogram +
   reduction passes across all AIV cores (pure FP32 linear + int32 bit-shift
   binning, zero int64/division in hot loops, fused sum_exp + top-p pass-0 for
   large-k+p, single-token exact early exit) before a unified exact finalizer
   (with deterministic descending-ID tie-quota location and 1-bit midpoint
   safety fallback for adversarial wide-gap inputs).
4. Write-only mask fill + scatter (grid=(B, splits)): for fast-tier rows, fills
   mask_value write-only (zero HBM reads of logits) and scatters the <= TIER_K
   kept (index, value) pairs within each split's disjoint [lo, hi) range; for
   fallback rows, applies the exact (tau, eq_first_idx) predicate.

Tie-breaking & exactness scope:
- Top-k boundaries preserve the inclusive tie rule (all logits >= tau_k kept).
- Top-p boundaries break equal-logit ties deterministically in descending
  token-ID order (keeping highest token IDs first), matching both stable
  ascending ``torch.sort(descending=False, stable=True)`` + left-masking in
  ``apply_top_k_top_p_pytorch`` and ``torch_npu.npu_top_k_top_p``.
- Outputs are bit-exact against the stable reference on all top-k-only rows,
  all fast-tier rows (<= TIER_K kept), and all fallback rows whose cumulative
  probability at the cutoff is outside FP32 multi-block reduction rounding
  (~1e-6 relative across ~10^5 terms).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import vllm.envs as envs
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_STREAM_BLOCK = 4096
_FALLBACK_BLOCK_LOG2 = 12
_FALLBACK_BLOCK = 1 << _FALLBACK_BLOCK_LOG2
_FALLBACK_BINS = 256
_FALLBACK_MULTI_SPLIT_MIN = 2
_FALLBACK_MULTI_SPLIT_PASSES = 5
_MAX_SPLITS = 32
_TIER_K = 128
_LEVEL1_GROUP = 32
_LEVEL2_GROUP = 512
_MIN_VOCAB_SUPPORTED = 4096
_MAX_VOCAB_SUPPORTED = 1048576  # Up to 2048 supergroups (8 KB UB)
_WORKSPACE_ALIGN_BYTES = 256
_MAX_CACHED_STREAMS = 8


class _PyramidWorkspace(NamedTuple):
    level1: torch.Tensor
    level1_mask: torch.Tensor
    level2: torch.Tensor
    stats_max: torch.Tensor
    stats_sum: torch.Tensor
    stats_min: torch.Tensor
    stats_fin_cnt: torch.Tensor
    state: torch.Tensor
    kept_idx: torch.Tensor
    kept_val: torch.Tensor
    fallback_tau: torch.Tensor
    fallback_eq_first_idx: torch.Tensor
    fb_lo: torch.Tensor
    fb_hi: torch.Tensor
    fb_prev_hi: torch.Tensor
    fb_row_max: torch.Tensor
    fb_target_mass: torch.Tensor
    fb_gt_cnt: torch.Tensor
    fb_gt_mass: torch.Tensor
    fb_ord_k: torch.Tensor
    fb_phase: torch.Tensor
    fb_mode: torch.Tensor
    fb_hist: torch.Tensor
    fb_split_gt_cnt: torch.Tensor
    fb_split_gt_mass: torch.Tensor


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(is_capturing()) if callable(is_capturing) else False


def _current_stream_id(device: torch.device) -> int:
    if device.type != "npu":
        return 0
    npu = getattr(torch, "npu", None)
    if npu is None:
        return 0
    current_stream = getattr(npu, "current_stream", None)
    if not callable(current_stream):
        return 0
    stream = current_stream(device)
    return int(getattr(stream, "npu_stream", 0))


class _PyramidWorkspacePool:
    """Stream-scoped high-water single-slab scratch pool (NPUGraph-safe).

    Packs all scratch tensors into one 256-byte-aligned 1D ``uint8`` slab per
    ``(device, stream_id)`` so steady-state eager decoding performs zero
    per-step allocations while every sliced view stays contiguous and
    256-byte aligned (preserving Triton pointer-alignment specialization).

    Graph-capture safety invariant:
    - During ``torch.npu.is_current_stream_capturing()``, the pool is bypassed
      and a single fresh packed slab is allocated directly from the capturing
      graph's private pool. Captured graphs therefore never alias mutable eager
      slabs (preventing use-after-free if the eager slab later grows) and never
      leak graph-pool memory into eager execution.
    - Keying eager slabs by ``(device, stream_id)`` prevents cross-stream races,
      and FIFO eviction caps residency to at most ``_MAX_CACHED_STREAMS`` slabs;
      call :meth:`clear` to release cached slabs explicitly.
    - Asynchronous lifetime safety: when a cached slab is grown or FIFO-evicted
      while kernels launched on its stream are still in flight, dropping the
      Python reference returns the storage to the PyTorch/torch_npu stream-
      ordered caching allocator (which defers block reuse until all previously
      enqueued kernels on the allocating stream complete), so in-flight kernels
      never observe overwritten scratch memory.
    """

    _slabs: dict[tuple[torch.device, int], torch.Tensor] = {}

    @classmethod
    def acquire(
        cls,
        device: torch.device,
        rows: int,
        groups: int,
        supergroups: int,
        splits: int = _MAX_SPLITS,
    ) -> _PyramidWorkspace:
        hist_splits = max(1, splits)
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
            ((rows, groups), torch.float32),
            ((rows, groups), torch.int32),
            ((rows, supergroups), torch.float32),
            ((rows, _MAX_SPLITS), torch.float32),
            ((rows, _MAX_SPLITS), torch.float32),
            ((rows, _MAX_SPLITS), torch.float32),
            ((rows, _MAX_SPLITS), torch.int32),
            ((rows,), torch.int32),
            ((rows, _TIER_K), torch.int32),
            ((rows, _TIER_K), torch.float32),
            ((rows,), torch.float32),
            ((rows,), torch.int32),
            ((rows,), torch.int32),
            ((rows,), torch.int32),
            ((rows,), torch.int32),
            ((rows,), torch.float32),
            ((rows,), torch.float32),
            ((rows,), torch.int32),
            ((rows,), torch.float32),
            ((rows,), torch.int32),
            ((rows,), torch.int32),
            ((rows,), torch.int32),
            ((rows, hist_splits, _FALLBACK_BINS), torch.int32),
            ((rows, _MAX_SPLITS), torch.int32),
            ((rows, _MAX_SPLITS), torch.float32),
        )
        total_bytes = 0
        layout: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
        for shape, dtype in specs:
            nbytes = math.prod(shape) * dtype.itemsize
            layout.append((total_bytes, nbytes, shape, dtype))
            total_bytes += ((nbytes + _WORKSPACE_ALIGN_BYTES - 1) // _WORKSPACE_ALIGN_BYTES) * _WORKSPACE_ALIGN_BYTES

        if _is_stream_capturing(device):
            slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        else:
            key = (device, _current_stream_id(device))
            cached = cls._slabs.get(key)
            if cached is None or cached.shape[0] < total_bytes:
                cls._slabs.pop(key, None)
                del cached
                if len(cls._slabs) >= _MAX_CACHED_STREAMS:
                    cls._slabs.pop(next(iter(cls._slabs)))
                slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
                cls._slabs[key] = slab
            else:
                slab = cached

        views = [slab[offset : offset + nbytes].view(dtype).reshape(shape) for offset, nbytes, shape, dtype in layout]
        return _PyramidWorkspace(*views)

    @classmethod
    def clear(cls) -> None:
        cls._slabs.clear()


def can_use_topk_topp_pyramid(
    logits: torch.Tensor,
    k: torch.Tensor | None = None,
    p: torch.Tensor | None = None,
) -> bool:
    """Return True if logits/k/p are eligible for the Ascend 3-level pyramid kernel."""
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.TRITON_TOPK_TOPP_PYRAMID):
        return False
    if not (
        logits.device.type == "npu"
        and logits.ndim == 2
        and logits.stride(-1) == 1
        and (logits.shape[0] <= 1 or logits.stride(0) >= logits.shape[-1])
        and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and _MIN_VOCAB_SUPPORTED <= logits.shape[-1] <= _MAX_VOCAB_SUPPORTED
    ):
        return False
    rows = logits.shape[0]
    if k is not None and not (
        k.ndim == 1
        and k.shape[0] == rows
        and k.device == logits.device
        and k.is_contiguous()
        and k.dtype in (torch.int32, torch.int64)
    ):
        return False
    return p is None or (
        p.ndim == 1
        and p.shape[0] == rows
        and p.device == logits.device
        and p.is_contiguous()
        and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


def _compute_splits(rows: int, vocab: int) -> tuple[int, int]:
    init_device_properties_triton()
    num_cores = max(1, get_vectorcore_num())
    max_useful = max(1, triton.cdiv(vocab, _STREAM_BLOCK))
    splits = min(_MAX_SPLITS, max_useful, max(1, triton.cdiv(num_cores, max(1, rows))))
    chunk = triton.cdiv(triton.cdiv(vocab, splits), _STREAM_BLOCK) * _STREAM_BLOCK
    return splits, chunk


@triton.jit
def _f32_to_ordered_i32(x):
    """Map finite/inf FP32 to strictly monotonic signed int32; map NaN to -inf."""
    x_clean = tl.where(x == x, x, -float("inf"))
    x_norm = tl.where(x_clean == 0.0, 0.0, x_clean)
    bits = x_norm.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@triton.jit
def _ordered_i32_to_f32(ord_val):
    bits = tl.where(ord_val < 0, ord_val ^ 0x7FFFFFFF, ord_val)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _compute_shift_i32(lo, hi):
    """Smallest shift in 0..24 with (hi - lo) < (256 << shift) (exact unsigned span)."""
    span = hi.to(tl.int64) - lo.to(tl.int64)
    is_huge = span >= (1 << 31)
    rem = tl.where(is_huge, 0, span).to(tl.int32)
    s = tl.zeros((), dtype=tl.int32)
    c16 = rem >= (256 << 16)
    s += tl.where(c16, 16, 0)
    rem = tl.where(c16, rem >> 16, rem)
    c8 = rem >= (256 << 8)
    s += tl.where(c8, 8, 0)
    rem = tl.where(c8, rem >> 8, rem)
    c4 = rem >= (256 << 4)
    s += tl.where(c4, 4, 0)
    rem = tl.where(c4, rem >> 4, rem)
    c2 = rem >= (256 << 2)
    s += tl.where(c2, 2, 0)
    rem = tl.where(c2, rem >> 2, rem)
    c1 = rem >= (256 << 1)
    s += tl.where(c1, 1, 0)
    rem = tl.where(c1, rem >> 1, rem)
    s += tl.where(rem >= 256, 1, 0)
    return tl.where(is_huge, 24, s)


@triton.jit
def _compute_bin_scheme(lo, hi, force_ordered, is_top_p, is_pass0):
    """Choose between pure-FP32 linear 256-binning and exact int32 bit-shift 256-binning."""
    span = hi.to(tl.int64) - lo.to(tl.int64) + 1
    f_lo = _ordered_i32_to_f32(lo)
    f_hi = _ordered_i32_to_f32(hi)
    diff = f_hi - f_lo
    # Within 1-2 FP32 octaves (span <= 2^23 on narrowed passes, or <= 2^24 for positive range),
    # ordered int32 bit-shift is piecewise-linear AND strictly disjoint (zero neighbor overlap).
    prefer_exact_shift = ((is_pass0 == 0) & (span <= (1 << 23))) | ((lo >= 0) & (hi >= 0) & (span <= (1 << 24)))
    can_linear = (
        (force_ordered == 0)
        & (~prefer_exact_shift)
        & (span > 256)
        & (f_lo > -1.0e30)
        & (f_hi < 1.0e30)
        & (diff > 1.0e-5)
        & (diff < 1.0e30)
    )
    use_tail_bin0 = can_linear & (is_top_p != 0) & (is_pass0 != 0) & (diff > 20.0)
    # mode: 0 = exact int32 bit-shift, 1 = linear [f_lo, f_hi] (256 bins),
    #       2 = tail-bin0 + linear [f_hi-20, f_hi] (255 bins)
    mode = tl.where(use_tail_bin0, 2, tl.where(can_linear, 1, 0))
    range_lo = tl.where(use_tail_bin0, f_hi - 20.0, f_lo)
    safe_diff = tl.where(diff > 1.0e-5, diff, 1.0)
    inv_step = tl.where(use_tail_bin0, 255.0 / 20.0, 256.0 / safe_diff)
    step_f = tl.where(use_tail_bin0, 20.0 / 255.0, safe_diff / 256.0)
    shift = _compute_shift_i32(lo, hi)
    return mode, f_lo, f_hi, range_lo, inv_step, step_f, shift


@triton.jit
def _bin_edges_256(lo, hi, mode, range_lo, step_f, shift, bins):
    """Compute monotonic [edge_lo, edge_hi] (ordered int32) for all 256 bins."""
    lo_64 = lo.to(tl.int64)
    hi_64 = hi.to(tl.int64)
    bins_64 = bins.to(tl.int64)
    bins_f = bins.to(tl.float32)

    # Mode 0: exact power-of-2 bit-shift (shift==24 uses sign-flipped top byte; shift<24 offsets from lo)
    step_64 = tl.full((), 1, dtype=tl.int64) << shift.to(tl.int64)
    s24_lo = (bins_64 << 24) - (1 << 31)
    s24_hi = ((bins_64 + 1) << 24) - 1 - (1 << 31)
    off_lo = lo_64 + bins_64 * step_64
    off_hi = lo_64 + (bins_64 + 1) * step_64 - 1
    e_lo_0 = tl.maximum(lo_64, tl.minimum(hi_64, tl.where(shift == 24, s24_lo, off_lo))).to(tl.int32)
    e_hi_0 = tl.maximum(lo_64, tl.minimum(hi_64, tl.where(shift == 24, s24_hi, off_hi))).to(tl.int32)

    # Mode 1: linear [range_lo, f_hi] with tight 0.002-bin FP32 rounding margin (zero +-1 bin bloat)
    v_lo_1 = range_lo + tl.maximum(bins_f - 0.002, 0.0) * step_f
    v_hi_1 = range_lo + tl.minimum(bins_f + 1.002, 256.0) * step_f
    e_lo_1 = tl.where(bins == 0, lo, tl.maximum(lo, tl.minimum(hi, _f32_to_ordered_i32(v_lo_1))))
    e_hi_1 = tl.where(bins == 255, hi, tl.maximum(lo, tl.minimum(hi, _f32_to_ordered_i32(v_hi_1))))

    # Mode 2: bin 0 = [lo, ord(range_lo)], bins 1..255 = linear [range_lo, f_hi]
    v_lo_2 = range_lo + tl.maximum(bins_f - 1.002, -0.002) * step_f
    v_hi_2 = range_lo + tl.minimum(bins_f + 0.002, 255.0) * step_f
    ord_rlo = tl.maximum(lo, tl.minimum(hi, _f32_to_ordered_i32(range_lo)))
    e_lo_2 = tl.where(bins == 0, lo, tl.maximum(lo, tl.minimum(hi, _f32_to_ordered_i32(v_lo_2))))
    e_hi_2 = tl.where(
        bins == 0,
        ord_rlo,
        tl.where(bins == 255, hi, tl.maximum(lo, tl.minimum(hi, _f32_to_ordered_i32(v_hi_2)))),
    )

    edge_lo = tl.where(mode == 2, e_lo_2, tl.where(mode == 1, e_lo_1, e_lo_0))
    edge_hi = tl.where(mode == 2, e_hi_2, tl.where(mode == 1, e_hi_1, e_hi_0))
    edge_hi = tl.maximum(edge_lo, edge_hi)
    return edge_lo, edge_hi


@triton.jit
def _narrow_interval_256(
    hist,
    lo,
    hi,
    mode,
    range_lo,
    step_f,
    shift,
    phase,
    k,
    row_max,
    target_mass,
    gt_cnt,
    gt_mass,
):
    """Reduce 256-bin histogram -> (new_lo, new_hi, next_force_ordered, done_mode, done_tau_ord).

    done_mode:
      0 -> not yet resolved (continue narrowing [new_lo, new_hi])
      1 -> exact keep-all-at-tau resolved (tau = done_tau_ord, eq_first_idx = 0)
      2 -> exact drop-all-at-tau resolved (tau = done_tau_ord, eq_first_idx = vocab)
    """
    bins = tl.arange(0, 256)
    edge_lo, edge_hi = _bin_edges_256(lo, hi, mode, range_lo, step_f, shift, bins)

    nonempty = hist > 0
    has_any = tl.sum(nonempty.to(tl.int32), axis=0) > 0
    min_ne = tl.min(tl.where(nonempty, bins, 255), axis=0)

    if phase == 0:
        total_in = tl.sum(hist, axis=0)
        suffix_ge = total_in - (tl.cumsum(hist, axis=0) - hist)
        ok = nonempty & ((gt_cnt + suffix_ge) >= k)
        win_b = tl.max(tl.where(ok, bins, -1), axis=0)
        win_b = tl.where(win_b < 0, min_ne, win_b)
        b_low = win_b
        b_high = win_b
    else:
        f_elo = _ordered_i32_to_f32(edge_lo)
        f_ehi = _ordered_i32_to_f32(edge_hi)
        w_lo = tl.where(f_elo > -float("inf"), tl.exp(f_elo - row_max), 0.0)
        w_hi = tl.where(f_ehi > -float("inf"), tl.exp(f_ehi - row_max), 0.0)
        hist_f = hist.to(tl.float32)
        mass_lo = hist_f * w_lo
        mass_hi = hist_f * w_hi
        tot_lo = tl.sum(mass_lo, axis=0)
        tot_hi = tl.sum(mass_hi, axis=0)
        suf_lo = tot_lo - (tl.cumsum(mass_lo, axis=0) - mass_lo)
        suf_hi = tot_hi - (tl.cumsum(mass_hi, axis=0) - mass_hi)

        ok_hi = nonempty & ((gt_mass + suf_hi) >= target_mass)
        b_high_raw = tl.max(tl.where(ok_hi, bins, -1), axis=0)
        b_high_raw = tl.where(b_high_raw < 0, min_ne, b_high_raw)
        ok_lo = nonempty & ((gt_mass + suf_lo) >= target_mass)
        b_low_raw = tl.max(tl.where(ok_lo, bins, -1), axis=0)
        b_low_raw = tl.where(b_low_raw < 0, min_ne, b_low_raw)
        b_low = tl.minimum(b_low_raw, b_high_raw)
        b_high = b_high_raw

    new_lo = tl.sum(tl.where(bins == b_low, edge_lo, 0), axis=0)
    new_hi = tl.sum(tl.where(bins == b_high, edge_hi, 0), axis=0)
    new_lo = tl.where(has_any, tl.maximum(lo, tl.minimum(hi, new_lo)), lo)
    new_hi = tl.where(has_any, tl.maximum(new_lo, tl.minimum(hi, new_hi)), hi)

    old_span = hi.to(tl.int64) - lo.to(tl.int64) + 1
    new_span = new_hi.to(tl.int64) - new_lo.to(tl.int64) + 1
    next_force_ordered = tl.where((mode != 0) & (new_span * 4 >= old_span), 1, 0)

    # Check exact single-token or 1-ULP early exit (avoids redundant final passes & gt/eq scans).
    win_cnt = tl.sum(tl.where(bins == b_low, hist, 0), axis=0)
    prev_cnt = tl.sum(tl.where(bins == (b_low - 1), hist, 0), axis=0)
    next_cnt = tl.sum(tl.where(bins == (b_low + 1), hist, 0), axis=0)
    isolated_bin = (mode == 0) | (((b_low == 0) | (prev_cnt == 0)) & ((b_low == 255) | (next_cnt == 0)))
    single_exact = has_any & (b_low == b_high) & (win_cnt == 1) & isolated_bin

    done_mode = tl.zeros((), dtype=tl.int32)
    done_tau_ord = new_lo

    if phase == 0:
        if has_any & (single_exact | (new_lo == new_hi)):
            done_mode = tl.full((), 1, dtype=tl.int32)
    else:
        if single_exact:
            already_met = (gt_cnt > 0) & (gt_mass >= target_mass)
            done_mode = tl.where(already_met, 2, 1)
            done_tau_ord = tl.where(already_met, new_hi, new_lo)
        elif has_any & (new_lo == new_hi) & (mode == 0) & (shift == 0):
            # Exact single-ULP bin: hist[b_low] == exact eq_count, higher bins == exact gt band.
            f_elo_s = _ordered_i32_to_f32(edge_lo)
            w_s = tl.where(f_elo_s > -float("inf"), tl.exp(f_elo_s - row_max), 0.0)
            above_mask = bins > b_low
            strict_gt_cnt = gt_cnt + tl.sum(tl.where(above_mask, hist, 0), axis=0)
            strict_gt_mass = gt_mass + tl.sum(tl.where(above_mask, hist.to(tl.float32) * w_s, 0.0), axis=0)
            tau_w = tl.sum(tl.where(bins == b_low, w_s, 0.0), axis=0)
            rem_m = target_mass - strict_gt_mass
            safe_tw = tl.where(tau_w > 0.0, tau_w, 1.0)
            raw_q = tl.where((tau_w > 0.0) & (rem_m > 0.0), rem_m / safe_tw, 0.0)
            clamped_q = tl.minimum(raw_q, win_cnt.to(tl.float32))
            q_fl = clamped_q.to(tl.int32)
            eq_q = q_fl + (q_fl.to(tl.float32) < clamped_q).to(tl.int32)
            min_k = tl.where(strict_gt_cnt == 0, 1, 0)
            eq_q = tl.minimum(tl.maximum(eq_q, min_k), win_cnt)
            done_mode = tl.where(eq_q <= 0, 2, tl.where(eq_q >= win_cnt, 1, 0))

    return new_lo, new_hi, next_force_ordered, done_mode, done_tau_ord


@triton.jit(do_not_specialize=["stride", "vocab", "chunk", "groups", "supergroups", "splits"])
def _pyramid_stats_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    level1_ptr,
    level1_mask_ptr,
    level2_ptr,
    stats_max_ptr,
    stats_sum_ptr,
    stats_min_ptr,
    stats_fin_cnt_ptr,
    stride,
    vocab,
    chunk,
    groups,
    supergroups,
    splits,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    TIER_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0
    if (k >= vocab) & (p >= 1.0):
        return

    row_ptr = logits_ptr + row * stride
    l1_row = level1_ptr + row * groups
    l1m_row = level1_mask_ptr + row * groups
    l2_row = level2_ptr + row * supergroups

    k_eff = tl.where(k < 1, 1, k)
    top_k_big = (k_eff < vocab) & (k_eff > TIER_K)
    need_sum = (p < 1.0) & (k_eff >= vocab)

    lo = split * chunk
    hi = tl.minimum(lo + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    g1_offs = tl.arange(0, BLOCK // 32)
    g2_offs = tl.arange(0, BLOCK // 512)
    zero_i32 = tl.zeros([BLOCK // 32], dtype=tl.int32)

    if top_k_big:
        # k > TIER_K: skip pyramid writes completely; vector-accumulate max/min/fin_cnt
        # and reduce horizontally only once after the loop (3 reductions instead of 3*N_blocks).
        v_max = tl.full([BLOCK], -float("inf"), dtype=tl.float32)
        v_min = tl.full([BLOCK], float("inf"), dtype=tl.float32)
        v_fin = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            in_v = idx < vocab
            x_raw = tl.load(row_ptr + idx, mask=in_v, other=-float("inf")).to(tl.float32)
            x = tl.where(x_raw == x_raw, x_raw, -float("inf"))
            is_fin = in_v & (x > -float("inf"))
            v_max = tl.maximum(v_max, x)
            v_min = tl.minimum(v_min, tl.where(is_fin, x, float("inf")))
            v_fin += is_fin.to(tl.int32)
        st_idx = row * MAX_SPLITS + split
        tl.store(stats_max_ptr + st_idx, tl.max(v_max, axis=0))
        tl.store(stats_min_ptr + st_idx, tl.min(v_min, axis=0))
        tl.store(stats_fin_cnt_ptr + st_idx, tl.sum(v_fin, axis=0))
    elif need_sum:
        # top-p only: build pyramid + online softmax + vector-accumulated range stats.
        s_max = -float("inf")
        s_sum = 0.0
        v_min = tl.full([BLOCK], float("inf"), dtype=tl.float32)
        v_fin = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            in_v = idx < vocab
            x_raw = tl.load(row_ptr + idx, mask=in_v, other=-float("inf")).to(tl.float32)
            x = tl.where(x_raw == x_raw, x_raw, -float("inf"))

            g1 = tl.max(tl.reshape(x, [BLOCK // 32, 32]), axis=1)
            g1_idx = start // 32 + g1_offs
            g1_mask = g1_idx < groups
            tl.store(l1_row + g1_idx, g1, mask=g1_mask)
            tl.store(l1m_row + g1_idx, zero_i32, mask=g1_mask)

            g2 = tl.max(tl.reshape(g1, [BLOCK // 512, 16]), axis=1)
            g2_idx = start // 512 + g2_offs
            tl.store(l2_row + g2_idx, g2, mask=g2_idx < supergroups)

            blk_max = tl.max(g2, axis=0)
            is_fin = in_v & (x > -float("inf"))
            v_fin += is_fin.to(tl.int32)
            v_min = tl.minimum(v_min, tl.where(is_fin, x, float("inf")))
            new_max = tl.maximum(s_max, blk_max)
            safe_new = tl.where(new_max == -float("inf"), 0.0, new_max)
            rescale = tl.where(s_max == -float("inf"), 0.0, tl.exp(s_max - safe_new))
            blk_exp = tl.where(is_fin, tl.exp(x - safe_new), 0.0)
            s_sum = s_sum * rescale + tl.sum(blk_exp, axis=0)
            s_max = new_max
        st_idx = row * MAX_SPLITS + split
        tl.store(stats_max_ptr + st_idx, s_max)
        tl.store(stats_min_ptr + st_idx, tl.min(v_min, axis=0))
        tl.store(stats_fin_cnt_ptr + st_idx, tl.sum(v_fin, axis=0))
        tl.store(stats_sum_ptr + st_idx, s_sum)
    else:
        # Fast tier k <= TIER_K: ultra-tight branch-free pyramid build only.
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            x_raw = tl.load(row_ptr + idx, mask=idx < vocab, other=-float("inf")).to(tl.float32)
            x = tl.where(x_raw == x_raw, x_raw, -float("inf"))

            g1 = tl.max(tl.reshape(x, [BLOCK // 32, 32]), axis=1)
            g1_idx = start // 32 + g1_offs
            g1_mask = g1_idx < groups
            tl.store(l1_row + g1_idx, g1, mask=g1_mask)
            tl.store(l1m_row + g1_idx, zero_i32, mask=g1_mask)

            g2 = tl.max(tl.reshape(g1, [BLOCK // 512, 16]), axis=1)
            g2_idx = start // 512 + g2_offs
            tl.store(l2_row + g2_idx, g2, mask=g2_idx < supergroups)


@triton.jit(do_not_specialize=["stride", "vocab", "groups", "supergroups", "splits"])
def _select_fast_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    level1_ptr,
    level1_mask_ptr,
    level2_ptr,
    stats_max_ptr,
    stats_sum_ptr,
    stats_min_ptr,
    stats_fin_cnt_ptr,
    state_ptr,
    kept_idx_ptr,
    kept_val_ptr,
    fallback_tau_ptr,
    fallback_eq_first_idx_ptr,
    fb_lo_ptr,
    fb_hi_ptr,
    fb_prev_hi_ptr,
    fb_row_max_ptr,
    fb_target_mass_ptr,
    fb_gt_cnt_ptr,
    fb_gt_mass_ptr,
    fb_ord_k_ptr,
    fb_phase_ptr,
    fb_mode_ptr,
    stride,
    vocab,
    groups,
    supergroups,
    splits,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    SUPERGROUPS_P2: tl.constexpr,
    TIER_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0

    if (k >= vocab) & (p >= 1.0):
        tl.store(state_ptr + row, -1)
        return

    k = tl.where(k < 1, 1, k)
    top_k_active = k < vocab
    sp_offs = tl.arange(0, MAX_SPLITS)
    sp_mask = sp_offs < splits

    # Fast init for k > TIER_K rows (Stage 1 already collected exact max/min/fin_cnt).
    if top_k_active & (k > TIER_K):
        sm = tl.load(stats_max_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=-float("inf"))
        smin = tl.load(stats_min_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=float("inf"))
        sfin = tl.load(stats_fin_cnt_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=0)
        row_max = tl.max(sm, axis=0)
        row_min = tl.min(smin, axis=0)
        fin_cnt = tl.sum(sfin, axis=0)

        if (row_max == -float("inf")) | (fin_cnt == 0):
            tl.store(state_ptr + row, -1)
            return
        if (fin_cnt < k) & (p >= 1.0):
            tl.store(state_ptr + row, -1)
            return

        ord_max = _f32_to_ordered_i32(row_max)
        ord_min = _f32_to_ordered_i32(row_min)
        if ord_min == ord_max:
            if p >= 1.0:
                tl.store(fallback_tau_ptr + row, row_max)
                tl.store(fallback_eq_first_idx_ptr + row, 0)
                tl.store(state_ptr + row, -3)
                return
            if fin_cnt == vocab:
                raw_q = tl.where(p > 0.0, p * fin_cnt.to(tl.float32), 0.0)
                q_fl = raw_q.to(tl.int32)
                q = q_fl + (q_fl.to(tl.float32) < raw_q).to(tl.int32)
                q = tl.minimum(tl.maximum(q, 1), vocab)
                tl.store(fallback_tau_ptr + row, row_max)
                tl.store(fallback_eq_first_idx_ptr + row, vocab - q)
                tl.store(state_ptr + row, -3)
                return

        tl.store(fb_row_max_ptr + row, row_max)
        tl.store(fb_lo_ptr + row, ord_min)
        tl.store(fb_hi_ptr + row, ord_max)
        tl.store(fb_prev_hi_ptr + row, ord_max)
        tl.store(fb_gt_cnt_ptr + row, 0)
        tl.store(fb_gt_mass_ptr + row, 0.0)
        tl.store(fb_ord_k_ptr + row, ord_min)
        tl.store(fb_target_mass_ptr + row, 0.0)
        tl.store(fb_phase_ptr + row, 0)
        tl.store(fb_mode_ptr + row, 0)
        tl.store(state_ptr + row, -2)
        return

    row_ptr = logits_ptr + row * stride
    l1_row = level1_ptr + row * groups
    l1m_row = level1_mask_ptr + row * groups
    l2_row = level2_ptr + row * supergroups
    kidx_row = kept_idx_ptr + row * TIER_K
    kval_row = kept_val_ptr + row * TIER_K

    top_p_only = (not top_k_active) & (p < 1.0)
    row_max = -float("inf")
    row_min = float("inf")
    row_sum = 0.0
    fin_cnt = tl.zeros((), dtype=tl.int32)
    if top_p_only:
        sm = tl.load(stats_max_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=-float("inf"))
        ss = tl.load(stats_sum_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=0.0)
        smin = tl.load(stats_min_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=float("inf"))
        sfin = tl.load(stats_fin_cnt_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=0)
        row_max = tl.max(sm, axis=0)
        row_min = tl.min(smin, axis=0)
        fin_cnt = tl.sum(sfin, axis=0)
        if (row_max == -float("inf")) | (fin_cnt == 0):
            tl.store(state_ptr + row, -1)
            return
        safe_rm = tl.where(row_max == -float("inf"), 0.0, row_max)
        row_sum = tl.sum(tl.where(sm == -float("inf"), 0.0, ss * tl.exp(sm - safe_rm)), axis=0)

        ord_max = _f32_to_ordered_i32(row_max)
        ord_min = _f32_to_ordered_i32(row_min)
        target_mass_init = p * row_sum

        # O(1) exact short-circuit for all-equal finite rows (zero fallback scans!).
        if (ord_min == ord_max) & (fin_cnt == vocab):
            # Match the FP32 inclusive-CDF cutoff: drop every token whose
            # cumulative probability stays <= 1 - p (always keeping the last).
            inv_n = 1.0 / fin_cnt.to(tl.float32)
            drop = ((1.0 - p) / inv_n).to(tl.int32)
            q = tl.minimum(tl.maximum(fin_cnt - drop, 1), vocab)
            tl.store(fallback_tau_ptr + row, row_max)
            tl.store(fallback_eq_first_idx_ptr + row, vocab - q)
            tl.store(state_ptr + row, -3)
            return

        # Exact iteration-0 upper-bound bailout: each token contributes exp(x - row_max) <= 1.0,
        # so TIER_K pops can never exceed TIER_K mass. Skip all 128 wasted pops immediately!
        if target_mass_init > (TIER_K + 1.0e-3):
            tl.store(fb_row_max_ptr + row, row_max)
            tl.store(fb_lo_ptr + row, ord_min)
            tl.store(fb_hi_ptr + row, ord_max)
            tl.store(fb_prev_hi_ptr + row, ord_max)
            tl.store(fb_gt_cnt_ptr + row, 0)
            tl.store(fb_gt_mass_ptr + row, 0.0)
            tl.store(fb_ord_k_ptr + row, ord_min)
            tl.store(fb_target_mass_ptr + row, target_mass_init)
            tl.store(fb_phase_ptr + row, 1)
            tl.store(fb_mode_ptr + row, 0)
            tl.store(state_ptr + row, -2)
            return

    # Load 512-elem level-2 supergroup maxima once into UB registers.
    sg_offs = tl.arange(0, SUPERGROUPS_P2)
    l2 = tl.load(l2_row + sg_offs, mask=sg_offs < supergroups, other=-float("inf"))
    offs16 = tl.arange(0, 16)
    offs32 = tl.arange(0, 32)

    # Dynamic scf.for upper bound avoids BiShengIR scf.while tensor-iter crash and skips unused iters.
    loop_limit = tl.where(top_k_active, tl.minimum(k + 8, TIER_K), TIER_K)
    n_kept = 0
    done = 0
    verify_tail = 0
    last_val = float("inf")
    running_mass = 0.0
    prev_rem_prob = 1.0
    target_mass = p * row_sum
    safe_row_sum = tl.where(row_sum > 0.0, row_sum, 1.0)
    one_minus_p = 1.0 - p
    safe_rm_loop = tl.where(row_max == -float("inf"), 0.0, row_max)
    neg_inf_32 = tl.full([32], -float("inf"), dtype=tl.float32)

    for _ in range(0, loop_limit):
        if done == 0:
            sg_max = tl.max(l2, axis=0)
            if sg_max == -float("inf"):
                done = 2
            elif (
                top_p_only
                & (verify_tail == 0)
                & (
                    running_mass + (TIER_K - n_kept).to(tl.float32) * tl.exp(sg_max - safe_rm_loop) * 1.001 + 1.0e-4
                    < target_mass
                )
            ):
                done = 3
            else:
                # Break ties by highest token ID (descending ID order), matching
                # stable ascending sort + left-mask in apply_top_k_top_p_pytorch and stock CANN.
                sg = tl.max(tl.where(l2 == sg_max, sg_offs, -1), axis=0)
                l1_base = sg * 16
                l1_idx = l1_base + offs16
                l1_16 = tl.load(l1_row + l1_idx, mask=l1_idx < groups, other=-float("inf"))
                l1_max = tl.max(l1_16, axis=0)
                g_local = tl.max(tl.where(l1_16 == l1_max, offs16, -1), axis=0)
                g = l1_base + g_local

                used = tl.load(l1m_row + g)
                raw_base = g * 32
                raw_idx = raw_base + offs32
                raw_32 = tl.load(row_ptr + raw_idx, mask=raw_idx < vocab, other=-float("inf")).to(tl.float32)
                raw_clean = tl.where(raw_32 == raw_32, raw_32, -float("inf"))
                avail_mask = ((used >> offs32) & 1) == 0
                raw_avail = tl.where(avail_mask, raw_clean, neg_inf_32)

                tok_val = tl.max(raw_avail, axis=0)
                t_local = tl.max(tl.where(raw_avail == tok_val, offs32, -1), axis=0)
                tok_idx = raw_base + t_local

                if top_k_active & (n_kept >= k) & (tok_val < last_val):
                    done = 1
                else:
                    tl.store(kidx_row + n_kept, tok_idx.to(tl.int32))
                    tl.store(kval_row + n_kept, tok_val)
                    last_val = tok_val
                    n_kept += 1

                    new_used = used | (1 << t_local)
                    tl.store(l1m_row + g, new_used)
                    raw_after = tl.where(offs32 == t_local, -float("inf"), raw_avail)
                    new_g_max = tl.max(raw_after, axis=0)
                    tl.store(l1_row + g, new_g_max)
                    l1_after = tl.where(offs16 == g_local, new_g_max, l1_16)
                    new_sg_max = tl.max(l1_after, axis=0)
                    l2 = tl.where(sg_offs == sg, new_sg_max, l2)

                    if top_p_only:
                        running_mass += tl.exp(tok_val - safe_rm_loop)
                        rem_mass = tl.maximum(row_sum - running_mass, 0.0)
                        rem_prob = rem_mass / safe_row_sum
                        if p <= 0.0:
                            done = 1
                        elif verify_tail == 0:
                            if rem_prob <= one_minus_p:
                                # Fast-exit when the crossing is well separated from
                                # FP32 rounding; near the 1 - p boundary (e.g., 6-tie
                                # at p = 1/6 where 5 * fl(1/6) != fl(5/6)), drain any
                                # remaining non-zero mass and evaluate the exact
                                # ascending per-token normalized CDF below.
                                if (one_minus_p - rem_prob > 2.0e-5) & (prev_rem_prob - one_minus_p > 2.0e-5):
                                    done = 1
                                else:
                                    verify_tail = 1
                                    next_max = tl.max(l2, axis=0)
                                    next_exp = tl.where(next_max == -float("inf"), 0.0, tl.exp(next_max - safe_rm_loop))
                                    if next_exp == 0.0:
                                        done = 1
                        else:
                            next_max = tl.max(l2, axis=0)
                            next_exp = tl.where(next_max == -float("inf"), 0.0, tl.exp(next_max - safe_rm_loop))
                            if next_exp == 0.0:
                                done = 1
                        prev_rem_prob = rem_prob
                    elif top_k_active & (n_kept >= k):
                        if tl.max(l2, axis=0) < last_val:
                            done = 1

    if (done == 2) & ((top_k_active & (n_kept < k) & (p >= 1.0)) | (n_kept == 0)):
        tl.store(state_ptr + row, -1)
        return

    if top_p_only:
        if ((done == 0) & (verify_tail == 0)) | (done == 3):
            ord_max = _f32_to_ordered_i32(row_max)
            ord_min = _f32_to_ordered_i32(row_min)
            tl.store(fb_row_max_ptr + row, row_max)
            tl.store(fb_lo_ptr + row, ord_min)
            tl.store(fb_hi_ptr + row, ord_max)
            tl.store(fb_prev_hi_ptr + row, ord_max)
            tl.store(fb_gt_cnt_ptr + row, 0)
            tl.store(fb_gt_mass_ptr + row, 0.0)
            tl.store(fb_ord_k_ptr + row, ord_min)
            tl.store(fb_target_mass_ptr + row, target_mass)
            tl.store(fb_phase_ptr + row, 1)
            tl.store(fb_mode_ptr + row, 0)
            tl.store(state_ptr + row, -2)
            return
        if verify_tail == 1:
            slots = tl.arange(0, TIER_K)
            valid = slots < n_kept
            asc_slot = (n_kept - 1) - slots
            vals = tl.load(kval_row + asc_slot, mask=valid, other=-float("inf"))
            exps = tl.where(valid, tl.exp(vals - safe_rm_loop), 0.0)
            tail_mass = tl.maximum(row_sum - tl.sum(exps, axis=0), 0.0)
            tail_prob = tail_mass / safe_row_sum
            probs = exps / safe_row_sum
            probs_with_tail = tl.where(slots == 0, probs + tail_prob, probs)
            incl_cdf = tl.cumsum(probs_with_tail, axis=0)
            keep = valid & ((slots == n_kept - 1) | (incl_cdf > one_minus_p))
            n_kept = tl.sum(keep.to(tl.int32), axis=0)
        tl.store(state_ptr + row, n_kept)
        return

    if (done == 0) & (tl.max(l2, axis=0) == last_val):
        # Boundary tie overflowed TIER_K: we already know exact tau_k == last_val!
        if p >= 1.0:
            tl.store(fallback_tau_ptr + row, last_val)
            tl.store(fallback_eq_first_idx_ptr + row, 0)
            tl.store(state_ptr + row, -3)
            return
        top_val = tl.load(kval_row)
        ord_max = _f32_to_ordered_i32(top_val)
        ord_k_known = _f32_to_ordered_i32(last_val)
        tl.store(fb_row_max_ptr + row, top_val)
        tl.store(fb_lo_ptr + row, ord_k_known)
        tl.store(fb_hi_ptr + row, ord_max)
        tl.store(fb_prev_hi_ptr + row, ord_max)
        tl.store(fb_gt_cnt_ptr + row, 0)
        tl.store(fb_gt_mass_ptr + row, 0.0)
        tl.store(fb_ord_k_ptr + row, ord_k_known)
        tl.store(fb_target_mass_ptr + row, 0.0)
        # Enter phase=2 directly: fused sum_exp(x >= tau_k) + top-p Pass 0 histogram!
        tl.store(fb_phase_ptr + row, 2)
        tl.store(fb_mode_ptr + row, 0)
        tl.store(state_ptr + row, -2)
        return

    if p < 1.0:
        slots = tl.arange(0, TIER_K)
        valid = slots < n_kept
        # The pop order is descending by value (ties: highest token ID first).
        # Scan it in reverse to match the stable ascending sort + left-mask
        # reference: ascending value/ID order with an inclusive CDF cutoff, so
        # equal-logit ties keep the highest token IDs and the FP32 boundary
        # agrees with the reference bit-for-bit while always retaining the top token.
        asc_slot = (n_kept - 1) - slots
        vals = tl.load(kval_row + asc_slot, mask=valid, other=-float("inf"))
        max_v = tl.max(vals, axis=0)
        safe_mv = tl.where(max_v == -float("inf"), 0.0, max_v)
        exps = tl.where(valid, tl.exp(vals - safe_mv), 0.0)
        sum_e = tl.sum(exps, axis=0)
        probs = exps / tl.where(sum_e > 0.0, sum_e, 1.0)
        incl_cdf = tl.cumsum(probs, axis=0)
        keep = valid & ((slots == n_kept - 1) | (incl_cdf > 1.0 - p))
        n_kept = tl.sum(keep.to(tl.int32), axis=0)

    tl.store(state_ptr + row, n_kept)


@triton.jit
def _hist_sweep_32bit(
    row_ptr,
    s_lo,
    s_hi,
    lo,
    hi,
    prev_hi,
    row_max,
    phase,
    mode,
    f_lo,
    f_hi,
    range_lo,
    inv_step,
    shift,
    BLOCK: tl.constexpr,
):
    """Compact 4-loop branch-free 32-bit histogram + gt-band / phase=2 sum_exp sweep."""
    offs = tl.arange(0, BLOCK)
    bins = tl.arange(0, 256)
    acc_hist = tl.zeros([256], dtype=tl.int32)
    n_excluded = tl.zeros((), dtype=tl.int32)
    d_gt_cnt = tl.zeros((), dtype=tl.int32)
    d_gt_mass = 0.0

    f_prev_hi = _ordered_i32_to_f32(prev_hi)
    is_phase2 = phase == 2
    need_gt = (phase != 2) & (hi < prev_hi)
    need_exp = is_phase2 | (need_gt & (phase == 1))
    is_mode2 = mode == 2
    is_s24 = shift == 24

    if mode != 0:
        if need_exp:
            v_ex = tl.zeros([BLOCK], dtype=tl.int32)
            v_c = tl.zeros([BLOCK], dtype=tl.int32)
            v_m = tl.zeros([BLOCK], dtype=tl.float32)
            for start in range(s_lo, s_hi, BLOCK):
                idx = start + offs
                m = idx < s_hi
                x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
                in_r = m & (x >= f_lo) & (x <= f_hi)
                in_m = tl.where(is_phase2, in_r, m & (x > f_hi) & (x <= f_prev_hi))
                v_c += in_m.to(tl.int32)
                v_m += tl.where(in_m, tl.exp(tl.where(in_m, x - row_max, -100.0)), 0.0)
                b_raw = ((x - range_lo) * inv_step).to(tl.int32)
                b_m1 = tl.minimum(tl.maximum(b_raw, 0), 255)
                b_m2 = tl.where(x < range_lo, 0, tl.minimum(tl.maximum(b_raw + 1, 1), 255))
                b_in = tl.where(in_r, tl.where(is_mode2, b_m2, b_m1), 0)
                v_ex += (~in_r).to(tl.int32)
                acc_hist += tl.histogram(b_in, 256)
            n_excluded = tl.sum(v_ex, axis=0)
            d_gt_cnt = tl.sum(v_c, axis=0)
            d_gt_mass = tl.sum(v_m, axis=0)
        else:
            v_ex = tl.zeros([BLOCK], dtype=tl.int32)
            v_c = tl.zeros([BLOCK], dtype=tl.int32)
            for start in range(s_lo, s_hi, BLOCK):
                idx = start + offs
                m = idx < s_hi
                x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
                in_r = m & (x >= f_lo) & (x <= f_hi)
                in_gt = need_gt & m & (x > f_hi) & (x <= f_prev_hi)
                v_c += in_gt.to(tl.int32)
                b_raw = ((x - range_lo) * inv_step).to(tl.int32)
                b_m1 = tl.minimum(tl.maximum(b_raw, 0), 255)
                b_m2 = tl.where(x < range_lo, 0, tl.minimum(tl.maximum(b_raw + 1, 1), 255))
                b_in = tl.where(in_r, tl.where(is_mode2, b_m2, b_m1), 0)
                v_ex += (~in_r).to(tl.int32)
                acc_hist += tl.histogram(b_in, 256)
            n_excluded = tl.sum(v_ex, axis=0)
            d_gt_cnt = tl.sum(v_c, axis=0)
    else:
        if need_exp:
            v_ex = tl.zeros([BLOCK], dtype=tl.int32)
            v_c = tl.zeros([BLOCK], dtype=tl.int32)
            v_m = tl.zeros([BLOCK], dtype=tl.float32)
            for start in range(s_lo, s_hi, BLOCK):
                idx = start + offs
                m = idx < s_hi
                x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
                ox = _f32_to_ordered_i32(x)
                is_fin = m & (x > -float("inf"))
                in_r = is_fin & (ox >= lo) & (ox <= hi)
                in_m = tl.where(is_phase2, in_r, is_fin & (ox > hi) & (ox <= prev_hi))
                v_c += in_m.to(tl.int32)
                v_m += tl.where(in_m, tl.exp(tl.where(in_m, x - row_max, -100.0)), 0.0)
                b_sh = tl.where(is_s24, ((ox ^ -2147483648) >> 24) & 0xFF, tl.where(in_r, ox - lo, 0) >> shift)
                b_in = tl.where(in_r, b_sh, 0)
                v_ex += (~in_r).to(tl.int32)
                acc_hist += tl.histogram(b_in, 256)
            n_excluded = tl.sum(v_ex, axis=0)
            d_gt_cnt = tl.sum(v_c, axis=0)
            d_gt_mass = tl.sum(v_m, axis=0)
        else:
            v_ex = tl.zeros([BLOCK], dtype=tl.int32)
            v_c = tl.zeros([BLOCK], dtype=tl.int32)
            for start in range(s_lo, s_hi, BLOCK):
                idx = start + offs
                m = idx < s_hi
                x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
                ox = _f32_to_ordered_i32(x)
                is_fin = m & (x > -float("inf"))
                in_r = is_fin & (ox >= lo) & (ox <= hi)
                in_gt = need_gt & is_fin & (ox > hi) & (ox <= prev_hi)
                v_c += in_gt.to(tl.int32)
                b_sh = tl.where(is_s24, ((ox ^ -2147483648) >> 24) & 0xFF, tl.where(in_r, ox - lo, 0) >> shift)
                b_in = tl.where(in_r, b_sh, 0)
                v_ex += (~in_r).to(tl.int32)
                acc_hist += tl.histogram(b_in, 256)
            n_excluded = tl.sum(v_ex, axis=0)
            d_gt_cnt = tl.sum(v_c, axis=0)

    acc_hist = tl.where(bins == 0, acc_hist - n_excluded, acc_hist)
    return acc_hist, d_gt_cnt, d_gt_mass


@triton.jit(do_not_specialize=["stride", "vocab", "chunk", "splits", "pass_idx"])
def _fallback_hist_kernel(
    logits_ptr,
    state_ptr,
    fb_lo_ptr,
    fb_hi_ptr,
    fb_prev_hi_ptr,
    fb_row_max_ptr,
    fb_phase_ptr,
    fb_mode_ptr,
    fb_hist_ptr,
    fb_split_gt_cnt_ptr,
    fb_split_gt_mass_ptr,
    stride,
    vocab,
    chunk,
    splits,
    pass_idx,
    MAX_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Parallel multi-split 256-bin pure-32-bit histogram + gt-band / phase=2 sum_exp pass."""
    row = tl.program_id(0).to(tl.int64)
    if tl.load(state_ptr + row) != -2:
        return

    phase = tl.load(fb_phase_ptr + row)
    lo = tl.load(fb_lo_ptr + row)
    hi = tl.load(fb_hi_ptr + row)
    if (phase != 2) & (lo >= hi):
        return

    split = tl.program_id(1)
    prev_hi = tl.load(fb_prev_hi_ptr + row)
    row_max = tl.load(fb_row_max_ptr + row)
    force_ordered = tl.load(fb_mode_ptr + row)

    is_top_p = (phase == 1) | (phase == 2)
    is_pass0 = (hi == prev_hi) | (phase == 2)
    mode, f_lo, f_hi, range_lo, inv_step, _, shift = _compute_bin_scheme(lo, hi, force_ordered, is_top_p, is_pass0)

    row_ptr = logits_ptr + row * stride
    s_lo = split * chunk
    s_hi = tl.minimum(s_lo + chunk, vocab)
    acc_hist, d_gt_cnt, d_gt_mass = _hist_sweep_32bit(
        row_ptr,
        s_lo,
        s_hi,
        lo,
        hi,
        prev_hi,
        row_max,
        phase,
        mode,
        f_lo,
        f_hi,
        range_lo,
        inv_step,
        shift,
        BLOCK=BLOCK,
    )

    bins = tl.arange(0, 256)
    h_off = (row * splits + split) * 256 + bins
    tl.store(fb_hist_ptr + h_off, acc_hist)
    st_idx = row * MAX_SPLITS + split
    tl.store(fb_split_gt_cnt_ptr + st_idx, d_gt_cnt)
    tl.store(fb_split_gt_mass_ptr + st_idx, d_gt_mass)


@triton.jit(do_not_specialize=["vocab", "splits", "pass_idx"])
def _fallback_reduce_kernel(
    k_ptr,
    p_ptr,
    state_ptr,
    fallback_tau_ptr,
    fallback_eq_first_idx_ptr,
    fb_lo_ptr,
    fb_hi_ptr,
    fb_prev_hi_ptr,
    fb_row_max_ptr,
    fb_target_mass_ptr,
    fb_gt_cnt_ptr,
    fb_gt_mass_ptr,
    fb_ord_k_ptr,
    fb_phase_ptr,
    fb_mode_ptr,
    fb_hist_ptr,
    fb_split_gt_cnt_ptr,
    fb_split_gt_mass_ptr,
    vocab,
    splits,
    pass_idx,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    """Reduce per-split 256-bin histograms, advance phase 0->2->1, and early-exit on exact convergence."""
    row = tl.program_id(0).to(tl.int64)
    if tl.load(state_ptr + row) != -2:
        return

    phase = tl.load(fb_phase_ptr + row)
    lo = tl.load(fb_lo_ptr + row)
    hi = tl.load(fb_hi_ptr + row)
    if (phase != 2) & (lo >= hi):
        return

    vocab_i32 = tl.full((), 0, dtype=tl.int32) + vocab
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab_i32
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0
    k = tl.where(k < 1, 1, k)

    row_max = tl.load(fb_row_max_ptr + row)
    target_mass = tl.load(fb_target_mass_ptr + row)
    gt_cnt = tl.load(fb_gt_cnt_ptr + row)
    gt_mass = tl.load(fb_gt_mass_ptr + row)
    force_ordered = tl.load(fb_mode_ptr + row)

    sp_offs = tl.arange(0, MAX_SPLITS)
    sp_mask = sp_offs < splits
    d_cnt = tl.sum(tl.load(fb_split_gt_cnt_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=0), axis=0)
    d_mass = tl.sum(tl.load(fb_split_gt_mass_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=0.0), axis=0)

    if phase == 2:
        target_mass = p * d_mass
        tl.store(fb_target_mass_ptr + row, target_mass)
        gt_cnt = tl.zeros((), dtype=tl.int32)
        gt_mass = 0.0
        if lo >= hi:
            # Degenerate all-equal top-k set at row_max: resolve O(1) or hand off to tie locator.
            tl.store(fb_gt_cnt_ptr + row, 0)
            tl.store(fb_gt_mass_ptr + row, 0.0)
            tl.store(fb_phase_ptr + row, 1)
            tl.store(fb_prev_hi_ptr + row, hi)
            if d_cnt <= 1:
                tl.store(fallback_tau_ptr + row, _ordered_i32_to_f32(lo))
                tl.store(fallback_eq_first_idx_ptr + row, 0)
                tl.store(state_ptr + row, -3)
            return
    else:
        gt_cnt += d_cnt
        gt_mass += d_mass

    bins = tl.arange(0, 256)
    hist = tl.zeros([256], dtype=tl.int32)
    for sp in range(0, splits):
        hist += tl.load(fb_hist_ptr + (row * splits + sp) * 256 + bins)

    prev_hi = tl.load(fb_prev_hi_ptr + row)
    is_top_p = (phase == 1) | (phase == 2)
    is_pass0 = (hi == prev_hi) | (phase == 2)
    eff_phase = tl.where(phase == 2, 1, phase)
    mode, _, _, range_lo, _, step_f, shift = _compute_bin_scheme(lo, hi, force_ordered, is_top_p, is_pass0)
    new_lo, new_hi, next_force_ordered, done_mode, done_tau_ord = _narrow_interval_256(
        hist, lo, hi, mode, range_lo, step_f, shift, eff_phase, k, row_max, target_mass, gt_cnt, gt_mass
    )

    if eff_phase == 0:
        if done_mode != 0:
            tl.store(fb_ord_k_ptr + row, done_tau_ord)
            if p >= 1.0:
                tl.store(fallback_tau_ptr + row, _ordered_i32_to_f32(done_tau_ord))
                tl.store(fallback_eq_first_idx_ptr + row, 0)
                tl.store(state_ptr + row, -3)
            else:
                ord_max = _f32_to_ordered_i32(row_max)
                tl.store(fb_lo_ptr + row, done_tau_ord)
                tl.store(fb_hi_ptr + row, ord_max)
                tl.store(fb_prev_hi_ptr + row, ord_max)
                tl.store(fb_gt_cnt_ptr + row, 0)
                tl.store(fb_gt_mass_ptr + row, 0.0)
                tl.store(fb_mode_ptr + row, 0)
                tl.store(fb_phase_ptr + row, 2)
        else:
            tl.store(fb_gt_cnt_ptr + row, gt_cnt)
            tl.store(fb_gt_mass_ptr + row, gt_mass)
            tl.store(fb_prev_hi_ptr + row, hi)
            tl.store(fb_lo_ptr + row, new_lo)
            tl.store(fb_hi_ptr + row, new_hi)
            tl.store(fb_mode_ptr + row, next_force_ordered)
    else:
        if done_mode != 0:
            tl.store(fallback_tau_ptr + row, _ordered_i32_to_f32(done_tau_ord))
            eq_idx = tl.where(done_mode == 2, vocab_i32, 0)
            tl.store(fallback_eq_first_idx_ptr + row, eq_idx)
            tl.store(state_ptr + row, -3)
        else:
            tl.store(fb_phase_ptr + row, 1)
            tl.store(fb_gt_cnt_ptr + row, gt_cnt)
            tl.store(fb_gt_mass_ptr + row, gt_mass)
            tl.store(fb_prev_hi_ptr + row, hi)
            tl.store(fb_lo_ptr + row, new_lo)
            tl.store(fb_hi_ptr + row, new_hi)
            tl.store(fb_mode_ptr + row, next_force_ordered)


@triton.jit(do_not_specialize=["stride", "vocab"])
def _fallback_radix_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    state_ptr,
    fallback_tau_ptr,
    fallback_eq_first_idx_ptr,
    fb_lo_ptr,
    fb_hi_ptr,
    fb_prev_hi_ptr,
    fb_row_max_ptr,
    fb_target_mass_ptr,
    fb_gt_cnt_ptr,
    fb_gt_mass_ptr,
    fb_ord_k_ptr,
    fb_phase_ptr,
    fb_mode_ptr,
    stride,
    vocab,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_LOG2: tl.constexpr,
):
    """Exact pure-32-bit 256-bin radix finalizer + descending-ID tie locator."""
    row = tl.program_id(0).to(tl.int64)
    if tl.load(state_ptr + row) != -2:
        return

    vocab_i32 = tl.full((), 0, dtype=tl.int32) + vocab
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab_i32
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0
    k = tl.where(k < 1, 1, k)

    row_ptr = logits_ptr + row * stride
    offs = tl.arange(0, BLOCK)

    lo = tl.load(fb_lo_ptr + row)
    hi = tl.load(fb_hi_ptr + row)
    prev_hi = tl.load(fb_prev_hi_ptr + row)
    row_max = tl.load(fb_row_max_ptr + row)
    target_mass = tl.load(fb_target_mass_ptr + row)
    gt_cnt = tl.load(fb_gt_cnt_ptr + row)
    gt_mass = tl.load(fb_gt_mass_ptr + row)
    ord_k = tl.load(fb_ord_k_ptr + row)
    phase = tl.load(fb_phase_ptr + row)
    force_ordered = tl.load(fb_mode_ptr + row)

    if row_max == -float("inf"):
        tl.store(fallback_tau_ptr + row, -float("inf"))
        tl.store(fallback_eq_first_idx_ptr + row, 0)
        return

    # Unified 1-call-site 256-bin radix state machine (phase 0 -> 2 -> 1).
    # Single inlined _hist_sweep_32bit site keeps BiShengIR compile fast (~3s) and UB footprint small.
    ord_max = _f32_to_ordered_i32(row_max)
    done_p = tl.zeros((), dtype=tl.int32)
    done_tau_ord = lo
    for _ in range(12):
        active = (done_p == 0) & ((phase == 2) | (lo < hi))
        if active:
            is_top_p = (phase == 1) | (phase == 2)
            is_pass0 = (hi == prev_hi) | (phase == 2)
            mode, f_lo, f_hi, range_lo, inv_step, step_f, shift = _compute_bin_scheme(
                lo, hi, force_ordered, is_top_p, is_pass0
            )
            hist, d_cnt, d_mass = _hist_sweep_32bit(
                row_ptr,
                0,
                vocab,
                lo,
                hi,
                prev_hi,
                row_max,
                phase,
                mode,
                f_lo,
                f_hi,
                range_lo,
                inv_step,
                shift,
                BLOCK=BLOCK,
            )
            if phase == 2:
                target_mass = p * d_mass
                gt_cnt = tl.zeros((), dtype=tl.int32)
                gt_mass = 0.0
                if lo >= hi:
                    phase = tl.full((), 1, dtype=tl.int32)
                else:
                    new_lo, new_hi, next_fo, dm, dt = _narrow_interval_256(
                        hist, lo, hi, mode, range_lo, step_f, shift, 1, k, row_max, target_mass, 0, 0.0
                    )
                    prev_hi = hi
                    lo = new_lo
                    hi = new_hi
                    force_ordered = next_fo
                    phase = tl.full((), 1, dtype=tl.int32)
                    if dm != 0:
                        done_p = dm
                        done_tau_ord = dt
            elif phase == 0:
                gt_cnt += d_cnt
                new_lo, new_hi, next_fo, dm, dt = _narrow_interval_256(
                    hist, lo, hi, mode, range_lo, step_f, shift, 0, k, row_max, 0.0, gt_cnt, 0.0
                )
                if dm != 0:
                    ord_k = dt
                    if p >= 1.0:
                        done_p = tl.full((), 1, dtype=tl.int32)
                        done_tau_ord = ord_k
                    else:
                        lo = ord_k
                        hi = ord_max
                        prev_hi = ord_max
                        gt_cnt = tl.zeros((), dtype=tl.int32)
                        gt_mass = 0.0
                        force_ordered = tl.zeros((), dtype=tl.int32)
                        phase = tl.full((), 2, dtype=tl.int32)
                else:
                    prev_hi = hi
                    lo = new_lo
                    hi = new_hi
                    force_ordered = next_fo
            else:
                gt_cnt += d_cnt
                gt_mass += d_mass
                new_lo, new_hi, next_fo, dm, dt = _narrow_interval_256(
                    hist, lo, hi, mode, range_lo, step_f, shift, 1, k, row_max, target_mass, gt_cnt, gt_mass
                )
                if dm != 0:
                    done_p = dm
                    done_tau_ord = dt
                else:
                    old_span = hi.to(tl.int64) - lo.to(tl.int64) + 1
                    new_span = new_hi.to(tl.int64) - new_lo.to(tl.int64) + 1
                    prev_hi = hi
                    if (new_span * 2 >= old_span) & (new_lo < new_hi):
                        mid = ((new_lo.to(tl.int64) + new_hi.to(tl.int64) + 1) >> 1).to(tl.int32)
                        v_mm = tl.zeros([BLOCK], dtype=tl.float32)
                        for start in range(0, vocab, BLOCK):
                            idx = start + offs
                            m = idx < vocab
                            x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
                            ox = _f32_to_ordered_i32(x)
                            in_ge = m & (x > -float("inf")) & (ox >= mid) & (ox <= prev_hi)
                            v_mm += tl.where(in_ge, tl.exp(tl.where(in_ge, x - row_max, -100.0)), 0.0)
                        mid_mass = tl.sum(v_mm, axis=0)
                        go_hi = (gt_mass + mid_mass) >= target_mass
                        lo = tl.where(go_hi, mid, new_lo)
                        hi = tl.where(go_hi, new_hi, mid - 1)
                        force_ordered = tl.full((), 1, dtype=tl.int32)
                    else:
                        lo = new_lo
                        hi = new_hi
                        force_ordered = next_fo

    if done_p != 0:
        tl.store(fallback_tau_ptr + row, _ordered_i32_to_f32(done_tau_ord))
        eq_idx = tl.where(done_p == 2, vocab_i32, 0)
        tl.store(fallback_eq_first_idx_ptr + row, eq_idx)
        return

    # Handle rare case where phase=0 finished with lo==hi on entry (e.g., all-equal non-full-vocab):
    if phase == 0:
        ord_k = lo
        if p >= 1.0:
            tl.store(fallback_tau_ptr + row, _ordered_i32_to_f32(ord_k))
            tl.store(fallback_eq_first_idx_ptr + row, 0)
            return
        v_se = tl.zeros([BLOCK], dtype=tl.float32)
        tau_k_f = _ordered_i32_to_f32(ord_k)
        for start in range(0, vocab, BLOCK):
            idx = start + offs
            m = idx < vocab
            x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
            keep_k = m & (x >= tau_k_f) & (x > -float("inf"))
            v_se += tl.where(keep_k, tl.exp(tl.where(keep_k, x - row_max, -100.0)), 0.0)
        target_mass = p * tl.sum(v_se, axis=0)
        lo = ord_k
        hi = ord_max

    # Ultra-rare residual (only if adversarial wide-gap still has lo < hi).
    for _ in range(32):
        if lo < hi:
            mid = ((lo.to(tl.int64) + hi.to(tl.int64) + 1) >> 1).to(tl.int32)
            mass_ge = 0.0
            for start in range(0, vocab, BLOCK):
                idx = start + offs
                m = idx < vocab
                x = tl.load(row_ptr + idx, mask=m, other=-float("inf")).to(tl.float32)
                ox = _f32_to_ordered_i32(x)
                in_set = m & (x > -float("inf")) & (ox >= mid)
                mass_ge += tl.sum(tl.where(in_set, tl.exp(x - row_max), 0.0), axis=0)
            lo = tl.where(mass_ge >= target_mass, mid, lo)
            hi = tl.where(mass_ge >= target_mass, hi, mid - 1)

    tau_final = _ordered_i32_to_f32(lo)
    eq_first_idx = tl.zeros((), dtype=tl.int32)

    # Partial boundary-tie exact quota + deterministic descending-ID locator
    # (only reached when multiple tokens tie strictly on tau_final): keeps the
    # eq_keep_quota highest token IDs (matching stable ascending sort + left-mask).
    v_gt_c = tl.zeros([BLOCK], dtype=tl.int32)
    v_gt_m = tl.zeros([BLOCK], dtype=tl.float32)
    v_eq_c = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, vocab, BLOCK):
        idx = start + offs
        mask = idx < vocab
        x_raw = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
        x = tl.where(x_raw == x_raw, x_raw, -float("inf"))
        is_gt = mask & (x > tau_final) & (x > -float("inf"))
        is_eq = mask & (x == tau_final) & (x > -float("inf"))
        v_gt_c += is_gt.to(tl.int32)
        v_gt_m += tl.where(is_gt, tl.exp(tl.where(is_gt, x - row_max, -100.0)), 0.0)
        v_eq_c += is_eq.to(tl.int32)
    gt_count = tl.sum(v_gt_c, axis=0)
    gt_mass_exact = tl.sum(v_gt_m, axis=0)
    eq_count = tl.sum(v_eq_c, axis=0)

    tau_weight = tl.where(tau_final > -float("inf"), tl.exp(tau_final - row_max), 0.0)
    rem_mass = target_mass - gt_mass_exact
    safe_tw = tl.where(tau_weight > 0.0, tau_weight, 1.0)
    raw_ratio = tl.where((tau_weight > 0.0) & (rem_mass > 0.0), rem_mass / safe_tw, 0.0)
    clamped_ratio = tl.minimum(raw_ratio, eq_count.to(tl.float32))
    q_floor = clamped_ratio.to(tl.int32)
    eq_keep_quota = q_floor + (q_floor.to(tl.float32) < clamped_ratio).to(tl.int32)
    min_keep = tl.where(gt_count == 0, 1, 0)
    eq_keep_quota = tl.minimum(tl.maximum(eq_keep_quota, min_keep), eq_count)

    if eq_keep_quota <= 0:
        eq_first_idx = vocab_i32
    elif eq_keep_quota < eq_count:
        target_rank = eq_count - eq_keep_quota + 1
        seen_eq = tl.zeros((), dtype=tl.int32)
        found_idx = tl.full((), -1, dtype=tl.int32)
        for start in range(0, vocab, BLOCK):
            if found_idx < 0:
                idx = start + offs
                mask = idx < vocab
                x_raw = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
                x = tl.where(x_raw == x_raw, x_raw, -float("inf"))
                is_eq = mask & (x == tau_final) & (x > -float("inf"))
                blk_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                if seen_eq + blk_eq >= target_rank:
                    need_in_blk = target_rank - seen_eq
                    b_lo = tl.zeros((), dtype=tl.int32)
                    b_hi = tl.full((), BLOCK - 1, dtype=tl.int32)
                    for _ in range(BLOCK_LOG2):
                        b_mid = (b_lo + b_hi) >> 1
                        cnt_le = tl.sum((is_eq & (offs <= b_mid)).to(tl.int32), axis=0)
                        b_hi = tl.where(cnt_le >= need_in_blk, b_mid, b_hi)
                        b_lo = tl.where(cnt_le >= need_in_blk, b_lo, b_mid + 1)
                    found_idx = (start + b_lo).to(tl.int32)
                seen_eq += blk_eq
        eq_first_idx = found_idx

    tl.store(fallback_tau_ptr + row, tau_final)
    tl.store(fallback_eq_first_idx_ptr + row, eq_first_idx)


@triton.jit(do_not_specialize=["stride", "vocab", "chunk"])
def _apply_mask_scatter_kernel(
    logits_ptr,
    state_ptr,
    kept_idx_ptr,
    kept_val_ptr,
    fallback_tau_ptr,
    fallback_eq_first_idx_ptr,
    stride,
    vocab,
    chunk,
    mask_value,
    TIER_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    st = tl.load(state_ptr + row)
    if st == -1:
        return

    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, vocab)
    row_ptr = logits_ptr + row * stride
    offs = tl.arange(0, BLOCK)
    mv_vec = tl.full([BLOCK], mask_value, dtype=tl.float32).to(logits_ptr.dtype.element_ty)

    if st >= 0:
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            tl.store(row_ptr + idx, mv_vec, mask=idx < hi)

        slots = tl.arange(0, TIER_K)
        kidx_row = kept_idx_ptr + row * TIER_K
        kval_row = kept_val_ptr + row * TIER_K
        # Use other=0 (never -1) so row_ptr + idx_k never forms an OOB pointer on row 0.
        idx_k = tl.load(kidx_row + slots, mask=slots < st, other=0)
        val_k = tl.load(kval_row + slots, mask=slots < st, other=mask_value).to(logits_ptr.dtype.element_ty)
        in_split = (slots < st) & (idx_k >= lo) & (idx_k < hi)
        tl.store(row_ptr + idx_k, val_k, mask=in_split)
    else:
        tau = tl.load(fallback_tau_ptr + row)
        eq_first_idx = tl.load(fallback_eq_first_idx_ptr + row)
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            m = idx < hi
            x = tl.load(row_ptr + idx, mask=m, other=-float("inf"))
            xf = x.to(tl.float32)
            keep = (xf == xf) & ((xf > tau) | ((xf == tau) & (idx >= eq_first_idx)))
            out = tl.where(keep, x, mv_vec)
            tl.store(row_ptr + idx, out, mask=m)


def apply_top_k_top_p_triton_ascend(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    """In-place exact top-k and/or top-p masking on Ascend NPU via zero-sort pyramid Triton."""
    if k is None and p is None:
        return logits
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, V], got shape {tuple(logits.shape)}")
    rows, vocab = logits.shape
    if rows == 0 or vocab == 0:
        return logits
    if logits.stride(1) != 1 or (rows > 1 and logits.stride(0) < vocab):
        logits = logits.contiguous()

    device = logits.device
    splits, chunk = _compute_splits(rows, vocab)
    groups = triton.cdiv(vocab, _LEVEL1_GROUP)
    supergroups = triton.cdiv(vocab, _LEVEL2_GROUP)
    # 512 covers vocab up to 262,144 (Qwen4 248,320, Qwen3 151,936, DeepSeek 129,280) with one variant.
    supergroups_p2 = max(512, triton.next_power_of_2(supergroups))

    ws = _PyramidWorkspacePool.acquire(device, rows, groups, supergroups, splits=splits)

    # Reuse already-allocated matching-dtype buffers as unused pointers when k/p is None
    # to avoid extra allocations and keep JIT pointer signatures invariant.
    k_arg = ws.state if k is None else k
    p_arg = ws.fallback_tau if p is None else p
    has_k = k is not None
    has_p = p is not None

    _pyramid_stats_kernel[(rows, splits)](
        logits,
        k_arg,
        p_arg,
        ws.level1,
        ws.level1_mask,
        ws.level2,
        ws.stats_max,
        ws.stats_sum,
        ws.stats_min,
        ws.stats_fin_cnt,
        logits.stride(0),
        vocab,
        chunk,
        groups,
        supergroups,
        splits,
        HAS_K=has_k,
        HAS_P=has_p,
        MAX_SPLITS=_MAX_SPLITS,
        TIER_K=_TIER_K,
        BLOCK=_STREAM_BLOCK,
    )
    _select_fast_kernel[(rows,)](
        logits,
        k_arg,
        p_arg,
        ws.level1,
        ws.level1_mask,
        ws.level2,
        ws.stats_max,
        ws.stats_sum,
        ws.stats_min,
        ws.stats_fin_cnt,
        ws.state,
        ws.kept_idx,
        ws.kept_val,
        ws.fallback_tau,
        ws.fallback_eq_first_idx,
        ws.fb_lo,
        ws.fb_hi,
        ws.fb_prev_hi,
        ws.fb_row_max,
        ws.fb_target_mass,
        ws.fb_gt_cnt,
        ws.fb_gt_mass,
        ws.fb_ord_k,
        ws.fb_phase,
        ws.fb_mode,
        logits.stride(0),
        vocab,
        groups,
        supergroups,
        splits,
        HAS_K=has_k,
        HAS_P=has_p,
        MAX_SPLITS=_MAX_SPLITS,
        SUPERGROUPS_P2=supergroups_p2,
        TIER_K=_TIER_K,
    )
    n_ms_passes = _FALLBACK_MULTI_SPLIT_PASSES if splits >= _FALLBACK_MULTI_SPLIT_MIN else 0
    for pass_idx in range(n_ms_passes):
        _fallback_hist_kernel[(rows, splits)](
            logits,
            ws.state,
            ws.fb_lo,
            ws.fb_hi,
            ws.fb_prev_hi,
            ws.fb_row_max,
            ws.fb_phase,
            ws.fb_mode,
            ws.fb_hist,
            ws.fb_split_gt_cnt,
            ws.fb_split_gt_mass,
            logits.stride(0),
            vocab,
            chunk,
            splits,
            pass_idx,
            MAX_SPLITS=_MAX_SPLITS,
            BLOCK=_FALLBACK_BLOCK,
        )
        _fallback_reduce_kernel[(rows,)](
            k_arg,
            p_arg,
            ws.state,
            ws.fallback_tau,
            ws.fallback_eq_first_idx,
            ws.fb_lo,
            ws.fb_hi,
            ws.fb_prev_hi,
            ws.fb_row_max,
            ws.fb_target_mass,
            ws.fb_gt_cnt,
            ws.fb_gt_mass,
            ws.fb_ord_k,
            ws.fb_phase,
            ws.fb_mode,
            ws.fb_hist,
            ws.fb_split_gt_cnt,
            ws.fb_split_gt_mass,
            vocab,
            splits,
            pass_idx,
            HAS_K=has_k,
            HAS_P=has_p,
            MAX_SPLITS=_MAX_SPLITS,
        )
    _fallback_radix_kernel[(rows,)](
        logits,
        k_arg,
        p_arg,
        ws.state,
        ws.fallback_tau,
        ws.fallback_eq_first_idx,
        ws.fb_lo,
        ws.fb_hi,
        ws.fb_prev_hi,
        ws.fb_row_max,
        ws.fb_target_mass,
        ws.fb_gt_cnt,
        ws.fb_gt_mass,
        ws.fb_ord_k,
        ws.fb_phase,
        ws.fb_mode,
        logits.stride(0),
        vocab,
        HAS_K=has_k,
        HAS_P=has_p,
        BLOCK=_FALLBACK_BLOCK,
        BLOCK_LOG2=_FALLBACK_BLOCK_LOG2,
    )
    _apply_mask_scatter_kernel[(rows, splits)](
        logits,
        ws.state,
        ws.kept_idx,
        ws.kept_val,
        ws.fallback_tau,
        ws.fallback_eq_first_idx,
        logits.stride(0),
        vocab,
        chunk,
        float(mask_value),
        TIER_K=_TIER_K,
        BLOCK=_STREAM_BLOCK,
    )
    return logits
