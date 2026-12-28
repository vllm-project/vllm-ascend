# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Pure top-p specialization of vllm-ascend PR #26255, which was adapted from
# DeepInfer and vllm-ascend PR #25407.
# The TileLang DSL uses tensor constructors as parameter annotations.
# mypy: disable-error-code=valid-type

from functools import cache
from typing import Any

import tile_kernels  # type: ignore[import-not-found]
import tilelang
import tilelang.ascend.language as T

VECTOR_WIDTH = 64
FP32_BITS = 32
FP32_BYTES = 4
UINT16_BYTES = 2
SCALAR_BUFFER_ELEMENTS = 8
SCAN_STEPS = VECTOR_WIDTH.bit_length() - 1
SEARCH_BITS_PER_ROUND = 2
MAX_SEARCH_ROUNDS = FP32_BITS // SEARCH_BITS_PER_ROUND
DEFAULT_CHUNK_ELEMENTS = 8192
MAX_PIPELINE_STAGES = 4
MAX_PREFIX_COUNT = (1 << (UINT16_BYTES * 8)) - 1
FLOAT_ABS_MASK = 0x7FFFFFFF
COUNT_BOUND_MARGIN = 2.0
SCALAR_STATE_BUFFERS = 9


@cache
def _ub_layout(vocab_size: int) -> tuple[int, int, int, int]:
    """Return (chunk, pipeline stages, required and available UB bytes)."""
    chunk = min(DEFAULT_CHUNK_ELEMENTS, max(VECTOR_WIDTH, tilelang.next_power_of_2(vocab_size)))
    fixed = SCALAR_STATE_BUFFERS * SCALAR_BUFFER_ELEMENTS * FP32_BYTES + chunk * UINT16_BYTES
    stage = chunk * FP32_BYTES
    available = tile_kernels.get_max_ub_per_vector_core(use_simt=True)
    stages = min(MAX_PIPELINE_STAGES, (available - fixed) // stage)
    return chunk, stages, fixed + stages * stage, available


def supports_vocab_size(vocab_size: int) -> bool:
    """Whether one pipeline stage of a row fits in the vector-core UB."""
    return vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0 and _ub_layout(vocab_size)[1] >= 1


@T.macro
def inclusive_scan(dtype: Any, buf_ub: T.Buffer, n_aligned: T.int32) -> None:
    packed_counts = dtype == T.int32 and buf_ub.dtype == T.uint16
    mask = T.simd.pset(FP32_BITS)
    zero_vec = T.simd.vdup(T.cast(0, dtype), dtype, mask)
    carry_vec = T.simd.alloc_local((1,), dtype)
    carry_vec[0] = zero_vec
    base_idx_vec = T.simd.vci(0, "int32", "INC_ORDER")
    index_vecs = T.simd.alloc_local((SCAN_STEPS,), "int32")
    keep_masks = T.simd.alloc_local((SCAN_STEPS,), "bool")
    for i in T.unroll(SCAN_STEPS, explicit=True):
        distance = 1 << i
        index_vecs[i] = T.simd.vadds(base_idx_vec, T.int32(-distance), mask)
        keep_masks[i] = T.simd.vcmps(base_idx_vec, distance, mask, "ge")
    for group in T.serial(n_aligned // VECTOR_WIDTH):
        base = group * VECTOR_WIDTH
        scan_vecs = T.simd.alloc_local((SCAN_STEPS + 1,), dtype)
        scan_vecs[0] = (
            T.reinterpret("int32x64", T.simd.vld(buf_ub[base], "UNPK_B16"))
            if packed_counts
            else T.simd.vld(buf_ub[base])
        )
        for i in T.unroll(SCAN_STEPS, explicit=True):
            shuffled_vec = T.simd.vselr(scan_vecs[i], index_vecs[i])
            shifted_vec = T.simd.vsel(shuffled_vec, zero_vec, keep_masks[i])
            scan_vecs[i + 1] = T.simd.vadd(scan_vecs[i], shifted_vec, mask)
        scan_vecs[SCAN_STEPS] = T.simd.vadd(scan_vecs[SCAN_STEPS], carry_vec[0], mask)
        T.simd.vsts(
            buf_ub[base],
            scan_vecs[SCAN_STEPS],
            mask,
            "PK_B32" if packed_counts else "NORM_B32",
        )
        carry_vec[0] = T.simd.vdupv(scan_vecs[SCAN_STEPS], mask, "POS_HIGHEST")


def make_top_p_only_jit():
    """Give each worker its own lazy factory and native call cache."""
    return tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={
            tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )(_build_pure_top_p)


def _build_pure_top_p(vocab_size: int) -> Any:
    """Apply pure vLLM top-p sampling without sorting.

    Compare raw logits, accumulate only the mass below each threshold; the
    discard budget is (1 - p) * sum(finite weights). A deterministic
    high-token-ID suffix resolves a top-p boundary tie.
    """
    assert vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0

    num_rows = T.dynamic("num_rows")
    logits_stride = T.dynamic("logits_stride")
    p_stride = T.dynamic("p_stride")
    output_stride = T.dynamic("output_stride")

    VL = VECTOR_WIDTH
    BD, NUM_STAGES, required_ub_bytes, ub_bytes = _ub_layout(vocab_size)
    assert BD <= MAX_PREFIX_COUNT
    N_CHUNKS = T.ceildiv(vocab_size, BD)
    ACC_GROUPS = 2 if vocab_size % (2 * VL) == 0 else 1
    assert NUM_STAGES >= 1, (
        f"pure top-p with {vocab_size=} needs {required_ub_bytes} bytes of UB for one stage, got {ub_bytes}"
    )

    @T.macro
    def load_logits_chunk(
        logits: T.Buffer,
        row: T.int64,
        chunk_base: T.int32,
        length: T.int32,
        work_ub: T.Buffer,
    ) -> None:
        T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])

    @T.macro
    def make_thresholds(raw_quartiles: T.Buffer, thresholds: T.Buffer) -> None:
        for j in T.unroll(4, explicit=True):
            key = raw_quartiles[j]
            magnitude = T.if_then_else(key < 0, -key, key)
            value = T.reinterpret("float32", magnitude)
            thresholds[j] = T.if_then_else(key < 0, -value, value)

    @T.macro
    def accumulate_top_p_stats(
        offset_elems: T.int32,
        num_vecs: T.int32,
        work_ub: T.Buffer,
        stats_ub: T.Buffer,
        masses_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            max_value = T.simd.vld(stats_ub[0], "BRC_B32")
            zero = T.simd.vdup(0.0, T.float32, full)
            mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            for a in T.unroll(ACC_GROUPS, explicit=True):
                mass[a] = zero
            for group in T.serial(num_vecs // ACC_GROUPS):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    values = T.simd.vld(work_ub[offset_elems + (group * ACC_GROUPS + a) * VL])
                    eligible = T.simd.alloc_var(T.bool)
                    # NaN is ordered as -inf by the top-p contract: never kept.
                    eligible = T.simd.vcmps(values, T.float32(float("-inf")), full, "gt")
                    shifted = T.simd.vsub(values, max_value, full)
                    weights = T.simd.alloc_var(T.float32)
                    weights = T.simd.vexp(shifted, eligible)
                    weights = T.simd.vsel(weights, zero, eligible)
                    mass[a] = T.simd.vadd(mass[a], weights, full)
            if ACC_GROUPS == 2:
                mass[0] = T.simd.vadd(mass[0], mass[1], full)
            prev = T.simd.vld(masses_ub[0], "BRC_B32")
            offset = T.simd.vld(stats_ub[2], "BRC_B32")
            addend = T.simd.vsub(T.simd.vcadd(mass[0], full), offset, full)
            total = T.simd.vadd(prev, addend, full)
            lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
            T.simd.vsts(stats_ub[2], lost, one, "ONEPT_B32")
            T.simd.vsts(masses_ub[0], total, one, "ONEPT_B32")

    @T.macro
    def accumulate_top_p_masses(
        offset_elems: T.int32,
        num_vecs: T.int32,
        include_count_bound: T.bool,
        quartiles_ub: T.Buffer,
        work_ub: T.Buffer,
        stats_ub: T.Buffer,
        masses_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            masses = T.simd.alloc_local((3, ACC_GROUPS), T.float32)
            count_bound_mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            pred = T.simd.alloc_local((4,), T.bool)
            quartiles = T.simd.alloc_local((4,), T.float32)
            for a in T.unroll(ACC_GROUPS, explicit=True):
                count_bound_mass[a] = T.simd.vdup(0.0, T.float32, full)
            for j in T.unroll(3, explicit=True):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    masses[j, a] = T.simd.vdup(0.0, T.float32, full)
            for j in T.unroll(4, explicit=True):
                quartiles[j] = T.simd.vld(quartiles_ub[j], "BRC_B32")
            maximum = T.simd.vld(stats_ub[0], "BRC_B32")
            for group in T.serial(num_vecs // ACC_GROUPS):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    values = T.simd.vld(work_ub[offset_elems + (group * ACC_GROUPS + a) * VL])
                    weights = T.simd.alloc_var(T.float32)
                    weights = T.simd.vexp(T.simd.vsub(values, maximum, full), full)
                    for j in T.unroll(3, explicit=True):
                        pred[j] = T.simd.vcmp(values, quartiles[j], full, "lt")
                        masses[j, a] = T.simd.vadd(masses[j, a], weights, pred[j], "MODE_MERGING")
                    if include_count_bound:
                        pred[3] = T.simd.vcmp(values, quartiles[3], full, "lt")
                        count_bound_mass[a] = T.simd.vadd(count_bound_mass[a], weights, pred[3], "MODE_MERGING")
            for j in T.unroll(3, explicit=True):
                if ACC_GROUPS == 2:
                    masses[j, 0] = T.simd.vadd(masses[j, 0], masses[j, 1], full)
                # Compensate the reduction across chunks, outside the vocabulary loop.
                prev = T.simd.vld(masses_ub[3 + j], "BRC_B32")
                offset = T.simd.vld(stats_ub[3 + j], "BRC_B32")
                addend = T.simd.vsub(T.simd.vcadd(masses[j, 0], full), offset, full)
                total = T.simd.vadd(prev, addend, full)
                lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
                T.simd.vsts(stats_ub[3 + j], lost, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[3 + j], total, one, "ONEPT_B32")
            if include_count_bound:
                if ACC_GROUPS == 2:
                    count_bound_mass[0] = T.simd.vadd(count_bound_mass[0], count_bound_mass[1], full)
                prev = T.simd.vld(masses_ub[7], "BRC_B32")
                offset = T.simd.vld(stats_ub[6], "BRC_B32")
                addend = T.simd.vsub(T.simd.vcadd(count_bound_mass[0], full), offset, full)
                total = T.simd.vadd(prev, addend, full)
                lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
                T.simd.vsts(stats_ub[6], lost, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[7], total, one, "ONEPT_B32")

    @T.macro
    def build_top_p_mask(
        logits: T.Buffer,
        row: T.int64,
        chunk_base: T.int32,
        length: T.int32,
        work_ub: T.Buffer,
        boundary: T.float32,
        remaining: T.int32,
        count_prefix_ub: T.Buffer,
        counts_ub: T.Buffer,
    ) -> None:
        T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            zero_i32 = T.simd.vdup(0, T.int32, full)
            one_i32 = T.simd.vdup(1, T.int32, full)
            boundary_vec = T.simd.vdup(boundary, T.float32, full)
            count_vec = T.simd.alloc_var(T.int32)
            count_vec = zero_i32
            for vector in T.serial(length // VL):
                base = vector * VL
                raw_logits = T.simd.vld(work_ub[base])
                equal = T.simd.vcmp(raw_logits, boundary_vec, full, "eq")
                T.simd.vsts(
                    count_prefix_ub[base],
                    T.simd.vsel(one_i32, zero_i32, equal),
                    full,
                    "PK_B32",
                )
                count_vec = T.simd.vadd(count_vec, one_i32, equal, "MODE_MERGING")
            T.simd.vsts(counts_ub[0], T.simd.vcadd(count_vec, full), one, "ONEPT_B32")

        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            # Equal-value modes: discard all, keep all, keep a high-ID suffix.
            chunk_state = T.alloc_var(T.int32, 1)
            chunk_state = T.Select(
                remaining <= 0,
                0,
                T.Select(remaining >= counts_ub[0], 1, 2),
            )
            if chunk_state == 2:
                inclusive_scan(T.int32, count_prefix_ub, length)
                T.simd.mem_bar("VST_VLD")
            boundary_vec = T.simd.vdup(boundary, T.float32, full)
            neg_inf_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
            # Chunks are visited from the highest token IDs down, so the
            # remaining quota keeps the highest-ID boundary ties.
            cutoff_vec = T.simd.vdup(counts_ub[0] - remaining, T.int32, full)
            for vector in T.serial(length // VL):
                base = vector * VL
                raw_logits = T.simd.vld(work_ub[base])
                above = T.simd.vcmp(raw_logits, boundary_vec, full, "gt")
                equal = T.simd.vcmp(raw_logits, boundary_vec, full, "eq")
                keep = T.simd.alloc_var(T.bool)
                if chunk_state == 1:
                    keep = T.simd.vcmp(raw_logits, boundary_vec, full, "ge")
                elif chunk_state == 2:
                    rank = T.reinterpret(
                        "int32x64",
                        T.simd.vld(count_prefix_ub[base], "UNPK_B16"),
                    )
                    keep = T.simd.vor(  # codespell:ignore vor
                        above,
                        T.simd.vand(equal, T.simd.vcmp(rank, cutoff_vec, full, "gt"), full),
                        full,
                    )
                else:
                    keep = above
                T.simd.vsts(work_ub[base], T.simd.vsel(raw_logits, neg_inf_vec, keep), full)
        counts_ub[1] = T.max(0, remaining - counts_ub[0])

    @T.prim_func
    def _pure_top_p(
        logits: T.StridedTensor(
            (num_rows, vocab_size),
            (logits_stride, 1),
            T.float32,
        ),
        top_p: T.StridedTensor((num_rows,), (p_stride,), T.float32),
        output: T.StridedTensor((num_rows, vocab_size), (output_stride, 1), T.float32),
    ) -> None:
        with T.Kernel(num_rows) as row:
            work_ub = T.alloc_shared((BD,), T.float32)
            counts_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            bounds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            quartiles_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            masses_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            search_bounds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            search_quartiles_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            boundary_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            # Top-p stats: row max, total compensation, three probe
            # compensations, and the true row minimum.
            stats_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            count_prefix_ub = T.alloc_shared((BD,), T.uint16)
            T.annotate_buffer_versions({work_ub: NUM_STAGES})

            neg_inf = T.float32(float("-inf"))
            pos_inf = T.float32(float("inf"))
            requested_top_p = T.alloc_var(T.float32, 1.0)
            requested_top_p = top_p[row]
            # Disable top-p at p >= 1 to retain tokens whose exp weights underflow to zero.
            top_p_active = requested_top_p < 1.0
            need_final = T.alloc_var(T.bool, True)

            with T.SimdVF():
                full = T.simd.pset(FP32_BITS)
                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                zero_f32 = T.simd.vdup(0.0, T.float32, full)
                zero_i32 = T.simd.vdup(0, T.int32, full)
                T.simd.vsts(stats_ub[0], zero_f32, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[0], zero_f32, one, "ONEPT_B32")
                T.simd.vsts(counts_ub[1], zero_i32, one, "ONEPT_B32")
            stats_ub[0] = neg_inf
            stats_ub[7] = pos_inf
            # The global extrema provide an exact bracket for the ordered keys.
            for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                chunk_base = chunk * BD
                length = T.min(BD, vocab_size - chunk_base)
                load_logits_chunk(logits, row, chunk_base, length, work_ub)
                with T.SimdVF():
                    full = T.simd.pset(FP32_BITS)
                    one = T.simd.pset(FP32_BITS, "PAT_VL1")
                    previous_max = T.simd.vld(stats_ub[0], "BRC_B32")
                    chunk_min = T.simd.alloc_var(T.float32)
                    chunk_min = T.simd.vld(stats_ub[7], "BRC_B32")
                    chunk_max = T.simd.alloc_var(T.float32)
                    chunk_max = T.simd.vdup(neg_inf, T.float32, full)
                    neg_inf_vec = T.simd.vdup(neg_inf, T.float32, full)
                    for vector in T.serial(length // VL):
                        values = T.simd.vld(work_ub[vector * VL])
                        not_nan = T.simd.vcmp(values, values, full, "eq")
                        values = T.simd.vsel(values, neg_inf_vec, not_nan)
                        chunk_max = T.simd.vmax(chunk_max, values, full)
                        chunk_min = T.simd.vmin(chunk_min, values, full)
                    chunk_max = T.simd.vdupv(
                        T.simd.vcmax(chunk_max, full),
                        full,
                        "POS_LOWEST",
                    )
                    T.simd.vsts(stats_ub[7], T.simd.vcmin(chunk_min, full), one, "ONEPT_B32")
                    new_max = T.simd.vmax(previous_max, chunk_max, full)
                    T.simd.vsts(stats_ub[0], new_max, one, "ONEPT_B32")
            T.device_assert(stats_ub[0] == stats_ub[0], "NaN logits are not supported")

            boundary_ub[0] = neg_inf
            if top_p_active:
                # Group by raw logit. Use exp weights only to measure the
                # discarded tail. Mass slots hold the total, budget, lower
                # bound, three probes, and upper bound, respectively.
                stats_ub[2] = 0.0
                for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                    chunk_base = chunk * BD
                    length = T.min(BD, vocab_size - chunk_base)
                    load_logits_chunk(logits, row, chunk_base, length, work_ub)
                    accumulate_top_p_stats(0, length // VL, work_ub, stats_ub, masses_ub)

                # At p=0 retain one maximum, even for very large tied rows.
                masses_ub[1] = T.if_then_else(
                    requested_top_p <= 0.0, T.max(0.0, masses_ub[0] - 1.0), (1.0 - requested_top_p) * masses_ub[0]
                )
                # Ordered int32 keys cover both signs without a pivot.
                # Negative values use -abs(bits); both zero encodings map to 0.
                min_bits = T.reinterpret("int32", stats_ub[7])
                max_bits = T.reinterpret("int32", stats_ub[0])
                search_bounds_ub[0] = T.if_then_else(min_bits < 0, -(min_bits & FLOAT_ABS_MASK), min_bits)
                max_key = T.if_then_else(max_bits < 0, -(max_bits & FLOAT_ABS_MASK), max_bits)
                search_bounds_ub[1] = max_key + 1
                masses_ub[2] = 0.0
                masses_ub[6] = masses_ub[0]
                bounds_ub[0] = stats_ub[7]
                if requested_top_p <= 0.0:
                    search_bounds_ub[0] = max_key
                    bounds_ub[0] = stats_ub[0]
                with T.SimdVF():
                    full = T.simd.pset(FP32_BITS)
                    one = T.simd.pset(FP32_BITS, "PAT_VL1")
                    pivot = T.simd.vld(bounds_ub[0], "BRC_B32")
                    maximum = T.simd.vld(stats_ub[0], "BRC_B32")
                    floor_weight = T.simd.vexp(T.simd.vsub(pivot, maximum, full), full)
                    T.simd.vsts(bounds_ub[2], floor_weight, one, "ONEPT_B32")
                search_quartiles_ub[3] = search_bounds_ub[0]
                search_quartiles_ub[4] = 0
                with T.SimtVF(threads=1):
                    if masses_ub[1] > 0.0:
                        count_bound = stats_ub[0] + T.log(masses_ub[1] / T.float32(COUNT_BOUND_MARGIN * vocab_size))
                        count_bound_bits = T.reinterpret("int32", count_bound)
                        count_bound_key = T.if_then_else(
                            count_bound_bits < 0,
                            -(count_bound_bits & FLOAT_ABS_MASK),
                            count_bound_bits,
                        )
                        if count_bound_key > search_bounds_ub[0] and count_bound_key < search_bounds_ub[1]:
                            search_quartiles_ub[3] = count_bound_key
                            search_quartiles_ub[4] = 1
                # Stop if the discard budget cannot cover even one candidate at the floor.
                partition_done = T.alloc_var(T.bool, requested_top_p > 0.0 and masses_ub[0] <= 0.0)
                search_active = T.alloc_var(
                    T.bool,
                    not partition_done
                    and T.cast(search_bounds_ub[1], T.int64) - T.cast(search_bounds_ub[0], T.int64) > 1,
                )
                # TODO: Remove enable_offset once TileLang encodes the
                # disable-offset span constraint without pairwise inequalities.
                for _ in T.serial(MAX_SEARCH_ROUNDS, annotations={"enable_offset": True}):
                    if search_active:
                        with T.SimdVF():
                            full = T.simd.pset(FP32_BITS)
                            zero = T.simd.vdup(0.0, T.float32, full)
                            one = T.simd.pset(FP32_BITS, "PAT_VL1")
                            for j in T.unroll(3, explicit=True):
                                T.simd.vsts(masses_ub[3 + j], zero, one, "ONEPT_B32")
                                T.simd.vsts(stats_ub[3 + j], zero, one, "ONEPT_B32")
                            if search_quartiles_ub[4] != 0:
                                T.simd.vsts(masses_ub[7], zero, one, "ONEPT_B32")
                                T.simd.vsts(stats_ub[6], zero, one, "ONEPT_B32")
                        # A cross-zero key span may exceed INT32_MAX.
                        left = T.cast(search_bounds_ub[0], T.int64)
                        right = T.cast(search_bounds_ub[1], T.int64)
                        width = right - left
                        step = (width + 3) >> 2
                        quartile = left + step
                        search_quartiles_ub[0] = T.cast(quartile, T.int32)
                        search_quartiles_ub[1] = T.cast(quartile + step, T.int32)
                        search_quartiles_ub[2] = T.cast(right - step, T.int32)
                        make_thresholds(search_quartiles_ub, quartiles_ub)
                        if search_quartiles_ub[4] != 0:
                            for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                                chunk_base = chunk * BD
                                length = T.min(BD, vocab_size - chunk_base)
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                accumulate_top_p_masses(
                                    0,
                                    length // VL,
                                    True,
                                    quartiles_ub,
                                    work_ub,
                                    stats_ub,
                                    masses_ub,
                                )
                        else:
                            for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                                chunk_base = chunk * BD
                                length = T.min(BD, vocab_size - chunk_base)
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                accumulate_top_p_masses(
                                    0,
                                    length // VL,
                                    False,
                                    quartiles_ub,
                                    work_ub,
                                    stats_ub,
                                    masses_ub,
                                )
                        left_hit = masses_ub[3] <= masses_ub[1]
                        middle_hit = masses_ub[4] <= masses_ub[1]
                        right_hit = masses_ub[5] <= masses_ub[1]
                        search_bounds_ub[0] = T.if_then_else(
                            left_hit,
                            T.if_then_else(
                                middle_hit,
                                T.if_then_else(
                                    right_hit,
                                    search_quartiles_ub[2],
                                    search_quartiles_ub[1],
                                ),
                                search_quartiles_ub[0],
                            ),
                            search_bounds_ub[0],
                        )
                        bounds_ub[0] = T.if_then_else(
                            left_hit,
                            T.if_then_else(
                                middle_hit,
                                T.if_then_else(right_hit, quartiles_ub[2], quartiles_ub[1]),
                                quartiles_ub[0],
                            ),
                            bounds_ub[0],
                        )
                        masses_ub[2] = T.if_then_else(
                            left_hit,
                            T.if_then_else(
                                middle_hit,
                                T.if_then_else(right_hit, masses_ub[5], masses_ub[4]),
                                masses_ub[3],
                            ),
                            masses_ub[2],
                        )
                        search_bounds_ub[1] = T.if_then_else(
                            left_hit,
                            T.if_then_else(
                                middle_hit,
                                T.if_then_else(
                                    right_hit,
                                    search_bounds_ub[1],
                                    search_quartiles_ub[2],
                                ),
                                search_quartiles_ub[1],
                            ),
                            search_quartiles_ub[0],
                        )
                        masses_ub[6] = T.if_then_else(
                            left_hit,
                            T.if_then_else(
                                middle_hit,
                                T.if_then_else(right_hit, masses_ub[6], masses_ub[5]),
                                masses_ub[4],
                            ),
                            masses_ub[3],
                        )
                        if search_quartiles_ub[4] != 0:
                            if (
                                search_quartiles_ub[3] > search_bounds_ub[0]
                                and search_quartiles_ub[3] < search_bounds_ub[1]
                            ):
                                if masses_ub[7] <= masses_ub[1]:
                                    search_bounds_ub[0] = search_quartiles_ub[3]
                                    bounds_ub[0] = quartiles_ub[3]
                                    masses_ub[2] = masses_ub[7]
                                else:
                                    search_bounds_ub[1] = search_quartiles_ub[3]
                                    masses_ub[6] = masses_ub[7]
                            search_quartiles_ub[4] = 0
                        with T.SimdVF():
                            full = T.simd.pset(FP32_BITS)
                            one = T.simd.pset(FP32_BITS, "PAT_VL1")
                            pivot = T.simd.vld(bounds_ub[0], "BRC_B32")
                            maximum = T.simd.vld(stats_ub[0], "BRC_B32")
                            floor_weight = T.simd.vexp(T.simd.vsub(pivot, maximum, full), full)
                            T.simd.vsts(bounds_ub[2], floor_weight, one, "ONEPT_B32")
                        # The remaining budget cannot remove any kept token.
                        slack = masses_ub[1] - masses_ub[2]
                        partition_done = slack >= 0.0 and slack < bounds_ub[2]
                        search_active = (
                            not partition_done
                            and T.cast(search_bounds_ub[1], T.int64) - T.cast(search_bounds_ub[0], T.int64) > 1
                        )
                # Most rows end between distinct logits. Use the raw threshold directly.
                if not partition_done:
                    need_final = False
                if partition_done:
                    boundary_ub[0] = bounds_ub[0]
                else:
                    counts_ub[1] = 0
                    if requested_top_p <= 0.0:
                        counts_ub[1] = 1
                    elif bounds_ub[2] > 0.0:
                        with T.SimtVF(threads=1):
                            counts_ub[1] = T.max(
                                1, T.cast(T.ceil((masses_ub[6] - masses_ub[1]) / bounds_ub[2]), T.int32)
                            )

                    for chunk_index in T.serial(N_CHUNKS):
                        # Consume the boundary-tie quota from the highest token
                        # IDs down, which keeps the retained tie set deterministic.
                        chunk = N_CHUNKS - 1 - chunk_index
                        chunk_base = chunk * BD
                        chunk_len = T.min(BD, vocab_size - chunk_base)
                        build_top_p_mask(
                            logits,
                            row,
                            chunk_base,
                            chunk_len,
                            work_ub,
                            bounds_ub[0],
                            counts_ub[1],
                            count_prefix_ub,
                            counts_ub,
                        )
                        T.copy(work_ub[:chunk_len], output[row, chunk_base : chunk_base + chunk_len])
                    T.device_assert(counts_ub[1] <= 0, "Top-p mask retained fewer boundary ties than requested")

            # Restore original logits and materialize the final masked logits.
            # Tie rows already wrote their output from build_top_p_mask.
            if need_final:
                for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                    chunk_base = chunk * BD
                    length = T.min(BD, vocab_size - chunk_base)
                    load_logits_chunk(logits, row, chunk_base, length, work_ub)
                    if top_p_active:
                        with T.SimdVF():
                            full = T.simd.pset(FP32_BITS)
                            neg_inf_vec = T.simd.vdup(neg_inf, T.float32, full)
                            threshold = T.simd.vld(boundary_ub[0], "BRC_B32")
                            for vector in T.serial(length // VL):
                                values = T.simd.vld(work_ub[vector * VL])
                                keep = T.simd.vcmp(values, threshold, full, "ge")
                                T.simd.vsts(work_ub[vector * VL], T.simd.vsel(values, neg_inf_vec, keep), full)
                    T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])

    return _pure_top_p
