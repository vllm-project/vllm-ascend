# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from DeepInfer and vllm-ascend PR #25407.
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
MASK_WORDS_PER_VECTOR = 4
SCAN_STEPS = VECTOR_WIDTH.bit_length() - 1
SEARCH_BITS_PER_ROUND = 2
MAX_SEARCH_ROUNDS = FP32_BITS // SEARCH_BITS_PER_ROUND
DEFAULT_CHUNK_ELEMENTS = 8192
MAX_PIPELINE_STAGES = 2
MAX_PREFIX_COUNT = (1 << (UINT16_BYTES * 8)) - 1
POSITIVE_INFINITY_BITS = 0x7F800000
ONE_BITS = 0x3F800000
NEGATIVE_ONE_KEY = POSITIVE_INFINITY_BITS - ONE_BITS
SCALAR_STATE_BUFFERS = 9


@cache
def _ub_layout(vocab_size: int) -> tuple[int, int, int, int, int]:
    """Return (chunk, mask words, pipeline stages, required and available UB bytes)."""
    chunk = min(DEFAULT_CHUNK_ELEMENTS, max(VECTOR_WIDTH, tilelang.next_power_of_2(vocab_size)))
    mask_words = vocab_size // VECTOR_WIDTH * MASK_WORDS_PER_VECTOR
    fixed = mask_words * FP32_BYTES + SCALAR_STATE_BUFFERS * SCALAR_BUFFER_ELEMENTS * FP32_BYTES + chunk * UINT16_BYTES
    stage = chunk * FP32_BYTES
    available = tile_kernels.get_max_ub_per_vector_core(use_simt=True)
    stages = min(MAX_PIPELINE_STAGES, (available - fixed) // stage)
    return chunk, mask_words, stages, fixed + stage, available


def supports_vocab_size(vocab_size: int) -> bool:
    """Whether one pipeline stage of a row fits in the vector-core UB."""
    return vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0 and _ub_layout(vocab_size)[2] >= 1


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


def make_top_k_top_p_jit():
    """Give each worker its own lazy factory and native call cache."""
    return tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={
            tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )(_build_top_k_top_p)


def _build_top_k_top_p(
    vocab_size: int,
    has_top_p: bool = True,
    has_top_k: bool = True,
    top_k_dtype: str = "int32",
) -> Any:
    """Apply vLLM top-k followed by renormalized top-p without sorting.

    Top-k uses an exact FP32-logit bit search and keeps every boundary tie.
    Top-p compares raw logits, accumulating only mass below each threshold.
    The discard budget is (1 - p) * sum(top-k weights).
    A deterministic high-token-ID suffix resolves a top-p boundary tie.
    """
    assert top_k_dtype in ("int32", "int64")
    assert vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0

    num_rows = T.dynamic("num_rows")
    logits_stride = T.dynamic("logits_stride")
    p_stride = T.dynamic("p_stride") if has_top_p else 1
    k_stride = T.dynamic("k_stride") if has_top_k else 1
    output_stride = T.dynamic("output_stride")

    VL = VECTOR_WIDTH
    BD, MASK_WORDS, NUM_STAGES, required_ub_bytes, ub_bytes = _ub_layout(vocab_size)
    assert BD <= MAX_PREFIX_COUNT
    N_CHUNKS = T.ceildiv(vocab_size, BD)
    # Keep the three largest logits of each lane in each chunk, without
    # reducing pipeline depth. The first two vectors are also used by top-p.
    CANDIDATE_VECS = 3 * N_CHUNKS
    # Append one third-place maximum per chunk, rounded to a 32-byte UB block.
    THIRD_MAX_OFFSET = CANDIDATE_VECS * VL
    bound_elems = T.ceildiv(N_CHUNKS, SCALAR_BUFFER_ELEMENTS) * SCALAR_BUFFER_ELEMENTS
    CACHE_ELEMS = THIRD_MAX_OFFSET + (bound_elems if has_top_p else 0)
    pipeline_bytes = required_ub_bytes + (NUM_STAGES - 1) * BD * FP32_BYTES
    CACHE_K = has_top_k and N_CHUNKS >= 4 and pipeline_bytes + CACHE_ELEMS * FP32_BYTES <= ub_bytes
    # Split reductions between two accumulators when the last chunk is even.
    ACC_GROUPS = 2 if vocab_size % (2 * VL) == 0 else 1
    assert NUM_STAGES >= 1, (
        f"top_k_top_p with {vocab_size=} needs {required_ub_bytes} bytes of UB for one stage, got {ub_bytes}"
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
    def make_top_k_thresholds(
        negative_region: T.bool,
        raw_quartiles: T.Buffer,
        thresholds: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            for j in T.unroll(3, explicit=True):
                raw = T.simd.alloc_var(T.int32)
                raw = T.simd.vld(raw_quartiles[j], "BRC_B32")
                if negative_region:
                    # key = INF_BITS - abs(logit_bits), ordered like negative logits.
                    raw = T.simd.vsub(T.simd.vdup(POSITIVE_INFINITY_BITS, T.int32, full), raw, full)
                values = T.simd.alloc_var(T.float32)
                values = T.reinterpret("float32x64", raw)
                if negative_region:
                    values = T.simd.vmuls(values, -1.0, full)
                T.simd.vsts(thresholds[j], values, one, "ONEPT_B32")

    @T.macro
    def accumulate_top_k_counts(
        num_vecs: T.int32,
        thresholds: T.Buffer,
        work_ub: T.Buffer,
        counts_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            counts = T.simd.alloc_local((3,), T.float32)
            pred = T.simd.alloc_local((3,), T.bool)
            one_count = T.simd.vdup(1.0, T.float32, full)
            for j in T.unroll(3, explicit=True):
                counts[j] = T.simd.vdup(0.0, T.float32, full)
            for vector in T.serial(num_vecs):
                values = T.simd.vld(work_ub[vector * VL])
                for j in T.unroll(3, explicit=True):
                    threshold = T.simd.vld(thresholds[j], "BRC_B32")
                    pred[j] = T.simd.vcmp(values, threshold, full, "ge")
                    counts[j] = T.simd.vadd(counts[j], one_count, pred[j], "MODE_MERGING")
            for j in T.unroll(3, explicit=True):
                count = T.simd.vcvt(T.simd.vcadd(counts[j], full), T.int32, full, round="ROUND_Z")
                total = T.simd.vadd(T.simd.vld(counts_ub[3 + j], "BRC_B32"), count, full)
                T.simd.vsts(counts_ub[3 + j], total, one, "ONEPT_B32")

    @T.macro
    def accumulate_top_p_stats(
        offset_elems: T.int32,
        num_vecs: T.int32,
        work_ub: T.Buffer,
        stats_ub: T.Buffer,
        top_k_thresholds_ub: T.Buffer,
        masses_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            max_value = T.simd.vld(stats_ub[0], "BRC_B32")
            threshold = T.simd.vld(top_k_thresholds_ub[0], "BRC_B32")
            zero = T.simd.vdup(0.0, T.float32, full)
            mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            negative_mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            low_mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            below_unit_mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            for a in T.unroll(ACC_GROUPS, explicit=True):
                mass[a] = zero
                negative_mass[a] = zero
                below_unit_mass[a] = zero
                low_mass[a] = zero
            for group in T.serial(num_vecs // ACC_GROUPS):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    values = T.simd.vld(work_ub[offset_elems + (group * ACC_GROUPS + a) * VL])
                    eligible = T.simd.alloc_var(T.bool)
                    eligible = T.simd.vcmp(values, threshold, full, "ge")
                    finite = T.simd.vcmps(values, T.float32(float("-inf")), full, "ne")
                    eligible = T.simd.vand(eligible, finite, full)
                    shifted = T.simd.vsub(values, max_value, full)
                    weights = T.simd.alloc_var(T.float32)
                    weights = T.simd.vexp(shifted, eligible)
                    weights = T.simd.vsel(weights, zero, eligible)
                    low = T.simd.vcmps(values, -1.0, full, "lt")
                    low_mass[a] = T.simd.vadd(low_mass[a], weights, low, "MODE_MERGING")
                    below_unit = T.simd.vcmps(values, 1.0, full, "lt")
                    below_unit_mass[a] = T.simd.vadd(below_unit_mass[a], weights, below_unit, "MODE_MERGING")
                    below_zero = T.simd.vcmp(values, zero, full, "lt")
                    negative_mass[a] = T.simd.vadd(negative_mass[a], weights, below_zero, "MODE_MERGING")
                    mass[a] = T.simd.vadd(mass[a], weights, full)
            if ACC_GROUPS == 2:
                low_mass[0] = T.simd.vadd(low_mass[0], low_mass[1], full)
                mass[0] = T.simd.vadd(mass[0], mass[1], full)
                negative_mass[0] = T.simd.vadd(negative_mass[0], negative_mass[1], full)
                below_unit_mass[0] = T.simd.vadd(below_unit_mass[0], below_unit_mass[1], full)
            prev = T.simd.vld(masses_ub[0], "BRC_B32")
            offset = T.simd.vld(stats_ub[2], "BRC_B32")
            addend = T.simd.vsub(T.simd.vcadd(mass[0], full), offset, full)
            total = T.simd.vadd(prev, addend, full)
            lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
            T.simd.vsts(stats_ub[2], lost, one, "ONEPT_B32")
            T.simd.vsts(masses_ub[0], total, one, "ONEPT_B32")
            low_sum = T.simd.vadd(T.simd.vld(stats_ub[6], "BRC_B32"), T.simd.vcadd(low_mass[0], full), full)
            T.simd.vsts(stats_ub[6], low_sum, one, "ONEPT_B32")
            unit_sum = T.simd.vadd(T.simd.vld(stats_ub[1], "BRC_B32"), T.simd.vcadd(below_unit_mass[0], full), full)
            T.simd.vsts(stats_ub[1], unit_sum, one, "ONEPT_B32")
            neg_sum = T.simd.vadd(T.simd.vld(masses_ub[7], "BRC_B32"), T.simd.vcadd(negative_mass[0], full), full)
            T.simd.vsts(masses_ub[7], neg_sum, one, "ONEPT_B32")

    @T.macro
    def accumulate_top_p_masses(
        offset_elems: T.int32,
        num_vecs: T.int32,
        quartiles_ub: T.Buffer,
        work_ub: T.Buffer,
        stats_ub: T.Buffer,
        thresholds_ub: T.Buffer,
        masses_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            masses = T.simd.alloc_local((3, ACC_GROUPS), T.float32)
            pred = T.simd.alloc_local((3,), T.bool)
            quartiles = T.simd.alloc_local((3,), T.float32)
            for j in T.unroll(3, explicit=True):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    masses[j, a] = T.simd.vdup(0.0, T.float32, full)
                quartiles[j] = T.simd.vld(quartiles_ub[j], "BRC_B32")
            maximum = T.simd.vld(stats_ub[0], "BRC_B32")
            kth = T.simd.vld(thresholds_ub[0], "BRC_B32")
            for group in T.serial(num_vecs // ACC_GROUPS):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    values = T.simd.vld(work_ub[offset_elems + (group * ACC_GROUPS + a) * VL])
                    weights = T.simd.alloc_var(T.float32)
                    weights = T.simd.vexp(T.simd.vsub(values, maximum, full), full)
                    if has_top_k:
                        valid = T.simd.vcmp(values, kth, full, "ge")
                        weights = T.simd.vsel(weights, T.simd.vdup(0.0, T.float32, full), valid)
                    for j in T.unroll(3, explicit=True):
                        pred[j] = T.simd.vcmp(values, quartiles[j], full, "lt")
                        masses[j, a] = T.simd.vadd(masses[j, a], weights, pred[j], "MODE_MERGING")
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

    @T.macro
    def build_top_p_mask(
        logits: T.Buffer,
        row: T.int64,
        chunk_base: T.int32,
        length: T.int32,
        work_ub: T.Buffer,
        boundary: T.float32,
        remaining: T.int32,
        partition_done: T.bool,
        count_prefix_ub: T.Buffer,
        counts_ub: T.Buffer,
        mask_ub: T.Buffer,
    ) -> None:
        T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
        if not partition_done:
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
            if not partition_done:
                chunk_state = T.Select(
                    remaining <= 0,
                    0,
                    T.Select(remaining >= counts_ub[0], 1, 2),
                )
            if chunk_state == 2:
                inclusive_scan(T.int32, count_prefix_ub, length)
                T.simd.mem_bar("VST_VLD")
            boundary_vec = T.simd.vdup(boundary, T.float32, full)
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
                T.simd.pst(
                    mask_ub[(chunk_base + base) // VL * MASK_WORDS_PER_VECTOR],
                    keep,
                    "PK",
                )
        if not partition_done:
            counts_ub[1] = T.max(0, remaining - counts_ub[0])

    @T.prim_func
    def _top_k_top_p(
        logits: T.StridedTensor(
            (num_rows, vocab_size),
            (logits_stride, 1),
            T.float32,
        ),
        top_p: T.StridedTensor((num_rows,), (p_stride,), T.float32),
        top_k: T.StridedTensor((num_rows,), (k_stride,), top_k_dtype),
        output: T.StridedTensor((num_rows, vocab_size), (output_stride, 1), T.float32),
    ) -> None:
        with T.Kernel(num_rows) as row:
            work_ub = T.alloc_shared((BD,), T.float32)
            candidates_ub = T.alloc_shared((CACHE_ELEMS if CACHE_K else VL,), T.float32)
            mask_ub = T.alloc_shared((MASK_WORDS,), T.uint32)
            counts_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            bounds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            quartiles_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            masses_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            top_k_bounds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            top_k_quartiles_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            top_k_thresholds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            # Top-p stats: row max, mass below 1, total compensation, three
            # probe compensations, mass below -1, and min(0, row minimum).
            stats_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            count_prefix_ub = T.alloc_shared((BD,), T.uint16)
            T.annotate_buffer_versions({work_ub: NUM_STAGES})

            neg_inf = T.float32(float("-inf"))
            requested_top_p = T.alloc_var(T.float32, 1.0)
            requested_top_k = T.alloc_var(top_k_dtype, vocab_size)
            if has_top_p:
                requested_top_p = top_p[row]
            if has_top_k:
                requested_top_k = top_k[row]
            # Disable top-p at p >= 1 to retain tokens whose exp weights underflow to zero.
            top_p_active = has_top_p and requested_top_p < 1.0
            top_k_active = has_top_k and 0 < requested_top_k < vocab_size
            filter_active = top_p_active or top_k_active
            need_tie_mask = T.alloc_var(T.bool, False)

            with T.SimdVF():
                full = T.simd.pset(FP32_BITS)
                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                zero_f32 = T.simd.vdup(0.0, T.float32, full)
                zero_i32 = T.simd.vdup(0, T.int32, full)
                T.simd.vsts(stats_ub[0], zero_f32, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[0], zero_f32, one, "ONEPT_B32")
                T.simd.vsts(counts_ub[1], zero_i32, one, "ONEPT_B32")
            stats_ub[0] = neg_inf
            stats_ub[7] = 0.0
            if CACHE_K:
                # Top-p reuses this slot for its probe compensation.
                stats_ub[3] = neg_inf  # Maximum fourth value over all lanes.

            # Global max also determines whether the top-k threshold is negative.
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
                    if CACHE_K:
                        second = T.simd.alloc_var(T.float32)
                        second = T.simd.vdup(neg_inf, T.float32, full)
                        third = T.simd.alloc_var(T.float32)
                        third = T.simd.vdup(neg_inf, T.float32, full)
                        fourth = T.simd.alloc_var(T.float32)
                        fourth = T.simd.vdup(neg_inf, T.float32, full)
                    non_negative_count = T.simd.alloc_var(T.float32)
                    non_negative_count = T.simd.vdup(0.0, T.float32, full)
                    one_count = T.simd.vdup(1.0, T.float32, full)
                    # With top-p enabled even k=1 may need several tied maxima.
                    if CACHE_K and (not top_k_active or (requested_top_k == 1 and not top_p_active)):
                        for vector in T.serial(length // VL):
                            values = T.simd.vld(work_ub[vector * VL])
                            chunk_max = T.simd.vmax(chunk_max, values, full)
                            if has_top_p:
                                chunk_min = T.simd.vmin(chunk_min, values, full)
                    else:
                        for vector in T.serial(length // VL):
                            values = T.simd.vld(work_ub[vector * VL])
                            if CACHE_K:
                                below_first = T.simd.vmin(chunk_max, values, full)
                                below_second = T.simd.vmin(second, below_first, full)
                                fourth = T.simd.vmax(fourth, T.simd.vmin(third, below_second, full), full)
                                third = T.simd.vmax(third, below_second, full)
                                second = T.simd.vmax(second, below_first, full)
                            chunk_max = T.simd.vmax(chunk_max, values, full)
                            if has_top_p:
                                chunk_min = T.simd.vmin(chunk_min, values, full)
                            non_negative = T.simd.vcmps(values, 0.0, full, "ge")
                            non_negative_count = T.simd.vadd(
                                non_negative_count,
                                one_count,
                                non_negative,
                                "MODE_MERGING",
                            )
                    if CACHE_K:
                        # Pack pairs in chunk order for top-p and append the third values for top-k.
                        T.simd.vsts(candidates_ub[2 * chunk * VL], chunk_max, full)
                        T.simd.vsts(candidates_ub[(2 * chunk + 1) * VL], second, full)
                        T.simd.vsts(candidates_ub[(chunk + 2 * N_CHUNKS) * VL], third, full)
                        if has_top_p:
                            T.simd.vsts(
                                candidates_ub[THIRD_MAX_OFFSET + chunk], T.simd.vcmax(third, full), one, "ONEPT_B32"
                            )
                        bound = T.simd.vmax(T.simd.vld(stats_ub[3], "BRC_B32"), fourth, full)
                        T.simd.vsts(stats_ub[3], T.simd.vcmax(bound, full), one, "ONEPT_B32")
                    chunk_max = T.simd.vdupv(
                        T.simd.vcmax(chunk_max, full),
                        full,
                        "POS_LOWEST",
                    )
                    if has_top_p:
                        T.simd.vsts(stats_ub[7], T.simd.vcmin(chunk_min, full), one, "ONEPT_B32")
                    new_max = T.simd.vmax(previous_max, chunk_max, full)
                    T.simd.vsts(stats_ub[0], new_max, one, "ONEPT_B32")
                    count = T.simd.vcvt(
                        T.simd.vcadd(non_negative_count, full),
                        T.int32,
                        full,
                        round="ROUND_Z",
                    )
                    total = T.simd.vadd(T.simd.vld(counts_ub[1], "BRC_B32"), count, full)
                    T.simd.vsts(counts_ub[1], total, one, "ONEPT_B32")
            T.device_assert(stats_ub[0] == stats_ub[0], "NaN logits are not supported")

            if filter_active:
                if requested_top_k == 1:
                    top_k_thresholds_ub[0] = stats_ub[0]
                elif top_k_active:
                    row_k = T.cast(requested_top_k, T.int32)
                    use_candidates = T.alloc_var(T.bool, False)
                    if CACHE_K:
                        with T.SimdVF():
                            full = T.simd.pset(FP32_BITS)
                            one = T.simd.pset(FP32_BITS, "PAT_VL1")
                            bound = T.simd.vld(stats_ub[3], "BRC_B32")
                            valid_count = T.simd.alloc_var(T.int32)
                            valid_count = T.simd.vdup(0, T.int32, full)
                            ones = T.simd.vdup(1, T.int32, full)
                            for i in T.serial(CANDIDATE_VECS):
                                above = T.simd.vcmp(T.simd.vld(candidates_ub[i * VL]), bound, full, "gt")
                                valid_count = T.simd.vadd(valid_count, ones, above, "MODE_MERGING")
                            T.simd.vsts(counts_ub[0], T.simd.vcadd(valid_count, full), one, "ONEPT_B32")
                        # Below or at the bound we may undercount, but the count
                        # must still exceed k to avoid a false exact-k early exit.
                        use_candidates = counts_ub[0] > row_k
                    negative_region = counts_ub[1] < row_k
                    top_k_bounds_ub[0] = 0
                    top_k_bounds_ub[1] = POSITIVE_INFINITY_BITS if negative_region else POSITIVE_INFINITY_BITS + 1
                    search_active = T.alloc_var(T.bool, True)
                    for _ in T.serial(MAX_SEARCH_ROUNDS):
                        if search_active:
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                zero = T.simd.vdup(0, T.int32, full)
                                for j in T.unroll(3, explicit=True):
                                    T.simd.vsts(counts_ub[3 + j], zero, one, "ONEPT_B32")
                                left = T.simd.vld(top_k_bounds_ub[0], "BRC_B32")
                                right = T.simd.vld(top_k_bounds_ub[1], "BRC_B32")
                                width = T.simd.vsub(right, left, full)
                                step = T.simd.vshrs(T.simd.vadds(width, 3, full), 2, full)
                                from_right = T.simd.vsub(right, step, full)
                                quartile = T.simd.vadd(left, step, full)
                                T.simd.vsts(top_k_quartiles_ub[0], quartile, one, "ONEPT_B32")
                                T.simd.vsts(
                                    top_k_quartiles_ub[1],
                                    T.simd.vadd(quartile, step, full),
                                    one,
                                    "ONEPT_B32",
                                )
                                T.simd.vsts(top_k_quartiles_ub[2], from_right, one, "ONEPT_B32")
                            make_top_k_thresholds(negative_region, top_k_quartiles_ub, top_k_thresholds_ub)
                            if CACHE_K and use_candidates:
                                accumulate_top_k_counts(CANDIDATE_VECS, top_k_thresholds_ub, candidates_ub, counts_ub)
                            else:
                                for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                                    chunk_base = chunk * BD
                                    length = T.min(BD, vocab_size - chunk_base)
                                    load_logits_chunk(logits, row, chunk_base, length, work_ub)
                                    accumulate_top_k_counts(
                                        length // VL,
                                        top_k_thresholds_ub,
                                        work_ub,
                                        counts_ub,
                                    )
                            left_hit = counts_ub[3] >= row_k
                            middle_hit = counts_ub[4] >= row_k
                            right_hit = counts_ub[5] >= row_k
                            top_k_bounds_ub[0] = T.if_then_else(
                                left_hit,
                                T.if_then_else(
                                    middle_hit,
                                    T.if_then_else(
                                        right_hit,
                                        top_k_quartiles_ub[2],
                                        top_k_quartiles_ub[1],
                                    ),
                                    top_k_quartiles_ub[0],
                                ),
                                top_k_bounds_ub[0],
                            )
                            top_k_bounds_ub[1] = T.if_then_else(
                                left_hit,
                                T.if_then_else(
                                    middle_hit,
                                    T.if_then_else(
                                        right_hit,
                                        top_k_bounds_ub[1],
                                        top_k_quartiles_ub[2],
                                    ),
                                    top_k_quartiles_ub[1],
                                ),
                                top_k_quartiles_ub[0],
                            )
                            # Exactly k survivors fix the set. A tie spanning k cannot hit this count.
                            exact_k = counts_ub[3] == row_k or counts_ub[4] == row_k or counts_ub[5] == row_k
                            search_active = not exact_k and top_k_bounds_ub[1] - top_k_bounds_ub[0] > 1
                    top_k_quartiles_ub[0] = top_k_bounds_ub[0]
                    make_top_k_thresholds(negative_region, top_k_quartiles_ub, top_k_thresholds_ub)
                else:
                    top_k_thresholds_ub[0] = neg_inf

                if top_p_active:
                    # A chunk with at most two eligible values per lane has the same
                    # FP32 lane sums in either order. Only rescan overflowing chunks.
                    # Use the same candidate pairs for normalization and probes.
                    # Group by raw logit. Use exp weights only to measure the
                    # discarded tail. The sign pivot keeps the bit-key span in int32.
                    # Mass slots hold the total, budget, lower bound, three
                    # probes, upper bound, and mass below zero, respectively.
                    masses_ub[7] = 0.0
                    stats_ub[1] = 0.0
                    stats_ub[2] = 0.0
                    stats_ub[6] = 0.0
                    for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                        if (
                            CACHE_K
                            and top_k_active
                            and top_k_thresholds_ub[0] > candidates_ub[THIRD_MAX_OFFSET + chunk]
                        ):
                            accumulate_top_p_stats(
                                2 * chunk * VL, 2, candidates_ub, stats_ub, top_k_thresholds_ub, masses_ub
                            )
                        else:
                            chunk_base = chunk * BD
                            length = T.min(BD, vocab_size - chunk_base)
                            load_logits_chunk(logits, row, chunk_base, length, work_ub)
                            accumulate_top_p_stats(0, length // VL, work_ub, stats_ub, top_k_thresholds_ub, masses_ub)

                    # At p=0 retain one maximum, even for very large tied rows.
                    masses_ub[1] = T.if_then_else(
                        requested_top_p <= 0.0, T.max(0.0, masses_ub[0] - 1.0), (1.0 - requested_top_p) * masses_ub[0]
                    )
                    p_negative = masses_ub[7] > masses_ub[1]
                    # The top-k cut is now fixed. Reuse its integer search
                    # buffers for top-p while keeping the cut in top_k_thresholds_ub.
                    # Natural FP32 landmarks narrow the initial interval using the
                    # masses already collected by the normalization pass. The
                    # upper endpoint is exclusive, while the lower is inclusive.
                    if p_negative:
                        if stats_ub[6] > masses_ub[1]:
                            top_k_bounds_ub[0] = POSITIVE_INFINITY_BITS - T.reinterpret("int32", -stats_ub[7])
                            top_k_bounds_ub[1] = NEGATIVE_ONE_KEY
                            masses_ub[2] = 0.0
                            masses_ub[6] = stats_ub[6]
                            bounds_ub[0] = stats_ub[7]
                        else:
                            top_k_bounds_ub[0] = NEGATIVE_ONE_KEY
                            top_k_bounds_ub[1] = POSITIVE_INFINITY_BITS
                            masses_ub[2] = stats_ub[6]
                            masses_ub[6] = masses_ub[7]
                            bounds_ub[0] = -1.0
                    else:
                        p_at_least_one = stats_ub[1] <= masses_ub[1] and stats_ub[0] >= 1.0
                        top_k_bounds_ub[0] = T.if_then_else(p_at_least_one, ONE_BITS, 0)
                        top_k_bounds_ub[1] = T.if_then_else(
                            p_at_least_one, T.reinterpret("int32", stats_ub[0]) + 1, ONE_BITS
                        )
                        masses_ub[2] = T.if_then_else(p_at_least_one, stats_ub[1], masses_ub[7])
                        masses_ub[6] = T.if_then_else(p_at_least_one, masses_ub[0], stats_ub[1])
                        bounds_ub[0] = T.if_then_else(p_at_least_one, 1.0, 0.0)
                    # No eligible mass lies below the top-k cut.
                    if top_k_active and top_k_thresholds_ub[0] > bounds_ub[0]:
                        bounds_ub[0] = top_k_thresholds_ub[0]
                        top_k_bounds_ub[0] = T.if_then_else(
                            p_negative,
                            POSITIVE_INFINITY_BITS - T.reinterpret("int32", -bounds_ub[0]),
                            T.reinterpret("int32", bounds_ub[0]),
                        )
                    with T.SimdVF():
                        full = T.simd.pset(FP32_BITS)
                        one = T.simd.pset(FP32_BITS, "PAT_VL1")
                        pivot = T.simd.vld(bounds_ub[0], "BRC_B32")
                        maximum = T.simd.vld(stats_ub[0], "BRC_B32")
                        floor_weight = T.simd.vexp(T.simd.vsub(pivot, maximum, full), full)
                        T.simd.vsts(bounds_ub[2], floor_weight, one, "ONEPT_B32")
                    # Stop if the discard budget cannot cover even one candidate at the floor.
                    partition_done = T.alloc_var(
                        T.bool, masses_ub[0] <= 0.0 or (top_k_active and masses_ub[1] < bounds_ub[2])
                    )
                    search_active = T.alloc_var(
                        T.bool, not partition_done and top_k_bounds_ub[1] - top_k_bounds_ub[0] > 1
                    )
                    for _ in T.serial(MAX_SEARCH_ROUNDS):
                        if search_active:
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                zero = T.simd.vdup(0.0, T.float32, full)
                                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                for j in T.unroll(3, explicit=True):
                                    T.simd.vsts(masses_ub[3 + j], zero, one, "ONEPT_B32")
                                    T.simd.vsts(stats_ub[3 + j], zero, one, "ONEPT_B32")
                                left = T.simd.vld(top_k_bounds_ub[0], "BRC_B32")
                                right = T.simd.vld(top_k_bounds_ub[1], "BRC_B32")
                                width = T.simd.vsub(right, left, full)
                                step = T.simd.vshrs(T.simd.vadds(width, 3, full), 2, full)
                                from_right = T.simd.vsub(right, step, full)
                                quartile = T.simd.vadd(left, step, full)
                                T.simd.vsts(top_k_quartiles_ub[0], quartile, one, "ONEPT_B32")
                                T.simd.vsts(
                                    top_k_quartiles_ub[1],
                                    T.simd.vadd(quartile, step, full),
                                    one,
                                    "ONEPT_B32",
                                )
                                T.simd.vsts(top_k_quartiles_ub[2], from_right, one, "ONEPT_B32")
                            make_top_k_thresholds(p_negative, top_k_quartiles_ub, quartiles_ub)
                            for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                                if (
                                    CACHE_K
                                    and top_k_active
                                    and top_k_thresholds_ub[0] > candidates_ub[THIRD_MAX_OFFSET + chunk]
                                ):
                                    accumulate_top_p_masses(
                                        2 * chunk * VL,
                                        2,
                                        quartiles_ub,
                                        candidates_ub,
                                        stats_ub,
                                        top_k_thresholds_ub,
                                        masses_ub,
                                    )
                                else:
                                    chunk_base = chunk * BD
                                    length = T.min(BD, vocab_size - chunk_base)
                                    T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                    accumulate_top_p_masses(
                                        0,
                                        length // VL,
                                        quartiles_ub,
                                        work_ub,
                                        stats_ub,
                                        top_k_thresholds_ub,
                                        masses_ub,
                                    )
                            left_hit = masses_ub[3] <= masses_ub[1]
                            middle_hit = masses_ub[4] <= masses_ub[1]
                            right_hit = masses_ub[5] <= masses_ub[1]
                            top_k_bounds_ub[0] = T.if_then_else(
                                left_hit,
                                T.if_then_else(
                                    middle_hit,
                                    T.if_then_else(
                                        right_hit,
                                        top_k_quartiles_ub[2],
                                        top_k_quartiles_ub[1],
                                    ),
                                    top_k_quartiles_ub[0],
                                ),
                                top_k_bounds_ub[0],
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
                            top_k_bounds_ub[1] = T.if_then_else(
                                left_hit,
                                T.if_then_else(
                                    middle_hit,
                                    T.if_then_else(
                                        right_hit,
                                        top_k_bounds_ub[1],
                                        top_k_quartiles_ub[2],
                                    ),
                                    top_k_quartiles_ub[1],
                                ),
                                top_k_quartiles_ub[0],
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
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                pivot = T.simd.vld(bounds_ub[0], "BRC_B32")
                                maximum = T.simd.vld(stats_ub[0], "BRC_B32")
                                floor_weight = T.simd.vexp(T.simd.vsub(pivot, maximum, full), full)
                                T.simd.vsts(bounds_ub[2], floor_weight, one, "ONEPT_B32")
                            # The remaining budget cannot remove any kept token.
                            slack = masses_ub[1] - masses_ub[2]
                            partition_done = (
                                bounds_ub[0] >= top_k_thresholds_ub[0] and slack >= 0.0 and slack < bounds_ub[2]
                            )
                            search_active = not partition_done and top_k_bounds_ub[1] - top_k_bounds_ub[0] > 1
                    # Most rows end between distinct logits. Use the raw threshold directly.
                    need_tie_mask = not partition_done
                    if partition_done:
                        top_k_thresholds_ub[0] = bounds_ub[0]
                    else:
                        counts_ub[1] = 0
                        if bounds_ub[2] > 0.0:
                            with T.SimtVF(threads=1):
                                counts_ub[1] = T.max(
                                    0, T.cast(T.ceil((masses_ub[6] - masses_ub[1]) / bounds_ub[2]), T.int32)
                                )

                        for chunk_index in T.serial(N_CHUNKS):
                            # Consume the boundary-tie quota from the highest token
                            # IDs down, which keeps the retained tie set deterministic.
                            chunk = N_CHUNKS - 1 - chunk_index
                            build_top_p_mask(
                                logits,
                                row,
                                chunk * BD,
                                T.min(BD, vocab_size - chunk * BD),
                                work_ub,
                                bounds_ub[0],
                                counts_ub[1],
                                partition_done,
                                count_prefix_ub,
                                counts_ub,
                                mask_ub,
                            )
                        T.device_assert(counts_ub[1] <= 0, "Top-p mask retained fewer boundary ties than requested")

            # Restore original logits and materialize the final masked logits.
            for chunk in T.Pipelined(N_CHUNKS, num_stages=NUM_STAGES):
                chunk_base = chunk * BD
                length = T.min(BD, vocab_size - chunk_base)
                load_logits_chunk(logits, row, chunk_base, length, work_ub)
                if filter_active:
                    with T.SimdVF():
                        full = T.simd.pset(FP32_BITS)
                        neg_inf_vec = T.simd.vdup(neg_inf, T.float32, full)
                        threshold = T.simd.vld(top_k_thresholds_ub[0], "BRC_B32")
                        # A row uses either a tie mask or a single threshold.
                        # Select the loop once per chunk to avoid a branch per vector.
                        if need_tie_mask:
                            for vector in T.serial(length // VL):
                                values = T.simd.vld(work_ub[vector * VL])
                                keep = T.simd.pld(mask_ub[(chunk_base // VL + vector) * MASK_WORDS_PER_VECTOR], "US")
                                T.simd.vsts(work_ub[vector * VL], T.simd.vsel(values, neg_inf_vec, keep), full)
                        else:
                            for vector in T.serial(length // VL):
                                values = T.simd.vld(work_ub[vector * VL])
                                keep = T.simd.vcmp(values, threshold, full, "ge")
                                T.simd.vsts(work_ub[vector * VL], T.simd.vsel(values, neg_inf_vec, keep), full)
                T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])

    return _top_k_top_p


# Preserve the standalone DSL entry for direct operator benchmarks.
top_k_top_p_tl = make_top_k_top_p_jit()
