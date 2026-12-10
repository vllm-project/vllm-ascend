/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "lplb_route_variant.h"

/*!
 * \file lplb_solve_kernel.cpp
 * \brief Ascend C direct-launch implementation of ``kernel_solve``
 *        (LPLB commit 0490f79, ``lplb/resources/csrc-tmpl/minilp.cu`` L28-402).
 *
 * Programming model: the CUDA kernel is a cooperative launch of ``n_group``
 * blocks that first scale the workload with a grid-wide barrier and then run
 * one five-step interior-point solve per block.  The port keeps the same two
 * phases but replaces the grid barrier with two stream-ordered launches:
 *
 *  1. :cpp:func:`LplbSolveScaleKernel` (grid = 1) writes
 *     ``global_workload = local_workload / max(local_workload)``.
 *  2. :cpp:func:`LplbSolveGroupsKernel` (grid = ``n_group``) runs one EP group
 *     per block; the launch boundary makes the scaled workload of phase 1
 *     visible to every block without any cross-core synchronisation.
 *
 * The per-group arithmetic is a transcription of the reference: ``dup_w``,
 * ``b``, the ``NC x NV`` constraint matrix (including the Big-M column),
 * ``c``, ``x = 1``, then five iterations of ``ax2 = a x^2``, ``ax2a = ax2 a^T``,
 * ``ax2c = ax2 c``, a ``NC x NC`` solve, ``r = sol a``, ``d = x (c - r)`` with
 * ``alpha = 0.999 / max(d)``, and ``x *= 1 - alpha d``; finally the residual,
 * the availability predicate, the 0.5 fallback and the in-place
 * ``avail_num += available`` accumulation.
 *
 * Deviations from the CUDA source, all required by the confirmed constraints:
 *
 *  * The ``NC x NC`` solve is a partial-pivot Gauss-Jordan elimination built
 *    from Vector-unit primitives (SIMD, no SIMT threads, no device-side
 *    ``double``).
 *  * ``atomicAdd(avail_num, flag)`` becomes ``SetAtomicAdd<int32_t>()`` +
 *    ``DataCopyPad`` + ``DisableDmaAtomic()``; the accumulation is in place and
 *    not reset, as in the reference.
 *  * ``ax2`` is not materialised for all rows at once.  Row ``i`` is built,
 *    contracted against every row of ``a`` and against ``c``, and the results
 *    are moved into the augmented system immediately, which keeps the largest
 *    official geometry (``GROUP_SIZE = 32``, ``DUP_PER_RANK = 2``: ``NC = 96``,
 *    ``NV = 162``) inside the 192 KB unified buffer.
 *  * ``alpha`` is guarded for ``d_max <= 0`` (the reference divides by zero;
 *    the fp64 golden used for verification sets ``alpha = 0`` there).
 *  * The dual residual ``r = A^T sol`` and the residual of one iterative
 *    refinement of the ``NC x NC`` solve are accumulated with compensated
 *    ("double-single") arithmetic; the five-step iteration, the constants and
 *    the fp32 storage of every vector are unchanged.  The reference's plain
 *    fp32 dots leave the last Newton step (``alpha ~ 0.999/d_max`` with
 *    ``d_max ~ 1e-5``) amplifying rounding by ~1e5, which put the analytic
 *    uniform-workload case ~1e-2 away from its fixed point 0.5 instead of the
 *    required 1e-3; with the compensation the same kernel reaches ~1e-6.
 *
 * Structural parameters are compile-time constants per instantiation, covering
 * every confirmed topology: ``(GROUP_SIZE, DUP_PER_RANK)`` in
 * ``{(8,1), (8,2), (16,2), (32,1), (32,2)}``.
 */

#include "kernel_operator.h"

#include "lplb_solve_launch.h"

using namespace AscendC;

namespace {

//: Scratch of the Level-2 reduce APIs; the reduced rows have at most
//: ``NVPad`` (168) elements, the same order as the API guide's 32 KB buffer.
constexpr int32_t kReduceWorkFloats = 8192;

//: Absolute near-singular threshold on the pivot magnitude (design D5); a
//: pivot below it makes the group unavailable instead of propagating NaN.
constexpr float kPivotEps = 1e-12f;
//: ``x *= 1 - 0.999 d`` (``minilp.cu`` L361, ``STEP_SAFETY``).
constexpr float kStepSafety = 0.999f;
//: ``d_max < 0.1`` availability bound (``minilp.cu`` L348, ``DM_AX_LIMIT``).
constexpr float kDmaxLimit = 1.0e-1f;
//: ``0 <= x[Big-M] < 1e-4`` availability bound (``minilp.cu`` L349).
constexpr float kBigMLimit = 1.0e-4f;
//: ``max |a x - b| < 0.05`` availability bound (``minilp.cu`` L350).
constexpr float kResidualLimit = 5.0e-2f;
//: Probability written for an unavailable group (``minilp.cu`` L352).
constexpr float kFallbackProb = 0.5f;
//: Initial primal-dual point ``x = 1`` (``minilp.cu`` L293).
constexpr float kInitialX = 1.0f;
//: Objective coefficient of the balance variable (``minilp.cu`` L286).
constexpr float kObjectiveCoeff = 1.0f;
//: Big-M penalty of the last column (``minilp.cu`` L287).
constexpr float kBigMCoeff = 1000.0f;
//: Sentinel of ``d_max``/``max_residual`` before the first iteration.
constexpr float kUnsetSentinel = 1.0e30f;

//! Byte length of ``count`` elements of ``T`` for the DataCopyPad extent field.
template <typename T>
__aicore__ inline uint32_t ByteSize(int32_t count)
{
    return static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(T)));
}

//! Copy ``count`` elements of a global row into ``dst`` (MTE2).
template <typename T>
__aicore__ inline void CopyIn1D(const LocalTensor<T>& dst, const GlobalTensor<T>& src, int32_t count)
{
    DataCopyExtParams params{1, ByteSize<T>(count), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(dst, src, params, pad);
}

//! Copy ``count`` elements of a local row into ``dst`` (MTE3).
template <typename T>
__aicore__ inline void CopyOut1D(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                 int32_t count)
{
    DataCopyExtParams params{1, ByteSize<T>(count), 0, 0, 0};
    DataCopyPad(dst, src, params);
}

//! Order the pipelines around one shared-buffer hand-over.
template <HardEvent event>
__aicore__ inline void SyncEvent()
{
    const int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(event_id);
    WaitFlag<event>(event_id);
}

// ---------------------------------------------------------------------------
// Compensated ("double-single") scalar arithmetic
//
// The five-step iteration is a Newton method whose last step divides by a
// ``d_max`` that is already ~1e-5, so it amplifies any rounding error of the
// dual residual ``r = A^T sol`` by ~1e5.  With plain fp32 dots the analytic
// uniform-workload case lands ~1e-2 away from its fixed point 0.5, while the
// fp64 golden reaches 1e-9.  ``r`` and the refinement residual are therefore
// accumulated with the error-free transformations of Dekker/Knuth: every
// product and every sum keeps its exact rounding error in a second float, so
// the residual carries ~48 mantissa bits while the solver stays fp32.
//
// The intermediates are ``volatile`` on purpose: a fused multiply-add on
// ``high * high - product`` would round the error term itself and silently
// disable the compensation.
// ---------------------------------------------------------------------------

//! Veltkamp splitter ``2^12 + 1``.
constexpr float kSplitFactor = 4097.0f;

//! ``value == high + low`` exactly, each half fitting 12 mantissa bits.
__aicore__ inline void SplitScalar(float value, float& high, float& low)
{
    volatile float scaled = value * kSplitFactor;
    volatile float gap = scaled - value;
    high = scaled - gap;
    low = value - high;
}

//! Knuth's TwoSum: ``sum + err == lhs + rhs`` exactly.
__aicore__ inline void TwoSumScalar(float lhs, float rhs, float& sum, float& err)
{
    volatile float total = lhs + rhs;
    volatile float back = total - lhs;
    sum = total;
    err = (lhs - (total - back)) + (rhs - back);
}

//! Dekker's TwoProduct: ``prod + err == lhs * rhs`` exactly.
__aicore__ inline void TwoProdScalar(float lhs, float rhs, float& prod, float& err)
{
    volatile float product = lhs * rhs;
    float lhs_hi = 0.0f;
    float lhs_lo = 0.0f;
    float rhs_hi = 0.0f;
    float rhs_lo = 0.0f;
    SplitScalar(lhs, lhs_hi, lhs_lo);
    SplitScalar(rhs, rhs_hi, rhs_lo);
    volatile float hi_hi = lhs_hi * rhs_hi;
    volatile float sum = hi_hi - product;
    volatile float hi_lo = lhs_hi * rhs_lo;
    sum = sum + hi_lo;
    volatile float lo_hi = lhs_lo * rhs_hi;
    sum = sum + lo_hi;
    volatile float lo_lo = lhs_lo * rhs_lo;
    sum = sum + lo_lo;
    prod = product;
    err = sum;
}

//! ``result = sum_k lhs[k] * rhs[k]`` with compensated products and sums.
__aicore__ inline float DsDotScalar(const LocalTensor<float>& lhs, const LocalTensor<float>& rhs,
                                    int32_t count)
{
    float hi = 0.0f;
    float lo = 0.0f;
    for (int32_t k = 0; k < count; ++k) {
        float product = 0.0f;
        float product_err = 0.0f;
        TwoProdScalar(lhs.GetValue(k), rhs.GetValue(k), product, product_err);
        float sum = 0.0f;
        float sum_err = 0.0f;
        TwoSumScalar(hi, product, sum, sum_err);
        hi = sum;
        lo = lo + (sum_err + product_err);
    }
    return hi + lo;
}

//: Vectorised compensated dot products; one-line flip to false restores the
//: scalar loop above (identical bits either way, see CompDotVec).
constexpr bool kVecCompDot = true;
//: Unified-buffer bound of the column-major copy of ``a`` (NVPad * NC floats).
constexpr int32_t kDotTransposeBytes = 32 * 1024;

//! Vector form of ``NC`` parallel ``DsDotScalar(a[i], xe)`` dots, one lane per
//! row ``i``: ``at`` is the column-major copy with ``at[k * NC + i] == a[i][k]``
//! so row ``at[k * NC]`` is one contiguous NC-wide vector.  Every instantiated
//! NC is a multiple of 8, so the NC-wide vector ops are 32 B friendly.  Each
//! lane accumulates over ``k`` in the same order as the scalar dot, so the
//! resulting ``res[i] = hi[i] + lo[i]`` is bit-identical.
//!
//! ``t1..t6`` plus ``t7``/``t8`` form the same eight-slot scratch discipline as
//! :cpp:func:`DualResidualVec`, at NC width; ``hi``/``lo`` are the two NC-wide
//! halves of a 2*NC-wide tensor.
template <int32_t NC, bool BulkSplit>
__aicore__ inline void CompDotVec(const LocalTensor<float>& at, const LocalTensor<float>& xe,
                                  const LocalTensor<float>& res, const LocalTensor<float>& hi,
                                  const LocalTensor<float>& lo, const LocalTensor<float>& t1,
                                  const LocalTensor<float>& t2, const LocalTensor<float>& t3,
                                  const LocalTensor<float>& t4, const LocalTensor<float>& t5,
                                  const LocalTensor<float>& t6, const LocalTensor<float>& t7,
                                  const LocalTensor<float>& t8, int32_t nv, const LocalTensor<float>& split_scratch)
{
    Duplicate<float>(hi, 0.0f, NC);
    Duplicate<float>(lo, 0.0f, NC);
    const int32_t stride = ((nv + 7) / 8) * 8;
    if constexpr (BulkSplit) {
        // Separate each weight once using the original rounded FP32 operations.
        // The primary Gram staging area is dead during this residual evaluation.
        SyncEvent<HardEvent::S_V>();  // the main solve writes sol on the scalar pipe
        const auto wh = split_scratch;
        const auto wl = split_scratch[stride];
        const auto gap = split_scratch[2 * stride];
        Muls<float>(wh, xe, kSplitFactor, nv);
        Sub<float>(gap, wh, xe, nv);
        Sub<float>(wh, wh, gap, nv);
        Sub<float>(wl, xe, wh, nv);
        SyncEvent<HardEvent::V_S>();
    }
    for (int32_t k = 0; k < nv; ++k) {
        const float weight = xe.GetValue(k);
        const LocalTensor<float> lrow = at[k * NC];
        // rhs split (weight broadcast): t5 = w_hi, t6 = w_lo
        if constexpr (BulkSplit) {
            Duplicate<float>(t5, split_scratch.GetValue(k), NC);
            Duplicate<float>(t6, split_scratch.GetValue(stride + k), NC);
        } else {
            Duplicate<float>(t6, weight, NC);
            Muls<float>(t5, t6, kSplitFactor, NC);
            Sub<float>(t7, t5, t6, NC);          // gap
            Sub<float>(t5, t5, t7, NC);          // w_hi
            Sub<float>(t6, t6, t5, NC);          // w_lo
        }
        // lhs split: t3 = l_hi, t4 = l_lo
        Muls<float>(t3, lrow, kSplitFactor, NC);
        Sub<float>(t4, t3, lrow, NC);
        Sub<float>(t3, t3, t4, NC);
        Sub<float>(t4, lrow, t3, NC);
        // TwoProd(lrow, weight): t1 = product, t2 = product_err
        Muls<float>(t1, lrow, weight, NC);
        Mul<float>(t7, t3, t5, NC);          // hi_hi = l_hi * w_hi
        Sub<float>(t2, t7, t1, NC);          // sum = hi_hi - product
        Mul<float>(t7, t3, t6, NC);          // hi_lo = l_hi * w_lo
        Add<float>(t2, t2, t7, NC);
        Mul<float>(t7, t4, t5, NC);          // lo_hi = l_lo * w_hi
        Add<float>(t2, t2, t7, NC);
        Mul<float>(t7, t4, t6, NC);          // lo_lo = l_lo * w_lo
        Add<float>(t2, t2, t7, NC);
        // TwoSum(hi, product=t1): t7 = total, t8 = back; t1 -> err2,
        // t6 (dead after the products) -> total-back, t3 (dead after the
        // splits were consumed) -> err.  t2 keeps product_err throughout.
        Add<float>(t7, hi, t1, NC);
        Sub<float>(t8, t7, hi, NC);          // back
        Sub<float>(t1, t1, t8, NC);          // err2 = product - back
        Sub<float>(t6, t7, t8, NC);          // total - back
        Sub<float>(t3, hi, t6, NC);          // err1 = lhs - (total - back)
        Add<float>(t3, t3, t1, NC);          // err = err1 + err2
        // hi = total; lo += err + product_err
        Adds<float>(hi, t7, 0.0f, NC);
        Add<float>(t1, t3, t2, NC);          // err + product_err
        Add<float>(lo, lo, t1, NC);
    }
    Add<float>(res, hi, lo, NC);
}

//! ``r = A^T sol`` accumulated in double-single (``rhi + rlo`` is the value).
//!
//! Only ``j < nv`` carries the product, but the whole padded width is cleared:
//! ``c - r`` and the ``x`` update run over ``NVPad`` lanes, and a stale NaN in
//! the padding would survive ``0 * NaN`` and be summed into every dot of the
//! next step.
template <int32_t NVPad>
__aicore__ inline void DualResidualDs(const LocalTensor<float>& a, const LocalTensor<float>& sol,
                                      const LocalTensor<float>& rhi, const LocalTensor<float>& rlo,
                                      int32_t nc, int32_t nv)
{
    for (int32_t j = 0; j < NVPad; ++j) {
        rhi.SetValue(j, 0.0f);
        rlo.SetValue(j, 0.0f);
    }
    for (int32_t i = 0; i < nc; ++i) {
        const float weight = sol.GetValue(i);
        const int32_t row = i * NVPad;
        for (int32_t j = 0; j < nv; ++j) {
            float product = 0.0f;
            float product_err = 0.0f;
            TwoProdScalar(a.GetValue(row + j), weight, product, product_err);
            float sum = 0.0f;
            float sum_err = 0.0f;
            TwoSumScalar(rhi.GetValue(j), product, sum, sum_err);
            rhi.SetValue(j, sum);
            rlo.SetValue(j, rlo.GetValue(j) + (sum_err + product_err));
        }
    }
}

//: Vectorised compensated dual residual; one-line flip to false restores the
//: scalar loop above (the bits are identical either way, see below).
constexpr bool kVecDualResidual = true;

//! Vector form of :cpp:func:`DualResidualDs`: per lane ``j`` the sequence of
//! error-free transformations is EXACTLY the scalar one (TwoProd of
//! ``a[i][j] * sol[i]``, then TwoSum into the ``rhi``/``rlo`` accumulators,
//! in the same row order), so the accumulated bits are identical - only the
//! execution moves from ~25k scalar instructions to ~25 vector ops per row.
//! The padding lanes stay exact zero: ``a``'s padding is zeroed at setup and
//! TwoProd(0, w) / TwoSum(0, 0) produce exact zeros.
//!
//! ``t`` is a pool of eight scratch tensors, each at least ``NVPad`` wide and
//! dead at both call sites (dot/tmpv/ax2/d/e/xe/redrow/redc).
template <int32_t NVPad, bool BulkSplit>
__aicore__ inline void DualResidualVec(const LocalTensor<float>& a, const LocalTensor<float>& sol,
                                       const LocalTensor<float>& rhi,
                                       const LocalTensor<float>& rlo, const LocalTensor<float>& t1,
                                       const LocalTensor<float>& t2, const LocalTensor<float>& t3,
                                       const LocalTensor<float>& t4, const LocalTensor<float>& t5,
                                       const LocalTensor<float>& t6, const LocalTensor<float>& t7,
                                       const LocalTensor<float>& t8, int32_t nc, const LocalTensor<float>& split_scratch)
{
    Duplicate<float>(rhi, 0.0f, NVPad);
    Duplicate<float>(rlo, 0.0f, NVPad);
    const int32_t stride = ((nc + 7) / 8) * 8;
    if constexpr (BulkSplit) {
        // Separate each weight once using the original rounded FP32 operations.
        // The primary Gram staging area is dead during this residual evaluation.
        SyncEvent<HardEvent::S_V>();  // the main solve writes sol on the scalar pipe
        const auto wh = split_scratch;
        const auto wl = split_scratch[stride];
        const auto gap = split_scratch[2 * stride];
        Muls<float>(wh, sol, kSplitFactor, nc);
        Sub<float>(gap, wh, sol, nc);
        Sub<float>(wh, wh, gap, nc);
        Sub<float>(wl, sol, wh, nc);
        SyncEvent<HardEvent::V_S>();
    }
    for (int32_t i = 0; i < nc; ++i) {
        const float weight = sol.GetValue(i);
        const LocalTensor<float> arow = a[i * NVPad];
        // rhs split (weight broadcast): t5 = w_hi, t6 = w_lo
        if constexpr (BulkSplit) {
            Duplicate<float>(t5, split_scratch.GetValue(i), NVPad);
            Duplicate<float>(t6, split_scratch.GetValue(stride + i), NVPad);
        } else {
            Duplicate<float>(t6, weight, NVPad);
            Muls<float>(t5, t6, kSplitFactor, NVPad);
            Sub<float>(t7, t5, t6, NVPad);          // gap
            Sub<float>(t5, t5, t7, NVPad);          // w_hi
            Sub<float>(t6, t6, t5, NVPad);          // w_lo
        }
        // lhs split: t3 = l_hi, t4 = l_lo
        Muls<float>(t3, arow, kSplitFactor, NVPad);
        Sub<float>(t4, t3, arow, NVPad);
        Sub<float>(t3, t3, t4, NVPad);
        Sub<float>(t4, arow, t3, NVPad);
        // TwoProd(arow, weight): t1 = product, t2 = product_err
        Muls<float>(t1, arow, weight, NVPad);
        Mul<float>(t7, t3, t5, NVPad);          // hi_hi = l_hi * w_hi
        Sub<float>(t2, t7, t1, NVPad);          // sum = hi_hi - product
        Mul<float>(t7, t3, t6, NVPad);          // hi_lo = l_hi * w_lo
        Add<float>(t2, t2, t7, NVPad);
        Mul<float>(t7, t4, t5, NVPad);          // lo_hi = l_lo * w_hi
        Add<float>(t2, t2, t7, NVPad);
        Mul<float>(t7, t4, t6, NVPad);          // lo_lo = l_lo * w_lo
        Add<float>(t2, t2, t7, NVPad);
        // TwoSum(rhi, product=t1): t7 = total, t8 = back; t1 -> err2,
        // t6 (dead after the products) -> total-back, t3 (dead after the
        // splits were consumed) -> err.  t2 keeps product_err throughout.
        Add<float>(t7, rhi, t1, NVPad);
        Sub<float>(t8, t7, rhi, NVPad);         // back
        Sub<float>(t1, t1, t8, NVPad);          // err2 = product - back
        Sub<float>(t6, t7, t8, NVPad);          // total - back
        Sub<float>(t3, rhi, t6, NVPad);         // err1 = lhs - (total - back)
        Add<float>(t3, t3, t1, NVPad);          // err = err1 + err2
        // rhi = total; rlo += err + product_err
        Adds<float>(rhi, t7, 0.0f, NVPad);
        Add<float>(t1, t3, t2, NVPad);          // err + product_err
        Add<float>(rlo, rlo, t1, NVPad);
    }
}

//! Batched-BuildSystem unified-buffer bound: staging all ``NC * (NC + 1)``
//! reduction results at stride 2 must stay small; larger NC keeps the
//! per-row interleaved schedule whose scalar compaction overlaps the next
//! row's reductions.
constexpr int32_t kBatchedBuildBytes = 20 * 1024;

//! ``aug = [ax2 A^T | ax2 . rhs]`` with ``ax2 = A diag(x^2)``, row by row.
//!
//! Row ``i`` of ``ax2`` is built, contracted against every row of ``a`` (and,
//! when ``kWithRhs``, against ``rhs``) and the products are compacted through
//! the scalar pipe: the Level-2 reduce API writes its result to an 8 B aligned
//! slot, so the dots are staged at stride 2.  ``rhs`` must be contracted inside
//! the row loop: ``ax2`` is a per-row scratch, so a separate pass over the rows
//! would reuse the last row's values for every entry of the right-hand side.
//!
//! ``kWithRhs`` is false for the refinement pass, whose right-hand side is the
//! compensated residual that the caller writes into ``aug[:, NC]`` afterwards.
//!
//! Scheduling (bit-identical results): when the staged results fit the bound
//! above, every row's products and reductions are issued first - the vector
//! pipe runs them back to back with no interleaved sync - and all of ``aug``
//! is compacted in one scalar phase between two syncs, instead of a V_S/S_V
//! pair per row.
template <int32_t NC, int32_t NVPad, int32_t NCPad, bool kWithRhs, int32_t Group, bool Mirror = false>
__aicore__ inline void BuildSystem(const LocalTensor<float>& a, const LocalTensor<float>& x,
                                   const LocalTensor<float>& rhs, const LocalTensor<float>& ax2,
                                   const LocalTensor<float>& dot, const LocalTensor<float>& redrow,
                                   const LocalTensor<float>& redc, const LocalTensor<float>& redbig,
                                   const LocalTensor<float>& aug, const LocalTensor<float>& work,
                                   const LocalTensor<uint32_t>& pack_offsets,
                                   const int32_t* cross_starts = nullptr,
                                   const int32_t* cross_cols = nullptr)
{
    constexpr bool kBatched =
        NC * (NC + 1) * 2 * static_cast<int32_t>(sizeof(float)) <= kBatchedBuildBytes;
    if constexpr (kBatched) {
        for (int32_t i = 0; i < NC; ++i) {
            Mul<float>(dot, a[i * NVPad], x, NVPad);
            Mul<float>(ax2, dot, x, NVPad);
            // Edge constraints have disjoint private columns and share only
            // the final -1 column. Their off-diagonal Gram products are equal.
            constexpr bool reuse = LPLB_STRUCTURED_GRAM && NC - Group >= 2;
            const int32_t end_col = reuse && i >= Group ? Group : (Mirror ? i + 1 : NC);
            // Keep distinct evaluation orders in the two directions. For a
            // fixed group, disjoint edge constraints share only the Big-M column.
            const int32_t dense_end = cross_starts == nullptr ? end_col
                                      : (i < Group ? (Mirror ? i + 1 : Group) : 0);
            for (int32_t j = 0; j < dense_end; ++j) {
                Mul<float>(dot, ax2, a[j * NVPad], NVPad);
                ReduceSum<float>(redbig[(i * (NC + 1) + j) * 2], dot, work, NVPad);
            }
            if (cross_starts != nullptr && (!Mirror || i >= Group)) {
                for (int32_t k = cross_starts[i]; k < cross_starts[i + 1]; ++k) {
                    const int32_t j = cross_cols[k];
                    Mul<float>(dot, ax2, a[j * NVPad], NVPad);
                    ReduceSum<float>(redbig[(i * (NC + 1) + j) * 2], dot, work, NVPad);
                }
            }
            if constexpr (reuse) {
                if (i >= Group) {
                    Mul<float>(dot, ax2, a[i * NVPad], NVPad);
                    ReduceSum<float>(redbig[(i * (NC + 1) + i) * 2], dot, work, NVPad);
                }
                // Both layouts use the same staging slot for the repeated
                // off-diagonal term. Compute it in lower orientation on step 0.
                if (i == (Mirror ? Group + 1 : Group)) {
                    constexpr int32_t other = Mirror ? Group : Group + 1;
                    Mul<float>(dot, ax2, a[other * NVPad], NVPad);
                    ReduceSum<float>(redbig[(Group * (NC + 1) + Group + 1) * 2], dot, work, NVPad);
                }
            }
            if (kWithRhs) {
                Mul<float>(dot, ax2, rhs, NVPad);
                ReduceSum<float>(redbig[(i * (NC + 1) + NC) * 2], dot, work, NVPad);
            }
        }
        if constexpr (kWithRhs) {
            // Reorder the staged dot products (including repeated edge terms)
            // in UB, preserving every bit and the right-hand-side column.
            PipeBarrier<PIPE_V>();
            Gather<float>(aug, redbig, pack_offsets, 0, NC * NCPad);
            PipeBarrier<PIPE_V>();
        } else {
            SyncEvent<HardEvent::V_S>();
            for (int32_t i = 0; i < NC; ++i) {
                for (int32_t j = 0; j < NC; ++j) {
                    const bool shared = LPLB_STRUCTURED_GRAM && i >= Group && j >= Group && i != j;
                    const int32_t at = shared ? Group * (NC + 1) + Group + 1 :
                                       (Mirror && j > i ? j * (NC + 1) + i : i * (NC + 1) + j);
                    aug.SetValue(i * NCPad + j, redbig.GetValue(at * 2));
                }
                if (kWithRhs) {
                    aug.SetValue(i * NCPad + NC, redbig.GetValue((i * (NC + 1) + NC) * 2));
                    for (int32_t j = NC + 1; j < NCPad; ++j) {
                        aug.SetValue(i * NCPad + j, 0.0f);
                    }
                }
            }
            SyncEvent<HardEvent::S_V>();
        }
    } else {
        for (int32_t i = 0; i < NC; ++i) {
            Mul<float>(dot, a[i * NVPad], x, NVPad);
            Mul<float>(ax2, dot, x, NVPad);
            for (int32_t j = 0; j < (Mirror ? i + 1 : NC); ++j) {
                Mul<float>(dot, ax2, a[j * NVPad], NVPad);
                ReduceSum<float>(redrow[j * 2], dot, work, NVPad);
            }
            if (kWithRhs) {
                Mul<float>(dot, ax2, rhs, NVPad);
                ReduceSum<float>(redc[i * 2], dot, work, NVPad);
            }
            SyncEvent<HardEvent::V_S>();
            for (int32_t j = 0; j < (Mirror ? i + 1 : NC); ++j) {
                const float coefficient = redrow.GetValue(j * 2);
                aug.SetValue(i * NCPad + j, coefficient);
                if constexpr (Mirror) {
                    if (i != j) aug.SetValue(j * NCPad + i, coefficient);
                }
            }
            if (kWithRhs) {
                aug.SetValue(i * NCPad + NC, redc.GetValue(i * 2));
                for (int32_t j = NC + 1; j < NCPad; ++j) {
                    aug.SetValue(i * NCPad + j, 0.0f);
                }
            }
            SyncEvent<HardEvent::S_V>();
        }
    }
}

//! Gauss-Jordan with partial pivoting on ``[ax2a | rhs]``; false when singular.
//!
//! Two pipeline syncs per pivot (down from four): the scan phase reads the
//! whole pivot column once and derives the post-swap pivot AND every row
//! multiplier from those pre-swap values (rows other than ``k``/``best`` keep
//! their column entry; ``fac[best]`` becomes the old ``aug[k][k]``, both read
//! during the scan), so the scalar phase never re-reads vector data.  The
//! arithmetic and its order are unchanged - only the scheduling differs.
template <int32_t NC, int32_t NCPad, bool BatchRows>
__aicore__ inline bool GaussJordan(const LocalTensor<float>& aug, const LocalTensor<float>& tmprow,
                                   const LocalTensor<float>& factors, int32_t* swaps, float* inverse,
                                   const LocalTensor<float>& scratch,
                                   const LocalTensor<uint32_t>& pivot_offsets)
{
    for (int32_t k = 0; k < NC; ++k) {
        int32_t best = k;
        float inv_pivot;
        float fac[NC];
        LocalTensor<float> column;
        if constexpr (BatchRows) {
            column = swaps != nullptr ? factors[k * NC] : scratch[NC * (NCPad + 8)];
            // The byte-offset tile accounts for k modulo eight. The source
            // starts at the aligned eight-float block containing column k.
            PipeBarrier<PIPE_V>();
            Gather<float>(column, aug[k - k % 8], pivot_offsets[(k % 8) * NC], 0, NC);
            SyncEvent<HardEvent::V_S>();
            const float first = column.GetValue(k);
            float pivot_value = first;
            float best_abs = first < 0.0f ? -first : first;
            for (int32_t row = k + 1; row < NC; ++row) {
                const float value = column.GetValue(row);
                const float mag = value < 0.0f ? -value : value;
                if (mag > best_abs) {
                    best_abs = mag;
                    pivot_value = value;
                    best = row;
                }
            }
            if (best_abs < kPivotEps) return false;
            inv_pivot = 1.0f / pivot_value;
            if (best != k) column.SetValue(best, first);
            column.SetValue(k, 0.0f);
            if (swaps != nullptr) {
                swaps[k] = best;
                inverse[k] = inv_pivot;
            }
        } else {
            SyncEvent<HardEvent::V_S>();
            // ---- scalar phase: one pass over column k -------------------------
            float col[NC];
            for (int32_t row = 0; row < NC; ++row) {
                col[row] = aug.GetValue(row * NCPad + k);
            }
            float best_abs = col[k] < 0.0f ? -col[k] : col[k];
            for (int32_t row = k + 1; row < NC; ++row) {
                float value = col[row] < 0.0f ? -col[row] : col[row];
                if (value > best_abs) {
                    best_abs = value;
                    best = row;
                }
            }
            if (best_abs < kPivotEps) {
                return false;
            }
            // Post-swap pivot and row multipliers, derived from the pre-swap
            // column (the swap only exchanges rows k and best >= k).
            const float pivot = col[best];
            inv_pivot = 1.0f / pivot;
            // The pivot row is scaled by inv_pivot below, so the multiplier of row
            // ``row`` is the raw entry aug[row][k], not the ratio.
            for (int32_t row = 0; row < NC; ++row) {
                if (row == k) {
                    fac[row] = 0.0f;
                } else if (row == best) {
                    fac[row] = col[k];
                } else {
                    fac[row] = col[row];
                }
            }
            if (swaps != nullptr) {
                swaps[k] = best;
                inverse[k] = inv_pivot;
                for (int32_t row = 0; row < NC; ++row) {
                    factors.SetValue(k * NC + row, fac[row]);
                }
            }
        }
        // ---- vector phase: swap, scale, eliminate --------------------------
        SyncEvent<HardEvent::S_V>();
        if (best != k) {
            Adds<float>(tmprow, aug[k * NCPad], 0.0f, NCPad);
            Adds<float>(aug[k * NCPad], aug[best * NCPad], 0.0f, NCPad);
            Adds<float>(aug[best * NCPad], tmprow, 0.0f, NCPad);
        }
        Muls<float>(aug[k * NCPad], aug[k * NCPad], inv_pivot, NCPad);
        if constexpr (BatchRows) {
            const auto broadcast = scratch[NC * NCPad];
            Brcb<float>(broadcast, column, NC / 8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();

            // One repeat per row. Reuse the pivot across repeats and the
            // current row's broadcast block across the columns of that row.
            BinaryRepeatParams stride;
            stride.dstBlkStride = 1;
            stride.src0BlkStride = 1;
            stride.src1BlkStride = 0;
            stride.dstRepStride = NCPad / 8;
            stride.src0RepStride = 0;
            stride.src1RepStride = 1;
            Mul<float>(scratch, aug[k * NCPad], broadcast, static_cast<uint64_t>(NCPad),
                       static_cast<uint8_t>(NC), stride);
            PipeBarrier<PIPE_V>();
            if (k > 0) {
                Sub<float>(aug, aug, scratch, k * NCPad);
            }
            if (k + 1 < NC) {
                const int32_t offset = (k + 1) * NCPad;
                Sub<float>(aug[offset], aug[offset], scratch[offset], (NC - k - 1) * NCPad);
            }
        } else {
            for (int32_t row = 0; row < NC; ++row) {
                if (row == k) {
                    continue;
                }
                Muls<float>(tmprow, aug[k * NCPad], fac[row], NCPad);
                Sub<float>(aug[row * NCPad], aug[row * NCPad], tmprow, NCPad);
            }
        }
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Phase 1: global_workload = local_workload / max(local_workload)   (grid = 1)
// ---------------------------------------------------------------------------
__global__ __aicore__ void LplbSolveScaleKernel(GM_ADDR local_workload_addr,
                                                GM_ADDR global_workload_addr, int32_t n_experts)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> in_buf;
    TBuf<TPosition::VECCALC> out_buf;
    TBuf<TPosition::VECCALC> scalar_buf;
    TBuf<TPosition::VECCALC> work_buf;
    pipe.InitBuffer(in_buf, LPLB_SOLVE_N_LOGICAL * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(out_buf, LPLB_SOLVE_N_LOGICAL * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(scalar_buf, 64);
    pipe.InitBuffer(work_buf, kReduceWorkFloats * static_cast<int32_t>(sizeof(float)));

    LocalTensor<int32_t> in_i32 = in_buf.Get<int32_t>();
    LocalTensor<float> in_f32 = out_buf.Get<float>();
    LocalTensor<float> scalar = scalar_buf.Get<float>();
    LocalTensor<float> work = work_buf.Get<float>();

    GlobalTensor<int32_t> workload_gm;
    GlobalTensor<float> global_workload_gm;
    workload_gm.SetGlobalBuffer((__gm__ int32_t*)local_workload_addr);
    global_workload_gm.SetGlobalBuffer((__gm__ float*)global_workload_addr);

    CopyIn1D(in_i32, workload_gm, n_experts);
    SyncEvent<HardEvent::MTE2_V>();
    Cast<float, int32_t>(in_f32, in_i32, RoundMode::CAST_NONE, static_cast<uint32_t>(n_experts));
    SyncEvent<HardEvent::V_S>();
    // The reference divides by the fp32 maximum; scaling by its reciprocal is
    // equivalent up to one ulp of the factor and keeps the whole vector path.
    ReduceMax<float>(scalar, in_f32, work, n_experts, false);
    SyncEvent<HardEvent::V_S>();
    const float max_value = scalar.GetValue(0);
    SyncEvent<HardEvent::S_V>();
    if (max_value > 0.0f) {
        Muls<float>(in_f32, in_f32, 1.0f / max_value, n_experts);
    } else {
        Duplicate<float>(in_f32, 0.0f, n_experts);
    }
    SyncEvent<HardEvent::V_MTE3>();
    CopyOut1D(global_workload_gm, in_f32, n_experts);
}

// ---------------------------------------------------------------------------
// Phase 1 (fused variant): build the local workload in-kernel and normalise it
//
// The Python glue this replaces (planner ``_solve_npu``, five device ops per
// call): ``wk.zero_(); wk[wk_idx] = (w_hist[wk_src] * wk_scale).to(int32)``
// followed by the max-normalisation of the plain scale kernel.  The arithmetic
// is bit-identical: the int32→float widening and the fp32 multiply are the same
// IEEE operations torch launches, and the float→int32 store truncates toward
// zero exactly like ``Tensor.to(torch.int32)`` (workload counts are
// non-negative).  The fused variant additionally pre-fills ``o_weight`` with
// the fallback probability so the groups kernel can scatter the raw view-space
// ratios into it without a host-side ``fill_`` (the plain path never touches
// ``o_weight``).
// ---------------------------------------------------------------------------
__aicore__ inline void ScatterNormalized(const LocalTensor<float>& local,
    const LocalTensor<int32_t>& hist, const LocalTensor<int32_t>& src_l,
    const LocalTensor<int32_t>& idx_l, const LocalTensor<float>& scale_l,
    const LocalTensor<float>& scalar, const LocalTensor<float>& work,
    int32_t n_wk, int32_t n_experts, int32_t n_hist)
{
    // wk[wk_idx[i]] = int32(w_hist[wk_src[i]] * wk_scale[i]) as float
    Duplicate<float>(local, 0.0f, n_experts);
    SyncEvent<HardEvent::V_S>();
    for (int32_t i = 0; i < n_wk; ++i) {
        const int32_t slot = idx_l.GetValue(i);
        const int32_t source = src_l.GetValue(i);
        const float count = source >= 0 && source < n_hist ? static_cast<float>(hist.GetValue(source)) : 0.0f;
        const float value = count *
                            scale_l.GetValue(i);
        local.SetValue(slot, static_cast<float>(static_cast<int32_t>(value)));
    }

    // The reference divides by the fp32 maximum (same as the plain scale
    // kernel, including the max == 0 branch).  The scalar scatter above must
    // complete before the vector read of ``local``.
    SyncEvent<HardEvent::S_V>();
    ReduceMax<float>(scalar, local, work, n_experts, false);
    SyncEvent<HardEvent::V_S>();
    const float max_value = scalar.GetValue(0);
    SyncEvent<HardEvent::S_V>();
    if (max_value > 0.0f) {
        Muls<float>(local, local, 1.0f / max_value, n_experts);
    } else {
        Duplicate<float>(local, 0.0f, n_experts);
    }
}

template <bool WithPrefix, int Capacity = LPLB_SOLVE_N_LOGICAL>
__global__ __aicore__ void LplbSolveScaleFusedKernel(GM_ADDR w_hist_addr, GM_ADDR wk_src_addr,
                                                     GM_ADDR wk_idx_addr, GM_ADDR wk_scale_addr,
                                                     GM_ADDR global_workload_addr,
                                                     GM_ADDR o_weight_addr, int32_t n_wk,
                                                     int32_t n_ow, int32_t n_experts, int32_t n_hist)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> hist_buf;
    TBuf<TPosition::VECCALC> src_buf;
    TBuf<TPosition::VECCALC> idx_buf;
    TBuf<TPosition::VECCALC> scale_buf;
    TBuf<TPosition::VECCALC> out_buf;
    TBuf<TPosition::VECCALC> ow_buf;
    TBuf<TPosition::VECCALC> scalar_buf;
    TBuf<TPosition::VECCALC> work_buf;
    pipe.InitBuffer(hist_buf, Capacity * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(src_buf, Capacity * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(idx_buf, Capacity * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(scale_buf, Capacity * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(out_buf, Capacity * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(ow_buf, Capacity * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(scalar_buf, 64);
    pipe.InitBuffer(work_buf, kReduceWorkFloats * static_cast<int32_t>(sizeof(float)));

    LocalTensor<int32_t> hist = hist_buf.Get<int32_t>();
    LocalTensor<int32_t> src_l = src_buf.Get<int32_t>();
    LocalTensor<int32_t> idx_l = idx_buf.Get<int32_t>();
    LocalTensor<float> scale_l = scale_buf.Get<float>();
    LocalTensor<float> local = out_buf.Get<float>();
    LocalTensor<float> ow = ow_buf.Get<float>();
    LocalTensor<float> scalar = scalar_buf.Get<float>();
    LocalTensor<float> work = work_buf.Get<float>();

    GlobalTensor<int32_t> w_hist_gm;
    GlobalTensor<int32_t> wk_src_gm;
    GlobalTensor<int32_t> wk_idx_gm;
    GlobalTensor<float> wk_scale_gm;
    GlobalTensor<float> global_workload_gm;
    GlobalTensor<float> o_weight_gm;
    w_hist_gm.SetGlobalBuffer((__gm__ int32_t*)w_hist_addr);
    wk_src_gm.SetGlobalBuffer((__gm__ int32_t*)wk_src_addr);
    wk_idx_gm.SetGlobalBuffer((__gm__ int32_t*)wk_idx_addr);
    wk_scale_gm.SetGlobalBuffer((__gm__ float*)wk_scale_addr);
    global_workload_gm.SetGlobalBuffer((__gm__ float*)global_workload_addr);
    o_weight_gm.SetGlobalBuffer((__gm__ float*)o_weight_addr);

    if constexpr (WithPrefix) {
        // One group on this path. Keep the last inclusive row on chip for solve.
        auto rows = work.ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> matrix;
        matrix.SetGlobalBuffer((__gm__ int32_t*)w_hist_addr);
        Duplicate<int32_t>(hist, 0, n_hist);
        for (int offset=0; offset<24; offset+=8) {
            DataCopy(rows, matrix[offset*n_hist], 8*n_hist);
            SyncEvent<HardEvent::MTE2_V>();
            Add<int32_t>(rows, rows, hist, n_hist);
            for(int r=1;r<8;++r)
                Add<int32_t>(rows[r*n_hist], rows[r*n_hist], rows[(r-1)*n_hist], n_hist);
            Adds<int32_t>(hist, rows[7*n_hist], 0, n_hist);
            SyncEvent<HardEvent::V_MTE3>();
            DataCopy(matrix[offset*n_hist], rows, 8*n_hist);
            SyncEvent<HardEvent::MTE3_MTE2>();
        }
        SyncEvent<HardEvent::MTE3_V>();
        SyncEvent<HardEvent::V_S>();
    } else {
        CopyIn1D(hist, w_hist_gm, n_hist);
    }
    CopyIn1D(src_l, wk_src_gm, n_wk);
    CopyIn1D(idx_l, wk_idx_gm, n_wk);
    CopyIn1D(scale_l, wk_scale_gm, n_wk);
    SyncEvent<HardEvent::MTE2_S>();

    ScatterNormalized(local,hist,src_l,idx_l,scale_l,scalar,work,n_wk,n_experts,n_hist);
    // Pre-fill the view-space ratio targets with the fallback probability.
    Duplicate<float>(ow, kFallbackProb, n_ow);
    SyncEvent<HardEvent::V_MTE3>();
    CopyOut1D(global_workload_gm, local, n_experts);
    CopyOut1D(o_weight_gm, ow, n_ow);
}

// ---------------------------------------------------------------------------
// Phase 2: one EP group per block, five-step interior point solve
// ---------------------------------------------------------------------------
template <int32_t GROUP_SIZE, int32_t DUP_PER_RANK, int Capacity=LPLB_SOLVE_N_LOGICAL, int MaxPhysical=LPLB_SOLVE_MAX_PHY_PER_BLOCK, bool InlineWorkload=false>
__global__ __aicore__ void LplbSolveGroupsKernel(GM_ADDR global_workload_addr, GM_ADDR r2o_addr,
                                                 GM_ADDR phy2log_addr, GM_ADDR avail_num_addr,
                                                 GM_ADDR probs_addr, GM_ADDR ow_slot_addr,
                                                 GM_ADDR o_weight_addr, int32_t fused,
                                                 int32_t n_phy,
                                                 int32_t n_experts_per_var, int32_t n_experts_fixed,
                                                 int32_t refine_from, GM_ADDR matrix_plan, GM_ADDR src_addr, GM_ADDR index_addr,
                                                 GM_ADDR scales_addr, int32_t n_wk, int32_t n_hist)
{
    //: Constraint rows of the LP (``minilp.cu`` NC) and variables (NV).
    constexpr int32_t NC = GROUP_SIZE + GROUP_SIZE * DUP_PER_RANK;
    constexpr int32_t NV = GROUP_SIZE * DUP_PER_RANK * 2 + GROUP_SIZE + 2;
    //: Balanced/duplicated variables ``v * r`` written to ``probs``.
    constexpr int32_t N_DUP = GROUP_SIZE * DUP_PER_RANK;
    //: Vector lengths padded to 32 B: ``NVPad`` for LP rows, ``NCPad`` for the
    //: augmented system (``NC`` columns plus the right-hand side).
    constexpr int32_t NVPad = ((NV + 7) / 8) * 8;
    constexpr int32_t NCPad = ((NC + 1 + 7) / 8) * 8;
    static_assert(NVPad >= NV && (NVPad % 8) == 0, "NV pad must be 32 B aligned");
    static_assert(NCPad >= NC + 1 && (NCPad % 8) == 0, "NC pad must hold the RHS");

    // ---- small-vector layout (all offsets are multiples of 8 floats) ------
    constexpr int32_t OFF_DUP = 0;
    constexpr int32_t OFF_B = OFF_DUP + N_DUP;
    constexpr int32_t OFF_C = OFF_B + NC;
    constexpr int32_t OFF_X = OFF_C + NVPad;
    constexpr int32_t OFF_D = OFF_X + NVPad;
    constexpr int32_t OFF_AX2 = OFF_D + NVPad;
    constexpr int32_t OFF_DOT = OFF_AX2 + NVPad;
    constexpr int32_t OFF_TMPV = OFF_DOT + NVPad;
    constexpr int32_t OFF_TMPROW = OFF_TMPV + NVPad;
    constexpr int32_t OFF_RESULT = OFF_TMPROW + NCPad;
    constexpr int32_t OFF_SOL = OFF_RESULT + N_DUP;
    constexpr int32_t OFF_FACTORS = OFF_SOL + NCPad;
    constexpr int32_t OFF_REDROW = OFF_FACTORS + NC;
    constexpr int32_t OFF_REDC = OFF_REDROW + 2 * NC;
    constexpr int32_t OFF_RHI = OFF_REDC + 2 * NC;      // double-single dual residual
    constexpr int32_t OFF_RLO = OFF_RHI + NVPad;
    constexpr int32_t OFF_E = OFF_RLO + NVPad;          // c - r (compensated)
    constexpr int32_t OFF_XE = OFF_E + NVPad;           // x^2 * e
    constexpr int32_t OFF_RES = OFF_XE + NVPad;         // refinement right-hand side
    constexpr int32_t OFF_SCALAR = OFF_RES + NCPad;
    constexpr int32_t OFF_FLAGS = OFF_SCALAR + 16;
    constexpr int32_t SMALL_FLOATS = OFF_FLAGS + 8;

    const int32_t pid = static_cast<int32_t>(GetBlockIdx());

    TPipe pipe;
    TBuf<TPosition::VECCALC> io_buf;     // gw(256 f32) | phy(<=512 i32) | r2o(64 i32)
    TBuf<TPosition::VECCALC> ows_buf;    // fused: ow_slot slice of this block (N_DUP i32)
    TBuf<TPosition::VECCALC> small_buf;  // 8-float aligned vectors and scalars
    TBuf<TPosition::VECCALC> a_buf;      // NC x NVPad constraint matrix
    TBuf<TPosition::VECCALC> aug_buf;    // NC x NCPad augmented system
    TBuf<TPosition::VECCALC> work_buf;   // Level-2 reduce scratch
    // The refinement solves a second system with the SAME coefficient matrix
    // ``ax2a`` as the first solve (same ``a`` and ``x``), so a saved copy of
    // the A block replaces the second full BuildSystem row by row - the
    // restored bits are identical to a rebuild.  Guarded by the unified-buffer
    // budget: every instantiated NC is a multiple of 8, so the A block and the
    // right-hand-side column never share a 32 B segment.
    constexpr bool kSaveABlock = NC * NC * static_cast<int32_t>(sizeof(float)) <= 16 * 1024;
    TBuf<TPosition::VECCALC> save_buf;   // NC x NC copy of the A block
    // Must mirror the guard inside BuildSystem exactly.
    constexpr bool kBatchedBuild =
        NC * (NC + 1) * 2 * static_cast<int32_t>(sizeof(float)) <= kBatchedBuildBytes;
    constexpr bool kBulkSplit = kBatchedBuild && 3 * NVPad <= 2 * NC * (NC + 1);
    constexpr bool kBatchRows = kBatchedBuild && NC % 8 == 0 && NC <= 255 && NCPad <= 64 &&
                                NC * (NCPad + 9) <= NC * (NC + 1) * 2;
    TBuf<TPosition::VECCALC> pack_buf;
    TBuf<TPosition::VECCALC> redbig_buf;  // NC x (NC+1) staged reduce results, stride 2
    // Column-major copy of ``a`` for CompDotVec, when it fits the budget.
    constexpr bool kDotTranspose =
        NVPad * NC * static_cast<int32_t>(sizeof(float)) <= kDotTransposeBytes;
    TBuf<TPosition::VECCALC> at_buf;      // at[k * NC + i] == a[i][k]
    pipe.InitBuffer(io_buf, Capacity * static_cast<int32_t>(sizeof(float)) +
                               (MaxPhysical + 64) *
                                   static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(ows_buf, ((N_DUP + 7) / 8) * 32);
    pipe.InitBuffer(small_buf, SMALL_FLOATS * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(a_buf, NC * NVPad * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(aug_buf, NC * NCPad * static_cast<int32_t>(sizeof(float)));
    pipe.InitBuffer(work_buf, kReduceWorkFloats * static_cast<int32_t>(sizeof(float)));
    if constexpr (kSaveABlock) {
        pipe.InitBuffer(save_buf, NC * NC * static_cast<int32_t>(sizeof(float)));
    }
    if constexpr (kBatchedBuild) {
        pipe.InitBuffer(redbig_buf, (NC * (NC + 1) * 2 + 8) * sizeof(float));
        pipe.InitBuffer(pack_buf, (NC * NCPad + (kBatchRows ? 8 * NC : 0)) * sizeof(uint32_t));
    }
    if constexpr (kVecCompDot && kDotTranspose) {
        pipe.InitBuffer(at_buf, NVPad * NC * static_cast<int32_t>(sizeof(float)));
    }

    LocalTensor<float> io_f = io_buf.Get<float>();
    LocalTensor<int32_t> io_i = io_buf.Get<int32_t>();
    LocalTensor<float> gw = io_f[0];
    LocalTensor<int32_t> phy_l = io_i[Capacity];
    LocalTensor<int32_t> r2o_l = io_i[Capacity + MaxPhysical];
    LocalTensor<int32_t> ows_l = ows_buf.Get<int32_t>();

    LocalTensor<float> small = small_buf.Get<float>();
    LocalTensor<float> dup = small[OFF_DUP];
    LocalTensor<float> b = small[OFF_B];
    LocalTensor<float> c = small[OFF_C];
    LocalTensor<float> x = small[OFF_X];
    LocalTensor<float> d = small[OFF_D];
    LocalTensor<float> ax2 = small[OFF_AX2];
    LocalTensor<float> dot = small[OFF_DOT];
    LocalTensor<float> tmpv = small[OFF_TMPV];
    LocalTensor<float> tmprow = small[OFF_TMPROW];
    LocalTensor<float> result = small[OFF_RESULT];
    LocalTensor<float> sol = small[OFF_SOL];
    LocalTensor<float> factors = small[OFF_FACTORS];
    LocalTensor<float> redrow = small[OFF_REDROW];
    LocalTensor<float> redc = small[OFF_REDC];
    LocalTensor<float> rhi = small[OFF_RHI];
    LocalTensor<float> rlo = small[OFF_RLO];
    LocalTensor<float> e = small[OFF_E];
    LocalTensor<float> xe = small[OFF_XE];
    LocalTensor<float> res = small[OFF_RES];
    LocalTensor<float> scalar = small[OFF_SCALAR];
    LocalTensor<int32_t> flags = small_buf.Get<int32_t>()[OFF_FLAGS];

    LocalTensor<float> a = a_buf.Get<float>();
    LocalTensor<float> aug = aug_buf.Get<float>();
    LocalTensor<float> work = work_buf.Get<float>();
    LocalTensor<float> save_a{};  // A-block copy; valid only when kSaveABlock
    if constexpr (kSaveABlock) {
        save_a = save_buf.Get<float>();
    }
    LocalTensor<float> redbig{};  // staged reduce results; valid when kBatchedBuild
    if constexpr (kBatchedBuild) {
        redbig = redbig_buf.Get<float>();
    }
    LocalTensor<float> at{};  // column-major a; valid when kVecCompDot && kDotTranspose
    if constexpr (kVecCompDot && kDotTranspose) {
        at = at_buf.Get<float>();
    }

    LocalTensor<uint32_t> pivot_offsets{};
    LocalTensor<uint32_t> pack_offsets{};
    if constexpr (kBatchedBuild) {
        pack_offsets = pack_buf.Get<uint32_t>();
        if constexpr (kBatchRows) {
            pivot_offsets = pack_offsets[NC * NCPad];
            for (int32_t lane = 0; lane < 8; ++lane) {
                for (int32_t row = 0; row < NC; ++row) {
                    pivot_offsets.SetValue(lane * NC + row, (row * NCPad + lane) * sizeof(float));
                }
            }
        }
        constexpr int32_t zero = 2 * NC * (NC + 1);
        redbig.SetValue(zero, 0.0f);
        for (int32_t i = 0; i < NC; ++i) {
            for (int32_t j = 0; j < NCPad; ++j) {
                const bool shared = LPLB_STRUCTURED_GRAM && i >= GROUP_SIZE &&
                                    j >= GROUP_SIZE && j < NC && j != i;
                const int32_t entry = shared ? GROUP_SIZE * (NC + 1) + GROUP_SIZE + 1
                                             : (j < NC && j > i ? j * (NC + 1) + i
                                                                : i * (NC + 1) + j);
                const int32_t src = j > NC ? zero : 2 * entry;
                pack_offsets.SetValue(i * NCPad + j, src * sizeof(float));
            }
        }
        SyncEvent<HardEvent::S_V>();
    }
    GlobalTensor<float> gw_gm;
    GlobalTensor<int32_t> r2o_gm;
    GlobalTensor<int32_t> phy2log_gm;
    GlobalTensor<int32_t> avail_gm;
    GlobalTensor<float> probs_gm;
    GlobalTensor<int32_t> ow_slot_gm;
    GlobalTensor<float> o_weight_gm;
    gw_gm.SetGlobalBuffer((__gm__ float*)global_workload_addr);
    r2o_gm.SetGlobalBuffer((__gm__ int32_t*)r2o_addr);
    phy2log_gm.SetGlobalBuffer((__gm__ int32_t*)phy2log_addr);
    avail_gm.SetGlobalBuffer((__gm__ int32_t*)avail_num_addr);
    probs_gm.SetGlobalBuffer((__gm__ float*)probs_addr);
    // Fused-only tables; never dereferenced when ``fused == 0`` (the plain
    // wrapper forwards the ``probs`` pointer as a placeholder).
    ow_slot_gm.SetGlobalBuffer((__gm__ int32_t*)ow_slot_addr);
    o_weight_gm.SetGlobalBuffer((__gm__ float*)o_weight_addr);

    // ---- group inputs -----------------------------------------------------
    if constexpr (InlineWorkload) {
        // Before assembly, aug and a are scratch. Reuse them without increasing UB size.
        static_assert(NC * NCPad >= 512 && NC * NVPad >= 3 * Capacity);
        const auto hist = aug_buf.Get<int32_t>();
        const auto sources = a_buf.Get<int32_t>();
        const auto indices = sources[Capacity];
        const auto scales = a[2 * Capacity];
        GlobalTensor<int32_t> hist_gm, src_gm, idx_gm;
        GlobalTensor<float> scales_gm;
        hist_gm.SetGlobalBuffer((__gm__ int32_t*)global_workload_addr);
        src_gm.SetGlobalBuffer((__gm__ int32_t*)src_addr);
        idx_gm.SetGlobalBuffer((__gm__ int32_t*)index_addr);
        scales_gm.SetGlobalBuffer((__gm__ float*)scales_addr);
        CopyIn1D(hist, hist_gm, n_hist);
        CopyIn1D(sources, src_gm, n_wk);
        CopyIn1D(indices, idx_gm, n_wk);
        CopyIn1D(scales, scales_gm, n_wk);
        SyncEvent<HardEvent::MTE2_S>();
        ScatterNormalized(gw,hist,sources,indices,scales,scalar,work,n_wk,Capacity,n_hist);
        Duplicate<float>(result, kFallbackProb, N_DUP);
        SyncEvent<HardEvent::V_MTE3>();
        CopyOut1D(o_weight_gm, result, N_DUP);
        PipeBarrier<PIPE_ALL>();
    } else {
        CopyIn1D(gw, gw_gm, Capacity);
    }
    CopyIn1D(phy_l, phy2log_gm[pid * GROUP_SIZE * n_phy], GROUP_SIZE * n_phy);
    if (matrix_plan != nullptr) {
        GlobalTensor<int32_t> columns;
        GlobalTensor<float> row_template;
        constexpr int32_t offset = ((N_DUP + 7) / 8) * 8;
        columns.SetGlobalBuffer((__gm__ int32_t*)matrix_plan);
        row_template.SetGlobalBuffer((__gm__ float*)matrix_plan + offset);
        CopyIn1D(r2o_l, columns, N_DUP);
        CopyIn1D(a, row_template, NC * NVPad);
    } else {
        CopyIn1D(r2o_l, r2o_gm, N_DUP);
    }
    SyncEvent<HardEvent::MTE2_S>();

    // dup_w[rank][dup] = sum_j global_workload[phy2log[rank][j * r + dup]]
    for (int32_t rank = 0; rank < GROUP_SIZE; ++rank) {
        for (int32_t dp = 0; dp < DUP_PER_RANK; ++dp) {
            float sum = 0.0f;
            for (int32_t j = 0; j < n_experts_per_var; ++j) {
                const int32_t idx = phy_l.GetValue(rank * n_phy + j * DUP_PER_RANK + dp);
                sum += gw.GetValue(idx);
            }
            dup.SetValue(rank * DUP_PER_RANK + dp, sum);
        }
    }
    // b[i] = -sum_j global_workload[fixed expert] for i < GROUP_SIZE, else 1
    for (int32_t i = 0; i < NC; ++i) {
        if (i < GROUP_SIZE) {
            float sum = 0.0f;
            for (int32_t j = 0; j < n_experts_fixed; ++j) {
                const int32_t idx = phy_l.GetValue(i * n_phy +
                                                   DUP_PER_RANK * n_experts_per_var + j);
                sum += gw.GetValue(idx);
            }
            b.SetValue(i, -sum);
        } else {
            b.SetValue(i, 1.0f);
        }
    }

    // ---- constraint matrix (minilp.cu L224-276) plus the Big-M column -----
    if (matrix_plan != nullptr) {
        for (int32_t rank = 0; rank < GROUP_SIZE; ++rank) {
            const int32_t row = rank * NVPad;
            float sum = 0.0f;
            for (int32_t lane = 0; lane < DUP_PER_RANK; ++lane) {
                const int32_t edge = rank * DUP_PER_RANK + lane;
                const float value = dup.GetValue(edge);
                a.SetValue(row + edge, value);
                sum += value;
            }
            for (int32_t lane = 0; lane < DUP_PER_RANK; ++lane) {
                const int32_t edge = r2o_l.GetValue(rank * DUP_PER_RANK + lane);
                const float value = dup.GetValue(edge);
                a.SetValue(row + N_DUP + edge, value);
                sum += value;
            }
            // Preserve the original column traversal and its FP32 rounding.
            sum += 1.0f;
            sum -= 1.0f;
            a.SetValue(row + NV - 1, b.GetValue(rank) - sum);
        }
    } else {
        Duplicate<float>(a, 0.0f, NC * NVPad);
        SyncEvent<HardEvent::V_S>();
        for (int32_t ic = 0; ic < NC; ++ic) {
            for (int32_t iv = 0; iv < NV - 1; ++iv) {
                float value = 0.0f;
                if (ic < GROUP_SIZE) {
                    if (iv < N_DUP) {
                        const int32_t var_rank = iv / DUP_PER_RANK;
                        const int32_t var_dup = iv % DUP_PER_RANK;
                        if (ic == var_rank) {
                            value = dup.GetValue(var_rank * DUP_PER_RANK + var_dup);
                        }
                    } else if (iv < N_DUP * 2) {
                        const int32_t var_rank = iv / DUP_PER_RANK - GROUP_SIZE;
                        const int32_t var_dup = iv % DUP_PER_RANK;
                        if (var_rank == r2o_l.GetValue(ic * DUP_PER_RANK + var_dup)) {
                            value = dup.GetValue(var_rank * DUP_PER_RANK + var_dup);
                        }
                    } else if (iv < N_DUP * 2 + GROUP_SIZE) {
                        value = (iv - N_DUP * 2 == ic) ? 1.0f : 0.0f;
                    } else if (iv == N_DUP * 2 + GROUP_SIZE) {
                        value = -1.0f;
                    }
                } else {
                    if (iv == ic - GROUP_SIZE || iv - GROUP_SIZE * DUP_PER_RANK == ic - GROUP_SIZE) {
                        value = 1.0f;
                    }
                }
                if (value != 0.0f) {
                    a.SetValue(ic * NVPad + iv, value);
                }
            }
            float row_sum = 0.0f;
            for (int32_t iv = 0; iv < NV - 1; ++iv) {
                row_sum += a.GetValue(ic * NVPad + iv);
            }
            a.SetValue(ic * NVPad + (NV - 1), b.GetValue(ic) - row_sum);
        }
    }

    // Compress group/edge pairs with disjoint private columns. Each group
    // touches at most 2*DUP_PER_RANK edges. Every other edge has identical
    // overlap, so one representative per group and direction suffices.
    constexpr bool kCompress = kBatchedBuild && LPLB_STRUCTURED_GRAM &&
                               N_DUP >= 2 && N_DUP <= 64;
    const bool compress = kCompress && matrix_plan != nullptr;
    uint64_t touch[kCompress ? GROUP_SIZE : 1];
    int32_t representative[kCompress ? GROUP_SIZE : 1];
    int32_t cross_starts[kCompress ? NC + 1 : 1];
    int32_t cross_cols[kCompress ? 2 * GROUP_SIZE * (2 * DUP_PER_RANK + 1) : 1];
    if constexpr (kCompress) {
        if (compress) {
            int32_t next = 0;
            for (int32_t g = 0; g < GROUP_SIZE; ++g) {
                uint64_t mask = 0;
                for (int32_t lane = 0; lane < DUP_PER_RANK; ++lane) {
                    const int32_t slot = g * DUP_PER_RANK + lane;
                    mask |= (uint64_t{1} << slot) | (uint64_t{1} << r2o_l.GetValue(slot));
                }
                touch[g] = mask;
                cross_starts[g] = next;
                int32_t rep = -1;
                for (int32_t e = 0; e < N_DUP; ++e) {
                    if ((mask >> e) & 1) {
                        cross_cols[next++] = GROUP_SIZE + e;
                    } else if (rep < 0) {
                        rep = e;
                        cross_cols[next++] = GROUP_SIZE + e;
                    } else {
                        const uint32_t src = 2 * ((GROUP_SIZE + rep) * (NC + 1) + g) * sizeof(float);
                        pack_offsets.SetValue(g * NCPad + GROUP_SIZE + e, src);
                        pack_offsets.SetValue((GROUP_SIZE + e) * NCPad + g, src);
                    }
                }
                representative[g] = rep;
            }
            for (int32_t e = 0; e < N_DUP; ++e) {
                cross_starts[GROUP_SIZE + e] = next;
                for (int32_t g = 0; g < GROUP_SIZE; ++g) {
                    if (((touch[g] >> e) & 1) || representative[g] == e) {
                        cross_cols[next++] = g;
                    }
                }
            }
            cross_starts[NC] = next;
        }
    }

    // c = e_{NV-2} + 1000 e_{NV-1}; x = 1 on the NV variables; padding = 0.
    for (int32_t iv = 0; iv < NVPad; ++iv) {
        float c_value = 0.0f;
        if (iv == NV - 2) {
            c_value = kObjectiveCoeff;
        } else if (iv == NV - 1) {
            c_value = kBigMCoeff;
        }
        c.SetValue(iv, c_value);
        x.SetValue(iv, iv < NV ? kInitialX : 0.0f);
    }
    scalar.SetValue(0, kUnsetSentinel);  // d_max
    scalar.SetValue(1, kUnsetSentinel);  // max_residual
    // Column-major copy for the vectorised compensated dots; written on the
    // scalar pipe, visible to the vector pipe after the S_V below.
    if constexpr (kVecCompDot && kDotTranspose) {
        if constexpr (kBatchedBuild && NC >= 4) {
            // Reuse the dead front of the reduction workspace. All source
            // bases start at eight-float boundaries, all destinations at
            // multiples of eight rows. Byte offsets are shared across tiles.
            const auto offsets = redbig.ReinterpretCast<uint32_t>();
            for (int32_t k = 0; k < 8; ++k) {
                for (int32_t i = 0; i < NC; ++i) {
                    offsets.SetValue(k * NC + i, (i * NVPad + k) * sizeof(float));
                }
            }
            SyncEvent<HardEvent::S_V>();
            for (int32_t k = 0; k < NVPad; k += 8) {
                Gather<float>(at[k * NC], a[k], offsets, 0, 8 * NC);
            }
            PipeBarrier<PIPE_V>();
        } else {
        for (int32_t i = 0; i < NC; ++i) {
            for (int32_t k = 0; k < NVPad; ++k) {
                at.SetValue(k * NC + i, a.GetValue(i * NVPad + k));
            }
        }
        }
    }
    SyncEvent<HardEvent::S_V>();

    // ---- five-step interior point method (minilp.cu L297-338) -------------
    float d_max = kUnsetSentinel;
    constexpr bool kReplay = GROUP_SIZE == 8 && DUP_PER_RANK == 2;
    int32_t swaps[NC];
    float inverse[NC];
    bool singular = false;
    for (int32_t step = 0; step < LPLB_SOLVE_IPM_STEPS; ++step) {
        // Steps before ``refine_from`` skip the refinement machinery: only the
        // last step's ``x`` is the output, so the accuracy the fp64 golden
        // requires (design D6) is kept where it is observable, while the early
        // direction-finding steps run at half cost (one BuildSystem and one
        // GaussJordan instead of two of each, plain fp32 dual residual).
        const bool refined = step + 1 >= refine_from;
        // ax2a[i][j] = sum_k a[i][k] x[k]^2 a[j][k] and ax2c[i] likewise against
        // c, both built row by row into the augmented system.
        // Begin primary Gram assembly (includes the one-time offset transition).
        if constexpr (kBatchedBuild) {
            if (step == 1) {
                // Only non-shared upper coefficients differed on step zero.
                // Subsequent gathers use exactly the original directed slots.
                constexpr int32_t rows = LPLB_STRUCTURED_GRAM ? GROUP_SIZE : NC;
                for (int32_t i = 0; i < rows; ++i) {
                    for (int32_t j = i + 1; j < NC; ++j) {
                        int32_t dst = j;
                        if constexpr (kCompress) {
                            if (compress && j >= GROUP_SIZE && !((touch[i] >> (j - GROUP_SIZE)) & 1)) {
                                dst = GROUP_SIZE + representative[i];
                            }
                        }
                        pack_offsets.SetValue(i * NCPad + j, 2 * (i * (NC + 1) + dst) * sizeof(float));
                    }
                }
                SyncEvent<HardEvent::S_V>();
            }
        }
        if (step == 0) {
            BuildSystem<NC, NVPad, NCPad, true, GROUP_SIZE, true>(a, x, c, ax2, dot, redrow, redc, redbig, aug, work, pack_offsets, compress ? cross_starts : nullptr, compress ? cross_cols : nullptr);
        } else {
            BuildSystem<NC, NVPad, NCPad, true, GROUP_SIZE>(a, x, c, ax2, dot, redrow, redc, redbig, aug, work, pack_offsets, compress ? cross_starts : nullptr, compress ? cross_cols : nullptr);
        }
        // End primary Gram assembly.
        if (refined) {
            if constexpr (kSaveABlock && !kReplay) {
                // Preserve the A block for the refinement's second solve: the
                // correction system reuses exactly this matrix.
                for (int32_t i = 0; i < NC; ++i) {
                    Adds<float>(save_a[i * NC], aug[i * NCPad], 0.0f, NC);
                }
            }
        }
        singular = !GaussJordan<NC, NCPad, kBatchRows>(aug, tmprow, save_a,
            kReplay && refined ? swaps : nullptr, inverse, redbig, pivot_offsets);
        if (singular) {
            break;
        }

        SyncEvent<HardEvent::V_S>();
        for (int32_t i = 0; i < NC; ++i) {
            sol.SetValue(i, aug.GetValue(i * NCPad + NC));
        }
        if (refined) {
            // ---- one iterative-refinement step ----------------------------
            // ``sol`` is the fp32 solution of the normal equations; its error is
            // ~1e-4 and the last Newton step amplifies it by ~1e5.  The residual
            // ``ax2c - ax2a sol = ax2 (c - a^T sol)`` is evaluated with
            // compensated arithmetic, so one correction recovers the accuracy
            // the fp64 golden shows.
            if (kVecDualResidual) {
                DualResidualVec<NVPad, kBulkSplit>(a, sol, rhi, rlo, dot, tmpv, ax2, d, e, xe, redrow, redc,
                                       NC, redbig);
            } else {
                DualResidualDs<NVPad>(a, sol, rhi, rlo, NC, NV);
            }
            SyncEvent<HardEvent::S_V>();
            Sub<float>(e, c, rhi, NVPad);
            Sub<float>(e, e, rlo, NVPad);
            Mul<float>(xe, x, x, NVPad);
            Mul<float>(xe, xe, e, NVPad);
            SyncEvent<HardEvent::V_S>();
            if constexpr (kVecCompDot && kDotTranspose) {
                // One lane per row: res[i] = compensated dot of a[i] and xe,
                // bit-identical to the scalar loop (same per-lane k order).
                CompDotVec<NC, kBulkSplit>(at, xe, res, redrow, redrow[NC], factors, dot, ax2, d, e, tmprow,
                               rhi, rlo, NV, redbig);
                SyncEvent<HardEvent::V_S>();  // res (vector) -> scalar reads below
            } else {
                for (int32_t i = 0; i < NC; ++i) {
                    res.SetValue(i, DsDotScalar(a[i * NVPad], xe, NV));
                }
            }
            SyncEvent<HardEvent::S_V>();
            if constexpr (kReplay) {
                // Apply the original row operations to the correction RHS alone.
                for (int32_t k = 0; k < NC; ++k) {
                    const int32_t best = swaps[k];
                    const float pivot_rhs = res.GetValue(best) * inverse[k];
                    if (best != k) {
                        res.SetValue(best, res.GetValue(k));
                    }
                    res.SetValue(k, pivot_rhs);
                    SyncEvent<HardEvent::S_V>();
                    Muls<float>(tmprow, save_a[k * NC], pivot_rhs, NC);
                    Sub<float>(res, res, tmprow, NC);
                    SyncEvent<HardEvent::V_S>();
                }
                for (int32_t i = 0; i < NC; ++i) {
                    sol.SetValue(i, sol.GetValue(i) + res.GetValue(i));
                }
                SyncEvent<HardEvent::S_V>();
            } else {
                if constexpr (kSaveABlock) {
                    // Restore the saved A block (bit-identical to a rebuild) and
                    // write the correction right-hand side; the A block and the
                    // rhs column live in disjoint 32 B segments (NC % 8 == 0).
                    for (int32_t i = 0; i < NC; ++i) {
                        Adds<float>(aug[i * NCPad], save_a[i * NC], 0.0f, NC);
                    }
                } else {
                    if (step == 0) {
                        BuildSystem<NC, NVPad, NCPad, false, GROUP_SIZE, true>(a, x, c, ax2, dot, redrow, redc, redbig, aug, work, pack_offsets);
                    } else {
                        BuildSystem<NC, NVPad, NCPad, false, GROUP_SIZE>(a, x, c, ax2, dot, redrow, redc, redbig, aug, work, pack_offsets);
                    }
                }
                for (int32_t i = 0; i < NC; ++i) {
                    aug.SetValue(i * NCPad + NC, res.GetValue(i));
                    for (int32_t j = NC + 1; j < NCPad; ++j) {
                        aug.SetValue(i * NCPad + j, 0.0f);
                    }
                }
                SyncEvent<HardEvent::S_V>();
                // A singular correction system leaves the uncorrected solution
                // intact.
                if (GaussJordan<NC, NCPad, kBatchRows>(aug, tmprow, save_a, nullptr, inverse, redbig, pivot_offsets)) {
                    SyncEvent<HardEvent::V_S>();
                    for (int32_t i = 0; i < NC; ++i) {
                        sol.SetValue(i, sol.GetValue(i) + aug.GetValue(i * NCPad + NC));
                    }
                    SyncEvent<HardEvent::S_V>();
                }
            }

            // r = sol @ a, accumulated in double-single: with plain fp32 dots
            // the cancellation in ``c - r`` (|c| reaches the Big-M 1000) would
            // dominate the step.  a is row-major [NC][NVPad], so the product
            // contracts over the rows with the solution entry as the scalar
            // weight.
            if (kVecDualResidual) {
                DualResidualVec<NVPad, kBulkSplit>(a, sol, rhi, rlo, dot, tmpv, ax2, d, e, xe, redrow, redc,
                                       NC, redbig);
            } else {
                DualResidualDs<NVPad>(a, sol, rhi, rlo, NC, NV);
            }
            SyncEvent<HardEvent::S_V>();
            // d = x * (c - r); d_max = max_j d[j]; alpha = 0.999 / d_max
            Sub<float>(tmpv, c, rhi, NVPad);
            Sub<float>(tmpv, tmpv, rlo, NVPad);
        } else {
            // Plain fp32 dual residual: r = sol @ A accumulated row by row on
            // the vector unit (``a`` row-major, the solution entry the scalar
            // weight of each row).  The compensated path above exists for the
            // output accuracy of the final step; a direction-finding step only
            // needs the O(kappa * eps) plain product.
            float sol_arr[NC];
            for (int32_t i = 0; i < NC; ++i) {
                sol_arr[i] = sol.GetValue(i);
            }
            SyncEvent<HardEvent::S_V>();
            Duplicate<float>(rhi, 0.0f, NVPad);
            for (int32_t i = 0; i < NC; ++i) {
                Muls<float>(dot, a[i * NVPad], sol_arr[i], NVPad);
                Add<float>(rhi, rhi, dot, NVPad);
            }
            Sub<float>(tmpv, c, rhi, NVPad);
        }
        Mul<float>(d, x, tmpv, NVPad);
        ReduceMax<float>(scalar, d, work, NV, false);
        SyncEvent<HardEvent::V_S>();
        d_max = scalar.GetValue(0);
        const float alpha = d_max > 0.0f ? kStepSafety / d_max : 0.0f;
        SyncEvent<HardEvent::S_V>();
        // x *= 1 - alpha * d
        Muls<float>(tmpv, d, -alpha, NVPad);
        Adds<float>(tmpv, tmpv, 1.0f, NVPad);
        Mul<float>(x, x, tmpv, NVPad);
    }

    // ---- residual and availability (minilp.cu L340-360) -------------------
    float max_residual = kUnsetSentinel;
    if (!singular) {
        for (int32_t i = 0; i < NC; ++i) {
            Mul<float>(dot, a[i * NVPad], x, NVPad);
            ReduceSum<float>(redrow[i * 2], dot, work, NVPad);
        }
        SyncEvent<HardEvent::V_S>();
        for (int32_t i = 0; i < NC; ++i) {
            sol.SetValue(i, redrow.GetValue(i * 2));
        }
        SyncEvent<HardEvent::S_V>();
        Sub<float>(tmpv, sol, b, NC);
        Abs<float>(factors, tmpv, NC);
        ReduceMax<float>(scalar, factors, work, NC, false);
        SyncEvent<HardEvent::V_S>();
        max_residual = scalar.GetValue(0);
        SyncEvent<HardEvent::S_V>();
    }

    SyncEvent<HardEvent::V_S>();
    const float big_m = x.GetValue(NV - 1);
    const bool avail = (!singular) && (d_max < kDmaxLimit) && (big_m >= 0.0f) &&
                       (big_m < kBigMLimit) && (max_residual < kResidualLimit);

    // ---- probs output and in-place avail_num accumulation -----------------
    for (int32_t i = 0; i < N_DUP; ++i) {
        result.SetValue(i, avail ? x.GetValue(i) : kFallbackProb);
    }
    SyncEvent<HardEvent::S_MTE3>();
    CopyOut1D(probs_gm[pid * N_DUP], result, N_DUP);

    // ---- fused scatter of the view-space ratios into o_weight -------------
    // Replaces the Python glue ``o_weight.fill_(0.5); o_weight[ow_idx] =
    // probs.view(-1)[ratio_idx]``.  The scale (fused) kernel already pre-filled
    // ``o_weight`` with the fallback probability, and the host reorders
    // ``ow_idx`` from edge order into probs-slot order, so block ``pid`` owns
    // exactly its contiguous ``[pid*N_DUP, (pid+1)*N_DUP)`` slice of disjoint
    // targets.  The ratios here are the RAW view-space values (no flip); the
    // planner's torch path applies flip twice (once reading probs, once
    // writing o_weight), which cancels to these same bits.
    if (fused != 0) {
        CopyIn1D(ows_l, ow_slot_gm[pid * N_DUP], N_DUP);
        SyncEvent<HardEvent::MTE2_S>();
        // Scalar GM stores: N_DUP <= 2 elements, no MTE3 transfer needed (the
        // pad-based scatter faults on this part - see build logs 1126).
        for (int32_t i = 0; i < N_DUP; ++i) {
            o_weight_gm.SetValue(ows_l.GetValue(i), result.GetValue(i));
        }
    }

    flags.SetValue(0, avail ? 1 : 0);
    SyncEvent<HardEvent::S_MTE3>();
    SetAtomicAdd<int32_t>();
    DataCopyExtParams avail_params{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(avail_gm, flags, avail_params);
    DisableDmaAtomic();
}

// ---------------------------------------------------------------------------
// Launch wrappers (regular C functions, callable from the g++ plugin)
// ---------------------------------------------------------------------------
namespace {

//! Five-way geometry dispatch of the groups kernel, shared by the plain and
//! fused wrappers (the fused one forwards the real ``ow_slot``/``o_weight`` and
//! ``fused = 1``; the plain one forwards the ``probs`` pointer twice and 0).
template <int32_t GROUP_SIZE, int32_t DUP_PER_RANK>
void LaunchGroupsImpl(GM_ADDR global_workload, GM_ADDR r2o, GM_ADDR phy2log, GM_ADDR avail_num,
                      GM_ADDR probs, GM_ADDR ow_slot, GM_ADDR o_weight, int32_t fused,
                      int32_t n_group, int32_t n_phy, int32_t n_experts_per_var,
                      int32_t n_experts_fixed, int32_t refine_from, void* stream)
{
    LplbSolveGroupsKernel<GROUP_SIZE, DUP_PER_RANK><<<n_group, nullptr, stream>>>(
        global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight, fused, n_phy,
        n_experts_per_var, n_experts_fixed, refine_from, nullptr,nullptr,nullptr,nullptr,0,0);
}

void DispatchGroups(GM_ADDR global_workload, GM_ADDR r2o, GM_ADDR phy2log, GM_ADDR avail_num,
                    GM_ADDR probs, GM_ADDR ow_slot, GM_ADDR o_weight, int32_t fused,
                    int32_t n_group, int32_t group_size, int32_t dup_per_rank, int32_t n_phy,
                    int32_t n_experts_per_var, int32_t n_experts_fixed, int32_t refine_from,
                    void* stream)
{
    // The plugin accepts exactly these five (GROUP_SIZE, DUP_PER_RANK) pairs.
    if (group_size == 8 && dup_per_rank == 1) {
        LaunchGroupsImpl<8, 1>(global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight,
                               fused, n_group, n_phy, n_experts_per_var, n_experts_fixed,
                               refine_from, stream);
    } else if (group_size == 8 && dup_per_rank == 2) {
        LaunchGroupsImpl<8, 2>(global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight,
                               fused, n_group, n_phy, n_experts_per_var, n_experts_fixed,
                               refine_from, stream);
    } else if (group_size == 16 && dup_per_rank == 2) {
        LaunchGroupsImpl<16, 2>(global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight,
                                fused, n_group, n_phy, n_experts_per_var, n_experts_fixed,
                                refine_from, stream);
    } else if (group_size == 32 && dup_per_rank == 1) {
        LaunchGroupsImpl<32, 1>(global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight,
                                fused, n_group, n_phy, n_experts_per_var, n_experts_fixed,
                                refine_from, stream);
    } else if (group_size == 32 && dup_per_rank == 2) {
        LaunchGroupsImpl<32, 2>(global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight,
                                fused, n_group, n_phy, n_experts_per_var, n_experts_fixed,
                                refine_from, stream);
    }
}

}  // namespace

extern "C" {

void launch_lplb_solve_scale(GM_ADDR local_workload, GM_ADDR global_workload, int32_t n_experts,
                             void* stream)
{
    LplbSolveScaleKernel<<<1, nullptr, stream>>>(local_workload, global_workload, n_experts);
}

void launch_lplb_solve_groups(GM_ADDR global_workload, GM_ADDR r2o, GM_ADDR phy2log,
                              GM_ADDR avail_num, GM_ADDR probs, int32_t n_group,
                              int32_t group_size, int32_t dup_per_rank, int32_t n_phy,
                              int32_t n_experts_per_var, int32_t n_experts_fixed,
                              int32_t refine_from, void* stream)
{
    DispatchGroups(global_workload, r2o, phy2log, avail_num, probs, probs, probs, 0, n_group,
                   group_size, dup_per_rank, n_phy, n_experts_per_var, n_experts_fixed,
                   refine_from, stream);
}

void launch_lplb_solve_scale_fused(GM_ADDR w_hist, GM_ADDR wk_src, GM_ADDR wk_idx, GM_ADDR wk_scale,
                                   GM_ADDR global_workload, GM_ADDR o_weight, int32_t n_wk,
                                   int32_t n_ow, int32_t n_experts, int32_t n_hist, void* stream)
{
    LplbSolveScaleFusedKernel<false><<<1, nullptr, stream>>>(w_hist, wk_src, wk_idx, wk_scale,
                                                      global_workload, o_weight, n_wk, n_ow,
                                                      n_experts, n_hist);
}

void launch_lplb_solve_groups_fused(GM_ADDR global_workload, GM_ADDR r2o, GM_ADDR phy2log,
                                    GM_ADDR avail_num, GM_ADDR probs, GM_ADDR ow_slot,
                                    GM_ADDR o_weight, int32_t n_group, int32_t group_size,
                                    int32_t dup_per_rank, int32_t n_phy, int32_t n_experts_per_var,
                                    int32_t n_experts_fixed, int32_t refine_from, void* stream)
{
    DispatchGroups(global_workload, r2o, phy2log, avail_num, probs, ow_slot, o_weight, 1, n_group,
                   group_size, dup_per_rank, n_phy, n_experts_per_var, n_experts_fixed,
                   refine_from, stream);
}

}  // extern "C"

extern "C" void route_scale(GM_ADDR input, GM_ADDR src, GM_ADDR idx, GM_ADDR scale,
    GM_ADDR global, GM_ADDR ow, int nw, int ep, int experts, bool prefix, void* stream) {
    // Both capacities fit the scale-kernel UB budget. The group input is ep*32.
    if (prefix)
        LplbSolveScaleFusedKernel<true,512><<<1,nullptr,stream>>>(input,src,idx,scale,global,ow,nw,2*ep,32*ep,experts);
    else
        LplbSolveScaleFusedKernel<false,512><<<1,nullptr,stream>>>(input,src,idx,scale,global,ow,nw,2*ep,32*ep,experts);
}
extern "C" void route_groups(GM_ADDR global, GM_ADDR r2o, GM_ADDR phy, GM_ADDR avail, GM_ADDR probs,
    GM_ADDR slots, GM_ADDR ow, int ep, int refine, GM_ADDR matrix_plan, void* stream) {
    if (ep==8)
        LplbSolveGroupsKernel<8,2><<<1,nullptr,stream>>>(global,r2o,phy,avail,probs,slots,ow,1,34,1,30,refine,matrix_plan,nullptr,nullptr,nullptr,0,0);
    else
        LplbSolveGroupsKernel<16,2,512,544><<<1,nullptr,stream>>>(global,r2o,phy,avail,probs,slots,ow,1,34,1,30,refine,matrix_plan,nullptr,nullptr,nullptr,0,0);
}

#if LPLB_INLINE_WORKLOAD
extern "C" void route_groups_from_hist(GM_ADDR global, GM_ADDR r2o, GM_ADDR phy, GM_ADDR avail, GM_ADDR probs,
    GM_ADDR slots, GM_ADDR ow, int ep, int refine, GM_ADDR matrix_plan, GM_ADDR src, GM_ADDR idx, GM_ADDR scales, int nw, int width, void* stream) {
    if (ep==8)
        LplbSolveGroupsKernel<8,2,LPLB_SOLVE_N_LOGICAL,LPLB_SOLVE_MAX_PHY_PER_BLOCK,true><<<1,nullptr,stream>>>(global,r2o,phy,avail,probs,slots,ow,1,34,1,30,refine,matrix_plan,src,idx,scales,nw,width);
    else
        LplbSolveGroupsKernel<16,2,512,544,true><<<1,nullptr,stream>>>(global,r2o,phy,avail,probs,slots,ow,1,34,1,30,refine,matrix_plan,src,idx,scales,nw,width);
}

#endif
