#pragma once
#include "layout.h"
#include "simd_primitives.h"

namespace copy_sfa_pipeline {
struct TileTask {
    int query = 0, tile = -1, tick = 0, state = 0, valid = 0;
    bool first = false, last = false;
};

template<class Context, class Refiller> class VectorPipeline {
    const Context& a;
    int core, sub, kvCursor = 0, probabilityCursor = 0, tick = 0, cacheHint = 0;
    TileTask delay[DelayDepth];
    Refiller refill;

    __aicore__ inline void Gather16(__ubuf__ uint8_t* raw, int lock,
                                  __gm__ int32_t* physical) {
        int64_t first[8], second[8], low[8], distance[8];
        bool pairs = true;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            first[i] = PhysicalRowOffset(a, physical[i * 2]);
            second[i] = PhysicalRowOffset(a, physical[i * 2 + 1]);
            low[i] = first[i] < second[i] ? first[i] : second[i];
            distance[i] = first[i] < second[i] ? second[i] - first[i] : first[i] - second[i];
            pairs = pairs && distance[i] >= RowBytes && distance[i] - RowBytes <= 549755813887LL;
        }
        // Sorting inside each pair is safe: QK, softmax and PV see the SAME order.
        // A repeated last valid row (partial tile) disables pairing for this group.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (pairs) {
                asc_lock(PIPE_MTE2, lock);
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(raw + i * 2 * RawPitch,
                    a.hbm + low[i], 2, RowBytes, 0, 0, false, uint8_t(cacheHint), uint64_t(distance[i]), RawPitch);
                asc_unlock(PIPE_MTE2, lock);
            } else {
                asc_lock(PIPE_MTE2, lock);
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(raw + i * 2 * RawPitch,
                    a.hbm + first[i], 1, RowBytes, 0, 0, false, uint8_t(cacheHint), uint64_t(0), 0);
                asc_unlock(PIPE_MTE2, lock);
                asc_lock(PIPE_MTE2, lock);
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(raw + (i * 2 + 1) * RawPitch,
                    a.hbm + second[i], 1, RowBytes, 0, 0, false, uint8_t(cacheHint), uint64_t(0), 0);
                asc_unlock(PIPE_MTE2, lock);
            }
        }
    }

    __aicore__ inline void PrepareKvHalf(const TileTask& task, int half) {
        const int rawLock = 3 + half;
        auto raw = Raw(half);
        auto rows = a.physicalRows + int64_t(core + task.query) * TopK + task.tile * TileRows + half * 64 + sub * 32;
        Gather16(raw, rawLock, rows);
        Gather16(raw + 16 * RawPitch, rawLock, rows + 16);
        asc_lock(PIPE_V, rawLock); asc_lock(PIPE_V, 5);
        simd::DequantFirst16((__ubuf__ float*)raw, raw, Dequant(0), (__ubuf__ bfloat16_t*)raw);
        asc_unlock(PIPE_V, 5); asc_unlock(PIPE_V, rawLock);
        const int ready = half * KvDepth + kvCursor;
        asc_sync_intra_wait(PIPE_MTE3, ready);
        asc_lock(PIPE_MTE3, 5);
        asc_copy_ub2l1(Kv(half, kvCursor) + sub * 512, Dequant(0), 36, 16, 1, 48);
        asc_unlock(PIPE_MTE3, 5);
        asc_lock(PIPE_V, rawLock); asc_lock(PIPE_V, 6);
        simd::DequantSecond16((__ubuf__ float*)raw, raw, Dequant(1), (__ubuf__ bfloat16_t*)raw);
        asc_unlock(PIPE_V, 6); asc_unlock(PIPE_V, rawLock);
        asc_lock(PIPE_MTE3, 6);
        asc_copy_ub2l1(Kv(half, kvCursor) + (sub * 2 + 1) * 256, Dequant(1), 36, 16, 1, 48);
        asc_unlock(PIPE_MTE3, 6);
        asc_sync_intra_arrive(PIPE_MTE3, ready);
    }

    __aicore__ inline void Softmax(const TileTask& task) {
        auto maximum = MaxState(task.state);
        auto sum = SumState(task.state);
        auto correction = Correction(task.tick % 2);
        asc_sync_intra_wait(PIPE_V, 14);
        asc_lock(PIPE_V, 2);
        if (task.valid == TileRows) {
            if (task.first) simd::SoftmaxFirst(maximum, Scores(), sum, a.scale, Probability());
            else simd::SoftmaxNext(maximum, sum, a.scale, Scores(), correction, Probability());
        } else {
            if (task.first) simd::SoftmaxFirstMasked(task.valid, maximum, Scores(), sum, a.scale, Probability());
            else simd::SoftmaxNextMasked(maximum, sum, a.scale, task.valid, Scores(), correction, Probability());
        }
        asc_unlock(PIPE_V, 2);
        asc_sync_intra_arrive(PIPE_V, 14);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int event = 6 + half * KvDepth + probabilityCursor;
            asc_sync_intra_wait(PIPE_MTE3, event);
            asc_lock(PIPE_MTE3, 2);
            asc_copy_ub2l1(Kv(half, probabilityCursor) + ProbabilityOffset + sub * 512,
                Probability() + half * 2112, 4, 32, 1, 32);
            asc_unlock(PIPE_MTE3, 2);
            asc_sync_intra_arrive(PIPE_MTE3, event);
        }
        if (task.last) simd::FinalizeStatistics(maximum, sum, a.scale);
        probabilityCursor = (probabilityCursor + 1) % KvDepth;
    }

    __aicore__ inline void Update(const TileTask& task) {
        // First PV goes straight to accumulator; following PV goes to +8192 floats.
        if (task.first) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                asc_sync_intra_wait(PIPE_V, 12 + half);
                asc_lock(PIPE_V, half);
                simd::TouchAccumulator(Pv(half));
                asc_unlock(PIPE_V, half);
                if (!task.last) asc_sync_intra_arrive(PIPE_V, 12 + half);
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (task.last) {
                if (!task.first) asc_sync_intra_wait(PIPE_V, 12 + half);
                asc_lock(PIPE_V, half);
                if (task.first) simd::NormalizeOutput(SumState(task.state), Pv(half), (__ubuf__ bfloat16_t*)Pv(half));
                else simd::UpdateFinalOutput(Correction(task.tick % 2), SumState(task.state),
                    Pv(half), Pv(half), (__ubuf__ bfloat16_t*)Pv(half));
                asc_unlock(PIPE_V, half);
                asc_lock(PIPE_MTE3, half);
                cannbotdsl_92::cannbotdsl_copy_ub2gm_align(
                    a.output + (int64_t(task.query) * Heads + sub * 32) * ValueDim + half * 256,
                    (__ubuf__ bfloat16_t*)Pv(half) + 16384, 32, 512, uint8_t(4), uint64_t(1024), 1024);
                asc_unlock(PIPE_MTE3, half);
                asc_sync_intra_arrive(PIPE_MTE3, 12 + half);
            } else if (!task.first) {
                asc_sync_intra_wait(PIPE_V, 12 + half);
                asc_lock(PIPE_V, half);
                simd::UpdateOutput(Correction(task.tick % 2), Pv(half), Pv(half));
                asc_unlock(PIPE_V, half);
                asc_sync_intra_arrive(PIPE_V, 12 + half);
            }
        }
    }

    __aicore__ inline void Step(TileTask task) {
        delay[tick % DelayDepth] = task;
        const auto dequant = delay[(tick + DelayDepth - 1) % DelayDepth];
        const auto softmax = delay[(tick + DelayDepth - 3) % DelayDepth];
        const auto output = delay[(tick + DelayDepth - 4) % DelayDepth];
        const bool hasKv = tick >= 1 && dequant.tile >= 0;
        if (hasKv) PrepareKvHalf(dequant, 0);
        if (tick >= 3 && softmax.tile >= 0) Softmax(softmax);
        if (hasKv) {
            PrepareKvHalf(dequant, 1);
            kvCursor = (kvCursor + 1) % KvDepth;
            if (refill.enabled) refill.Submit(refill.budget);
        }
        if (tick >= 4 && output.tile >= 0) Update(output);
        if (hasKv && refill.enabled) refill.Complete();
        ++tick;
    }

public:
    __aicore__ inline VectorPipeline(const Context& args, int coreId, int subId)
        : a(args), core(coreId), sub(subId), refill(args, coreId * 2 + subId) {}
    __aicore__ inline void Run(QueryRange range) {
        asc_sync_intra_arrive(PIPE_V, 14);
        asc_sync_intra_arrive(PIPE_V, 13);
        asc_sync_intra_arrive(PIPE_V, 12);
        // First-fill/large union stays a single kernel, copying before attention.
        refill.Prepare();
        MapQueries(a, range, core, sub);
        // Preserve the reference's large unique working-set cache hint.
        if (int64_t(Min(a.queries * TopK, PhysicalCacheRows(a))) * RowBytes >= 268435456LL && a.queries <= a.batch) {
            int previous = 0, largest = 0;
            for (int b = 0; b < a.batch; ++b) { largest = Max(largest, a.queryEnds[b] - previous); previous = a.queryEnds[b]; }
            if (largest <= 1) cacheHint = 4;
        }
        int state = 0;
        for (int query = range.begin; query < range.end; ++query) {
            int valid = ValidCount(a, query, RequestOf(a, query));
            int tiles = (valid + TileRows - 1) / TileRows;
            int misses = refill.QueryMisses(query);
            int tile = Min(tiles, (misses + TileRows - 1) / TileRows);
            if (tile == tiles) tile = 0;
            for (int index = 0; index < tiles; ++index) {
                if (refill.enabled && tile * TileRows < misses) refill.Finish();
                TileTask task;
                task.query = query; task.tile = tile; task.tick = tick; task.state = state % 2;
                task.valid = Min(TileRows, valid - tile * TileRows);
                task.first = index == 0; task.last = index == tiles - 1;
                Step(task);
                if (++tile == tiles) tile = 0;
            }
            if (tiles) ++state;
        }
        for (int i = 0; i < 4; ++i) Step(TileTask{});
        // Idle AIVs must also publish/drain union copies and join the barrier.
        if (refill.enabled) refill.Finish();
        for (int query = range.begin; query < range.end; ++query) {
            if (ValidCount(a, query, RequestOf(a, query))) continue;
            asc_lock(PIPE_V, 8);
            simd::ZeroOutputRow(Ub<bfloat16_t>(250624));
            asc_unlock(PIPE_V, 8);
            for (int head = 0; head < 32; ++head) {
                asc_lock(PIPE_MTE3, 8);
                cannbotdsl_92::cannbotdsl_copy_ub2gm_align(
                    a.output + (int64_t(query) * Heads + sub * 32 + head) * ValueDim,
                    Ub<bfloat16_t>(250624), 1, 1024, uint8_t(0), uint64_t(0), 0);
                asc_unlock(PIPE_MTE3, 8);
            }
        }
        #pragma unroll
        for (int id = 0; id < 12; ++id) asc_sync_intra_wait(PIPE_MTE3, id);
    }
};
}  // namespace copy_sfa_pipeline
